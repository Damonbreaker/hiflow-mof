#!/usr/bin/env python3
"""Read-only diagnostic: does Goal2AR memorization live on a localized FFN direction?

Protocol (deterministic, zero test leakage into probe directions):
  1. 1k Flagship-matched queries → first 250 probe / remaining 750 held-out eval.
  2. Sample Stage-1 HiFlow CFM latents z once per query; reuse across all arms.
  3. On probe (unedited Goal2AR, T=1.0): hook decoder FFN output linears, find
     per-layer memorization directions v_l = normalize(mu_mem - mu_novel).
  4. On eval: baseline T=1.0, temperature controls, rank-1 weight orthogonalization
     W' = W - alpha * v (v^T W) on top-1 / top-2 layers, plus random-orthogonal control.
  5. Report validity / train-mem / strict-novel + shared recipe-cache MAE/r.

Does NOT modify Flagship checkpoints, assemble_bridge_* folders, or core train/eval files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A29_LABELS = ROOT / "after_break" / "ablation_29_arc_moformer_jepa" / "labels"
sys.path.insert(0, str(A30))
sys.path.insert(0, str(HERE))

from run_icml_baselines import (  # noqa: E402
    RecipeCache,
    build_arc_sets,
    canon_key,
    canon_str,
    load_labels,
    pearson_r,
    recipe_str,
    select_queries,
    split_recipe,
)
from staged_models import Goal1LatentCFM  # noqa: E402

FFN_OUT_SUFFIXES = ("linear2", "down_proj", "c_proj", "w2", "fc2")


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> str:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable → cpu", flush=True)
        return "cpu"
    return requested


def load_flagship_cfm(ckpt: Path, device: str) -> Goal1LatentCFM:
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: missing Flagship LRF/CFM ckpt: {ckpt}")
    model = Goal1LatentCFM.load(ckpt, map_location=device).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def sample_flagship_z(
    cfm: Goal1LatentCFM,
    y_star: float,
    *,
    seed: int,
    query_index: int,
    n_steps: int = 25,
    cfg_scale: float = 2.5,
    device: str,
) -> torch.Tensor:
    """One deterministic Flagship noise-prior latent per query (identical across arms)."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) + 10007 * int(query_index) + 17)
    z0 = torch.randn(1, cfm.d_model, generator=g) * cfm.z_std.cpu() + cfm.z_mean.cpu()
    z0 = z0.to(device)
    y = torch.tensor([float(y_star)], dtype=torch.float32, device=device)
    return cfm.sample_z(
        None, y, y_neigh=None, n_steps=n_steps, cfg_scale=cfg_scale, start_mode="noise", z0=z0,
    )


@torch.no_grad()
def decode_from_z(
    goal2,
    z: torch.Tensor,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Exact Goal2AR decode loop; temperature<=0 → greedy (predict_from_z)."""
    if not temperature or float(temperature) <= 1e-6:
        pred = goal2.predict_from_z(z)[0]
    else:
        gen = goal2.generate_from_z(z, temperature=float(temperature))
        mofid = goal2.recipe_tok.decode_ids(gen[0].tolist())
        metal, linker, topo = goal2.recipe_tok.parse_decoded(mofid)
        pred = {"mofid": mofid, "metal_key": metal, "linker_set": linker, "topology": topo}
    m, l, t = str(pred["metal_key"]), str(pred["linker_set"]), str(pred["topology"])
    mofid = recipe_str(m, l, t)
    valid = bool(m and l and t and "<UNK>" not in mofid and "unknown" not in (m, t))
    return {
        "metal_key": m,
        "linker_set": l,
        "topology": t,
        "mofid": mofid,
        "canon": canon_key(m, l, t) if valid else None,
        "canonical": canon_str(m, l, t) if valid else None,
        "valid": valid,
    }


def find_decoder_ffn_out_linears(goal2) -> list[tuple[str, nn.Linear]]:
    """Decoder-only FFN output projections (exclude encoder)."""
    out: list[tuple[str, nn.Linear]] = []
    for name, mod in goal2.dec.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in FFN_OUT_SUFFIXES or name.endswith(FFN_OUT_SUFFIXES):
            out.append((f"dec.{name}", mod))
    if not out:
        # Fallback: every TransformerEncoderLayer.linear2 under dec.blocks
        for name, mod in goal2.dec.named_modules():
            if isinstance(mod, nn.Linear) and name.endswith("linear2"):
                out.append((f"dec.{name}", mod))
    return out


class FFNActivationProbe:
    """Collect step-averaged FFN-output activations [B, d] during one decode."""

    def __init__(self, layers: list[tuple[str, nn.Linear]]):
        self.layers = layers
        self._bufs: dict[str, list[torch.Tensor]] = {n: [] for n, _ in layers}
        self._hooks = []

    def _hook(self, name: str):
        def fn(_mod, _inp, out):
            # out: [B, T, d] or [B*T, d] or [B, d]
            t = out.detach()
            if t.dim() == 3:
                t = t.mean(dim=1)
            elif t.dim() == 2 and t.size(0) > 1 and t.size(0) % 1 == 0:
                # treat as [B, d]
                pass
            self._bufs[name].append(t.float().cpu())

        return fn

    def __enter__(self):
        self._bufs = {n: [] for n, _ in self.layers}
        self._hooks = [mod.register_forward_hook(self._hook(name)) for name, mod in self.layers]
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        self._hooks = []
        return False

    def means(self) -> dict[str, np.ndarray]:
        out = {}
        for name, chunks in self._bufs.items():
            if not chunks:
                continue
            stacked = torch.stack(chunks, dim=0).mean(dim=0)  # [B, d]
            out[name] = stacked.numpy()
        return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        return float("nan")
    na, nb = a.size, b.size
    va, vb = float(a.var(ddof=1)), float(b.var(ddof=1))
    pooled = math.sqrt(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1))
    if pooled < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)


def rank_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """labels: 1 = memorized, 0 = strict_novel. Rank AUROC."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    m = np.isfinite(scores)
    scores, labels = scores[m], labels[m]
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=float)
    sum_pos = float(ranks[labels == 1].sum())
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@dataclass
class LayerDir:
    name: str
    v: np.ndarray
    cohen_d: float
    auroc: float
    n_mem: int
    n_novel: int


def estimate_layer_directions(
    acts_mem: dict[str, list[np.ndarray]],
    acts_novel: dict[str, list[np.ndarray]],
) -> list[LayerDir]:
    names = sorted(set(acts_mem) | set(acts_novel))
    rows: list[LayerDir] = []
    for name in names:
        xm = np.stack(acts_mem[name], axis=0) if acts_mem.get(name) else None
        xn = np.stack(acts_novel[name], axis=0) if acts_novel.get(name) else None
        if xm is None or xn is None or len(xm) < 2 or len(xn) < 2:
            continue
        mu_m, mu_n = xm.mean(0), xn.mean(0)
        delta = mu_m - mu_n
        nrm = float(np.linalg.norm(delta))
        if nrm < 1e-12:
            continue
        v = delta / nrm
        # project activations onto v
        s_m = xm @ v
        s_n = xn @ v
        scores = np.concatenate([s_m, s_n])
        labels = np.concatenate([np.ones(len(s_m), dtype=int), np.zeros(len(s_n), dtype=int)])
        rows.append(
            LayerDir(
                name=name,
                v=v.astype(np.float64),
                cohen_d=cohens_d(s_m, s_n),
                auroc=rank_auroc(scores, labels),
                n_mem=int(len(xm)),
                n_novel=int(len(xn)),
            )
        )
    rows.sort(key=lambda r: abs(r.cohen_d), reverse=True)
    return rows


@contextmanager
def rank1_orthogonalize(modules: list[tuple[str, nn.Linear]], v: np.ndarray, alpha: float):
    """Temporarily set W' = W - alpha * v (v^T W); restore on exit. Read-only w.r.t. disk."""
    v_t = torch.tensor(v, dtype=torch.float32)
    backups: list[tuple[nn.Linear, torch.Tensor, torch.Tensor | None]] = []
    try:
        for _name, lin in modules:
            w = lin.weight.data
            v_dev = v_t.to(device=w.device, dtype=w.dtype)
            if v_dev.numel() != w.size(0):
                raise RuntimeError(
                    f"direction dim {v_dev.numel()} != Linear out_features {w.size(0)} for {_name}"
                )
            backups.append((lin, w.detach().clone(), None if lin.bias is None else lin.bias.data.detach().clone()))
            # W': [out,in] -= alpha * v[:,None] * (v^T W)
            proj = torch.outer(v_dev, v_dev @ w)
            lin.weight.data = w - float(alpha) * proj
            if lin.bias is not None:
                b = lin.bias.data
                lin.bias.data = b - float(alpha) * v_dev * torch.dot(v_dev, b)
        yield
    finally:
        for lin, w0, b0 in backups:
            lin.weight.data.copy_(w0)
            if b0 is not None and lin.bias is not None:
                lin.bias.data.copy_(b0)


def random_orthogonal(v: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    u = rng.normal(size=v.shape).astype(np.float64)
    u = u - v * float(np.dot(u, v))
    n = float(np.linalg.norm(u))
    if n < 1e-12:
        u = np.zeros_like(v)
        u[0] = 1.0
        u = u - v * float(np.dot(u, v))
        n = float(np.linalg.norm(u))
    return u / n


def label_recipe(
    pred: dict[str, Any],
    train_canon: set[tuple[str, str, str]],
    full_arc: set[tuple[str, str, str]],
) -> dict[str, Any]:
    out = dict(pred)
    ck = pred.get("canon")
    if not pred.get("valid") or ck is None:
        out.update(train_mem=False, strict_novel=False)
        return out
    out["train_mem"] = ck in train_canon
    out["strict_novel"] = ck not in full_arc
    return out


def cache_metrics(
    preds: list[dict[str, Any]],
    ys: list[float],
    cache: RecipeCache,
) -> dict[str, Any]:
    hits = builds = 0
    y_all, yh_all, y_st, yh_st = [], [], [], []
    for pred, y in zip(preds, ys):
        can = pred.get("canonical")
        if not can:
            continue
        row = cache.get(can)
        if row is None:
            continue
        hits += 1
        if row.build_ok:
            builds += 1
        if row.oof_eval_34 is not None and math.isfinite(float(row.oof_eval_34)):
            y_all.append(float(y))
            yh_all.append(float(row.oof_eval_34))
            if pred.get("strict_novel"):
                y_st.append(float(y))
                yh_st.append(float(row.oof_eval_34))
    n = max(len(preds), 1)

    def mae_r(a, b):
        if not a:
            return float("nan"), float("nan")
        aa, bb = np.asarray(a, float), np.asarray(b, float)
        return float(np.mean(np.abs(bb - aa))), pearson_r(aa, bb)

    mae_all, r_all = mae_r(y_all, yh_all)
    mae_st, r_st = mae_r(y_st, yh_st)
    return {
        "cache_hit_pct": 100.0 * hits / n,
        "cached_build_pct": 100.0 * builds / n,
        "cached_all_mae": mae_all,
        "cached_all_r": r_all,
        "cached_strict_mae": mae_st,
        "cached_strict_r": r_st,
        "n_cache_scored": len(y_all),
        "n_cache_strict_scored": len(y_st),
    }


def summarize_arm(
    name: str,
    preds: list[dict[str, Any]],
    ys: list[float],
    cache: RecipeCache,
) -> dict[str, Any]:
    n = max(len(preds), 1)
    n_valid = sum(1 for p in preds if p.get("valid"))
    n_mem = sum(1 for p in preds if p.get("train_mem"))
    n_strict = sum(1 for p in preds if p.get("strict_novel"))
    uniq = {p["canonical"] for p in preds if p.get("strict_novel") and p.get("canonical")}
    row = {
        "arm": name,
        "n": len(preds),
        "valid_pct": 100.0 * n_valid / n,
        "train_mem_pct": 100.0 * n_mem / n,
        "strict_novel_pct": 100.0 * n_strict / n,
        "strict_uniq": int(len(uniq)),
    }
    row.update(cache_metrics(preds, ys, cache))
    return row


def print_md_table(rows: list[dict[str, Any]], cols: list[str]) -> None:
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                cells.append(f"{v:.3f}" if math.isfinite(v) else "nan")
            else:
                cells.append(str(v))
        print("| " + " | ".join(cells) + " |")
    print(flush=True)


def run_decode_arm(
    *,
    goal2,
    zs: list[torch.Tensor],
    ys: list[float],
    temperature: float,
    train_canon,
    full_arc,
    probe: FFNActivationProbe | None = None,
) -> list[dict[str, Any]]:
    preds = []
    for z in zs:
        if probe is not None:
            with probe:
                pred = decode_from_z(goal2, z, temperature=temperature)
                acts = probe.means()
            pred["_acts"] = {k: v[0] for k, v in acts.items()}  # batch=1
        else:
            pred = decode_from_z(goal2, z, temperature=temperature)
        preds.append(label_recipe(pred, train_canon, full_arc))
    return preds


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--n-probe", type=int, default=250)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-steps", type=int, default=25)
    ap.add_argument("--cfg-scale", type=float, default=2.5)
    ap.add_argument(
        "--lrf-ckpt",
        type=Path,
        default=None,
        help="Flagship goal1_cfm_noise.pt (embeds frozen Goal2AR)",
    )
    ap.add_argument("--train-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_train.csv")
    ap.add_argument("--test-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_test.csv")
    ap.add_argument("--labels-dir", type=Path, default=A29_LABELS)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=HERE / "icml_baselines" / "shared_cache",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=HERE / "icml_baselines" / "goal2ar_mem_ablation_diag.json",
    )
    ap.add_argument("--batch-report-every", type=int, default=50)
    args = ap.parse_args(argv)

    set_seeds(args.seed)
    device = resolve_device(args.device)

    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    a30_ckpt = Path(os.environ.get("ABL30_CKPT_DIR", hydra / "singlerun" / "ablation_30_co2_wc_staged"))
    lrf = args.lrf_ckpt or Path(
        os.environ.get(
            "ABL30_GOAL1_CFM",
            os.environ.get("HIFLOW_LRF", a30_ckpt / "goal1_cfm_noise.pt"),
        )
    )
    # Also accept release-repo naming if present next to cwd
    if not lrf.is_file():
        alt = ROOT / "release_repo" / "hiflow-mof" / "checkpoints" / "lrf.pt"
        if alt.is_file():
            lrf = alt

    arc_zip = args.arc_zip or (
        Path(os.environ["ABL30_ARC_ZIP"]) if os.environ.get("ABL30_ARC_ZIP") else None
    )
    bridge = args.bridge_dir
    if bridge is None:
        cand = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
        if cand.is_dir():
            bridge = cand

    train, test = load_labels(args.train_csv, args.test_csv)
    queries = select_queries(
        test, max_queries=args.max_queries, seed=args.seed, bridge_dir=bridge,
    )
    if len(queries) < args.n_probe + 1:
        raise SystemExit(f"FATAL: need >{args.n_probe} queries, got {len(queries)}")
    probe_q = queries.iloc[: args.n_probe].reset_index(drop=True)
    eval_q = queries.iloc[args.n_probe :].reset_index(drop=True)
    print(
        f"[data] train={len(train)} queries={len(queries)} probe={len(probe_q)} eval={len(eval_q)}",
        flush=True,
    )

    train_canon, full_arc = build_arc_sets(args.labels_dir, arc_zip)
    print(f"[novelty] train_canon={len(train_canon)} full_arc≈{len(full_arc)}", flush=True)

    cache_path = args.cache_dir / "recipe_cache.jsonl"
    cache = RecipeCache(cache_path)
    print(f"[cache] {cache_path} rows={len(cache.rows)}", flush=True)

    print(f"[load] Flagship CFM+Goal2AR ← {lrf}", flush=True)
    cfm = load_flagship_cfm(lrf, device)
    goal2 = cfm.goal2
    layers = find_decoder_ffn_out_linears(goal2)
    if not layers:
        raise SystemExit("FATAL: no decoder FFN output Linear modules found under goal2.dec")
    print(f"[hooks] {len(layers)} decoder FFN-out linears:", flush=True)
    for n, m in layers:
        print(f"  · {n}  W={tuple(m.weight.shape)}", flush=True)

    # ---- Stage-1 latents (once) ----
    def make_zs(df: pd.DataFrame, index_offset: int) -> tuple[list[torch.Tensor], list[float], list[str]]:
        zs, ys, ids = [], [], []
        for i, row in df.iterrows():
            qid = str(row["material_id"])
            y = float(row["y"])
            z = sample_flagship_z(
                cfm, y, seed=args.seed, query_index=index_offset + int(i),
                n_steps=args.n_steps, cfg_scale=args.cfg_scale, device=device,
            )
            zs.append(z)
            ys.append(y)
            ids.append(qid)
            if (i + 1) % args.batch_report_every == 0:
                print(f"  [z] {i+1}/{len(df)}", flush=True)
        return zs, ys, ids

    print("[z] sampling probe latents…", flush=True)
    z_probe, y_probe, id_probe = make_zs(probe_q, 0)
    print("[z] sampling eval latents…", flush=True)
    z_eval, y_eval, id_eval = make_zs(eval_q, len(probe_q))

    # ---- Probe phase ----
    print("[probe] decoding probe set at T=1.0 with FFN hooks…", flush=True)
    probe_hook = FFNActivationProbe(layers)
    acts_mem: dict[str, list[np.ndarray]] = {n: [] for n, _ in layers}
    acts_novel: dict[str, list[np.ndarray]] = {n: [] for n, _ in layers}
    probe_preds = []
    for i, (z, y) in enumerate(zip(z_probe, y_probe)):
        with probe_hook:
            pred = decode_from_z(goal2, z, temperature=1.0)
            means = probe_hook.means()
        pred = label_recipe(pred, train_canon, full_arc)
        probe_preds.append(pred)
        if pred.get("train_mem"):
            for n, a in means.items():
                acts_mem[n].append(a[0])
        elif pred.get("strict_novel"):
            for n, a in means.items():
                acts_novel[n].append(a[0])
        if (i + 1) % args.batch_report_every == 0:
            print(f"  [probe] {i+1}/{len(z_probe)}", flush=True)

    layer_dirs = estimate_layer_directions(acts_mem, acts_novel)
    print("\n### Per-layer memorization directions (probe, T=1.0)\n", flush=True)
    layer_rows = [
        {
            "layer": r.name,
            "|Cohen_d|": abs(r.cohen_d),
            "Cohen_d": r.cohen_d,
            "AUROC": r.auroc,
            "n_mem": r.n_mem,
            "n_novel": r.n_novel,
        }
        for r in layer_dirs
    ]
    print_md_table(layer_rows, ["layer", "|Cohen_d|", "Cohen_d", "AUROC", "n_mem", "n_novel"])
    if not layer_dirs:
        raise SystemExit("FATAL: could not estimate any layer direction (need both mem & strict-novel on probe)")

    top1 = layer_dirs[0]
    top2 = layer_dirs[: min(2, len(layer_dirs))]

    def mods_for(dirs: list[LayerDir]) -> list[tuple[str, nn.Linear]]:
        lookup = {n: m for n, m in layers}
        out = []
        for d in dirs:
            if d.name not in lookup:
                raise SystemExit(f"FATAL: layer {d.name} missing from module map")
            out.append((d.name, lookup[d.name]))
        return out

    top1_mods = mods_for([top1])
    top2_mods = mods_for(top2)
    print(f"[edit] top-1 layer = {top1.name} (|d|={abs(top1.cohen_d):.3f}, AUROC={top1.auroc:.3f})", flush=True)
    print(f"[edit] top-2 layers = {[d.name for d in top2]}", flush=True)

    # ---- Eval arms ----
    arms: list[dict[str, Any]] = []
    alphas = [0.25, 0.50, 1.00, 1.50]
    temps = [1.00, 1.15, 1.30, 1.50]

    def eval_and_record(name: str, preds: list[dict[str, Any]]) -> None:
        row = summarize_arm(name, preds, y_eval, cache)
        arms.append(row)
        print(
            f"[arm] {name:40s} valid={row['valid_pct']:.1f}% mem={row['train_mem_pct']:.1f}% "
            f"strict={row['strict_novel_pct']:.1f}% uniq={row['strict_uniq']} "
            f"cache_mae={row['cached_all_mae']}",
            flush=True,
        )

    print("\n[eval] temperature controls…", flush=True)
    for T in temps:
        preds = run_decode_arm(
            goal2=goal2, zs=z_eval, ys=y_eval, temperature=T,
            train_canon=train_canon, full_arc=full_arc,
        )
        label = f"baseline (T={T:.2f})" if abs(T - 1.0) < 1e-9 else f"temperature T={T:.2f}"
        eval_and_record(label, preds)

    print("[eval] rank-1 orthogonalization top-1…", flush=True)
    for a in alphas:
        with rank1_orthogonalize(top1_mods, top1.v, a):
            preds = run_decode_arm(
                goal2=goal2, zs=z_eval, ys=y_eval, temperature=1.0,
                train_canon=train_canon, full_arc=full_arc,
            )
        eval_and_record(f"ortho top-1 α={a:.2f} ({top1.name})", preds)

    print("[eval] rank-1 orthogonalization top-2…", flush=True)
    # Use top-1 direction projected… Protocol says top-2 layers with same alpha.
    # Apply each layer's own v_l (localized). For layer 2 use its own direction.
    for a in alphas:
        # nest restores correctly (LIFO)
        ctxs = []
        try:
            for d, (nm, mod) in zip(top2, top2_mods):
                ctx = rank1_orthogonalize([(nm, mod)], d.v, a)
                ctx.__enter__()
                ctxs.append(ctx)
            preds = run_decode_arm(
                goal2=goal2, zs=z_eval, ys=y_eval, temperature=1.0,
                train_canon=train_canon, full_arc=full_arc,
            )
        finally:
            for ctx in reversed(ctxs):
                ctx.__exit__(None, None, None)
        eval_and_record(f"ortho top-2 α={a:.2f}", preds)

    print("[eval] random orthogonal control (top-1, α=1.00)…", flush=True)
    rng = np.random.default_rng(args.seed + 123)
    u = random_orthogonal(top1.v, rng)
    with rank1_orthogonalize(top1_mods, u, 1.00):
        preds = run_decode_arm(
            goal2=goal2, zs=z_eval, ys=y_eval, temperature=1.0,
            train_canon=train_canon, full_arc=full_arc,
        )
    eval_and_record(f"random-ortho top-1 α=1.00 ({top1.name})", preds)

    print("\n### Held-out eval arms (identical z)\n", flush=True)
    print_md_table(
        arms,
        [
            "arm", "valid_pct", "train_mem_pct", "strict_novel_pct", "strict_uniq",
            "cache_hit_pct", "cached_build_pct", "cached_all_mae", "cached_all_r",
            "cached_strict_mae", "cached_strict_r",
        ],
    )

    payload = {
        "seed": args.seed,
        "lrf_ckpt": str(lrf),
        "n_probe": len(probe_q),
        "n_eval": len(eval_q),
        "cfg_scale": args.cfg_scale,
        "n_steps": args.n_steps,
        "decoder_ffn_layers": [n for n, _ in layers],
        "probe_summary": summarize_arm("probe T=1.00", probe_preds, y_probe, cache),
        "layer_directions": [
            {
                "layer": r.name,
                "cohen_d": r.cohen_d,
                "auroc": r.auroc,
                "n_mem": r.n_mem,
                "n_novel": r.n_novel,
                "v_dim": int(r.v.size),
            }
            for r in layer_dirs
        ],
        "top1_layer": top1.name,
        "top2_layers": [d.name for d in top2],
        "arms": arms,
        "query_ids_probe": id_probe,
        "query_ids_eval": id_eval,
        "note": "Weight edits are in-memory only; Flagship checkpoints on disk are untouched.",
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"[done] wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
