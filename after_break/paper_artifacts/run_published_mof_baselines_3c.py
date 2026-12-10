#!/usr/bin/env python3
"""Sprint 3C — published MOFGPT baseline on the exact ARC-MOF CO2-WC 40k/5k split.

MOFGPT (Badrinarayanan et al., JCIM 2025, doi:10.1021/acs.jcim.5c01625) is run
from the offline code bundle (no HuggingFace download; the released
``saved_models/MOFGPT`` weights are not in the bundle, so the network is trained
from scratch on our 40,000-structure training split only):

  * Network: MOFGPT ``GPT2LMHeadModel`` built by MOFGPT's own ``get_model`` from
    ``config/model.yaml`` (4 layers, d=768, 8 heads, n_inner=3072, gelu_new).
  * String: MOFGPT's ``<building blocks>&&<topology>.cat0`` MOFid form, which in
    ARC-MOF is the ``moformer_mofid`` column (``m2.o1.o10&&pcu.cat0``); tokens are
    whole building-block codes so every decode maps 1:1 to a PORMake recipe.
  * Target conditioning: MOFGPT steers toward a property target with per-target
    RL; a per-query RL run for 5,000 distinct targets is infeasible, so the
    target CO2 working capacity enters as a quantile-bin prefix token
    ``[BOS] <Y_k> metal linker... && topo [EOS]`` (conditional LM, same network).
  * Optimiser: MOFGPT pretraining recipe (AdamW lr 1e-3, wd 1e-3, cosine with 3%
    warm-up, batch 128, fp16, 30 epochs); best epoch on a 5% train-only hold-out.
  * Sampling: MOFGPT ``config/rl/config_generation.yaml`` (multinomial,
    temperature 0.7, top-k 100, top-p 0.95), N=64 draws per test query.

Evaluation is the Table 4 protocol from ``run_icml_baselines.py`` verbatim:
syntactic parse -> shared ``recipe_cache.jsonl`` (precheck + PORMake de novo +
OOF) -> select by fold-disjoint OOF {0,1,2} closest to y*, score with OOF {3,4};
strict novelty against the canonical full ARC-MOF recipe set.

Read-only w.r.t. Flagship checkpoints and assemble_bridge_* folders; writes only
``shared_cache/ckpts/mofgpt_arc_co2_wc.pt``, ``sprint3c_mofgpt/`` and the JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A29_LABELS = ROOT / "after_break" / "ablation_29_arc_moformer_jepa" / "labels"
sys.path.insert(0, str(A30))
sys.path.insert(0, str(HERE))

from run_icml_baselines import (  # noqa: E402
    RecipeCache,
    RecipeCacheRow,
    bootstrap_ci,
    build_arc_sets,
    canon_key,
    canon_str,
    ensure_surrogate,
    hiflow_from_bridge,
    load_labels,
    materialize_builds,
    recipe_str,
    select_and_score_query,
    select_queries,
    summarize_baseline,
)

MOFGPT_CANDIDATES = (
    os.environ.get("MOFGPT_DIR", ""),
    "/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/offline_bundle/external_mof_baselines/MOFGPT",
    str(Path.home() / "~scratch/Jatin/Proj1/offline_bundle/external_mof_baselines/MOFGPT"),
    str(Path.home() / "pragya_offline_bundle/external_mof_baselines/MOFGPT"),
)
METHOD_LABEL = "MOFGPT (Badrinarayanan et al. 2025; ARC-retrained)"
SPECIALS = ("[PAD]", "[BOS]", "[EOS]", "[UNK]")
SEP = "&&"
Y_BINS = [(0.0, 0.5), (0.5, 1.2), (1.2, 2.2), (2.2, math.inf)]
Y_BIN_LABS = ["low", "medium", "high", "extreme"]


def resolve_mofgpt_dir(explicit: str | None) -> Path:
    for c in (explicit or "", *MOFGPT_CANDIDATES):
        if c and (Path(c) / "config" / "model.yaml").is_file():
            return Path(c)
    raise SystemExit("FATAL: MOFGPT bundle not found (set MOFGPT_DIR or --mofgpt-dir)")


# ---------------------------------------------------------------------------
# Building-block tokenizer over MOFGPT's "<bbs>&&<topo>.cat0" strings
# ---------------------------------------------------------------------------


class BBTokenizer:
    def __init__(self, metals: list[str], linkers: list[str], topos: list[str], n_bins: int):
        self.n_bins = int(n_bins)
        ytoks = [f"<Y_{k:02d}>" for k in range(self.n_bins)]
        self.itos = list(SPECIALS) + ytoks + [SEP] + sorted(set(metals)) + sorted(set(linkers) - set(metals)) + sorted(set(topos))
        self.stoi = {t: i for i, t in enumerate(self.itos)}
        self.metals, self.linkers, self.topos = set(metals), set(linkers), set(topos)
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = (self.stoi[s] for s in SPECIALS)
        self.sep_id = self.stoi[SEP]
        self.y0 = self.stoi["<Y_00>"]

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    @staticmethod
    def parse_mofgpt_string(s: str) -> tuple[str, list[str], str] | None:
        """``m2.o1.o10&&pcu.cat0`` -> ("m2", ["o1","o10"], "pcu")."""
        if SEP not in str(s):
            return None
        bbs, topo = str(s).split(SEP, 1)
        parts = [p for p in bbs.split(".") if p]
        topo = topo.split(".cat")[0].strip()
        if len(parts) < 2 or not topo:
            return None
        return parts[0], parts[1:], topo

    def encode(self, metal: str, linkers: list[str], topo: str, y_bin: int) -> list[int]:
        toks = [metal, *linkers, SEP, topo]
        return [self.bos_id, self.y0 + int(y_bin)] + [self.stoi.get(t, self.unk_id) for t in toks] + [self.eos_id]

    def decode_body(self, ids: list[int]) -> dict[str, Any]:
        body = []
        for i in ids:
            if i == self.eos_id or i == self.pad_id:
                break
            body.append(self.itos[i])
        ok = body.count(SEP) == 1
        if ok:
            k = body.index(SEP)
            head, tail = body[:k], body[k + 1:]
            ok = len(head) >= 2 and len(tail) == 1
        if not ok:
            return {"metal_key": "", "linker_set": "", "topology": "", "mofid": "", "valid_parse": False,
                    "mofgpt_string": " ".join(body)}
        metal, linkers, topo = head[0], head[1:], tail[0]
        valid = metal in self.metals and all(l in self.linkers for l in linkers) and topo in self.topos
        lset = "|".join(linkers)
        return {
            "metal_key": metal, "linker_set": lset, "topology": topo,
            "mofid": recipe_str(metal, lset, topo), "valid_parse": bool(valid),
            "mofgpt_string": f"{'.'.join([metal, *linkers])}{SEP}{topo}.cat0",
        }

    def to_dict(self) -> dict:
        return {"itos": self.itos, "n_bins": self.n_bins, "metals": sorted(self.metals),
                "linkers": sorted(self.linkers), "topos": sorted(self.topos)}

    @classmethod
    def from_dict(cls, d: dict) -> "BBTokenizer":
        tok = cls(d["metals"], d["linkers"], d["topos"], d["n_bins"])
        if tok.itos != d["itos"]:
            raise ValueError("tokenizer vocab mismatch vs checkpoint")
        return tok


def train_records(train: pd.DataFrame) -> list[tuple[str, list[str], str, float]]:
    recs = []
    for _, r in train.iterrows():
        p = BBTokenizer.parse_mofgpt_string(r.get("moformer_mofid", ""))
        if p is None:
            m, l, t = str(r["metal_key"]), str(r["linker_set"]), str(r["topology"])
            p = (m, [x for x in l.split("|") if x], t)
        recs.append((p[0], p[1], p[2], float(r["y"])))
    return recs


def y_bin_edges(y: np.ndarray, n_bins: int) -> np.ndarray:
    return np.unique(np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1]))


def y_to_bin(y: float, edges: np.ndarray) -> int:
    return int(np.searchsorted(edges, float(y), side="right"))


# ---------------------------------------------------------------------------
# MOFGPT network
# ---------------------------------------------------------------------------


def mofgpt_model_config(mofgpt_dir: Path) -> dict:
    import yaml

    cfg = yaml.safe_load((mofgpt_dir / "config" / "model.yaml").read_text())
    return dict(cfg["base_model"])


def build_mofgpt(mofgpt_dir: Path, base_cfg: dict, tok: BBTokenizer, max_len: int, device: str):
    cfg = dict(base_cfg)
    cfg.update(vocab_size=tok.vocab_size, max_position_embeddings=int(max_len), use_cache=False,
               bos_token_id=tok.bos_id, eos_token_id=tok.eos_id)
    try:
        sys.path.insert(0, str(mofgpt_dir / "models"))
        from modules.model_utils import get_model  # MOFGPT models/modules/model_utils.py

        model = get_model(cfg, device)
        src = "MOFGPT.models.modules.model_utils.get_model"
    except Exception as e:  # transformers API drift / missing optional deps
        print(f"[mofgpt] get_model import failed ({type(e).__name__}: {e}); building GPT2 from model.yaml", flush=True)
        from transformers import GPT2Config, GPT2LMHeadModel

        keys = ("vocab_size", "n_embd", "n_layer", "n_head", "n_inner", "activation_function",
                "max_position_embeddings", "use_cache", "bos_token_id", "eos_token_id", "resid_pdrop",
                "embd_pdrop", "attn_pdrop", "layer_norm_epsilon", "initializer_range")
        model = GPT2LMHeadModel(GPT2Config(**{k: cfg[k] for k in keys})).to(device)
        src = "transformers.GPT2LMHeadModel(MOFGPT config/model.yaml)"
    model.config.pad_token_id = tok.pad_id
    return model, cfg, src


def _pad(seqs: list[list[int]], pad_id: int) -> tuple[np.ndarray, np.ndarray]:
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), pad_id, dtype=np.int64)
    mask = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return ids, mask


def train_mofgpt(
    train: pd.DataFrame,
    *,
    mofgpt_dir: Path,
    ckpt: Path,
    device: str,
    n_bins: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    warmup_ratio: float,
    holdout_frac: float,
    seed: int,
    retrain: bool,
):
    import torch

    base_cfg = mofgpt_model_config(mofgpt_dir)
    if ckpt.is_file() and not retrain:
        blob = torch.load(ckpt, map_location=device, weights_only=False)
        tok = BBTokenizer.from_dict(blob["tokenizer"])
        model, cfg, src = build_mofgpt(mofgpt_dir, blob["base_cfg"], tok, blob["max_len"], device)
        model.load_state_dict(blob["state_dict"])
        print(f"[mofgpt] reload {ckpt} (epoch {blob.get('epoch')}, val_nll {blob.get('val_nll'):.4f})", flush=True)
        return model.eval(), tok, np.asarray(blob["y_edges"]), blob

    recs = train_records(train)
    y = np.array([r[3] for r in recs], dtype=float)
    edges = y_bin_edges(y, n_bins)
    tok = BBTokenizer([r[0] for r in recs], [l for r in recs for l in r[1]], [r[2] for r in recs], len(edges) + 1)
    seqs = [tok.encode(m, ls, t, y_to_bin(yy, edges)) for m, ls, t, yy in recs]
    max_len = max(len(s) for s in seqs) + 4
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(seqs))
    n_val = max(1, int(round(holdout_frac * len(seqs))))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    torch.manual_seed(seed)
    model, cfg, src = build_mofgpt(mofgpt_dir, base_cfg, tok, max_len, device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[mofgpt] {src}: vocab={tok.vocab_size} bins={tok.n_bins} max_len={max_len} params={n_par/1e6:.1f}M "
          f"train={len(tr_idx)} holdout={len(val_idx)}", flush=True)

    from transformers import get_cosine_schedule_with_warmup

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(tr_idx) / batch_size)
    sched = get_cosine_schedule_with_warmup(opt, int(warmup_ratio * steps_per_epoch * epochs), steps_per_epoch * epochs)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def batch_loss(idx: np.ndarray, train_mode: bool) -> tuple[Any, int]:
        ids, mask = _pad([seqs[i] for i in idx], tok.pad_id)
        ids_t = torch.from_numpy(ids).to(device)
        mask_t = torch.from_numpy(mask).to(device)
        labels = ids_t.clone()
        labels[mask_t == 0] = -100
        labels[:, :2] = -100  # [BOS] and the conditioning token are given, not predicted
        with torch.autocast("cuda", enabled=use_amp):
            out = model(input_ids=ids_t, attention_mask=mask_t, labels=labels)
        return out.loss, int((labels != -100).sum().item())

    best, best_ep, hist = float("inf"), -1, []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        order = rng.permutation(tr_idx)
        tot, ntok = 0.0, 0
        for b in range(0, len(order), batch_size):
            loss, n = batch_loss(order[b:b + batch_size], True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += float(loss.item()) * n
            ntok += n
        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for b in range(0, len(val_idx), 1024):
                loss, n = batch_loss(val_idx[b:b + 1024], False)
                vt += float(loss.item()) * n
                vn += n
        tr_nll, val_nll = tot / max(ntok, 1), vt / max(vn, 1)
        hist.append({"epoch": ep, "train_nll": tr_nll, "val_nll": val_nll, "sec": time.time() - t0})
        print(f"[mofgpt] ep {ep:02d} train_nll={tr_nll:.4f} val_nll={val_nll:.4f} ({time.time()-t0:.0f}s)", flush=True)
        if val_nll < best:
            best, best_ep = val_nll, ep
            ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({
                "kind": "mofgpt_arc_co2_wc", "state_dict": model.state_dict(), "tokenizer": tok.to_dict(),
                "y_edges": edges.tolist(), "base_cfg": base_cfg, "max_len": max_len, "epoch": ep,
                "val_nll": val_nll, "history": hist, "network_source": src, "seed": seed,
                "optim": {"lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
                          "warmup_ratio": warmup_ratio, "epochs": epochs},
            }, ckpt)
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    blob["history"] = hist
    model.load_state_dict(blob["state_dict"])
    print(f"[mofgpt] best epoch {best_ep} val_nll={best:.4f} -> {ckpt}", flush=True)
    return model.eval(), tok, edges, blob


# ---------------------------------------------------------------------------
# Sampling (MOFGPT generation config: temperature / top-k / top-p multinomial)
# ---------------------------------------------------------------------------


def _filter_logits(logits, top_k: int, top_p: float):
    import torch

    if top_k and top_k < logits.size(-1):
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        srt, idx = torch.sort(logits, descending=True, dim=-1)
        cum = torch.softmax(srt, dim=-1).cumsum(-1)
        drop = cum > top_p
        drop[..., 1:] = drop[..., :-1].clone()
        drop[..., 0] = False
        logits = logits.masked_fill(drop.scatter(-1, idx, drop), float("-inf"))
    return logits


def sample_mofgpt(
    model,
    tok: BBTokenizer,
    edges: np.ndarray,
    y_stars: list[float],
    *,
    n_draws: int,
    temperature: float,
    top_k: int,
    top_p: float,
    max_new: int,
    device: str,
    seed: int,
    batch_queries: int,
) -> list[list[dict]]:
    import torch

    special_block = [tok.pad_id, tok.bos_id, tok.unk_id] + list(range(tok.y0, tok.y0 + tok.n_bins))
    out: list[list[dict]] = []
    for b0 in range(0, len(y_stars), batch_queries):
        ys = y_stars[b0:b0 + batch_queries]
        g = torch.Generator(device=device)
        g.manual_seed(int(seed) + 10007 * b0 + 17)
        prefix = torch.tensor([[tok.bos_id, tok.y0 + y_to_bin(y, edges)] for y in ys for _ in range(n_draws)],
                              dtype=torch.long, device=device)
        ids = prefix
        done = torch.zeros(ids.size(0), dtype=torch.bool, device=device)
        past = None
        step_in = ids
        with torch.no_grad():
            for _ in range(max_new):
                o = model(input_ids=step_in, past_key_values=past, use_cache=True)
                past = o.past_key_values
                logits = o.logits[:, -1, :].float() / max(temperature, 1e-6)
                logits[:, special_block] = float("-inf")
                probs = torch.softmax(_filter_logits(logits, top_k, top_p), dim=-1)
                nxt = torch.multinomial(probs, 1, generator=g).squeeze(1)
                nxt = torch.where(done, torch.full_like(nxt, tok.pad_id), nxt)
                ids = torch.cat([ids, nxt[:, None]], dim=1)
                done |= nxt == tok.eos_id
                step_in = nxt[:, None]
                if bool(done.all()):
                    break
        body = ids[:, 2:].tolist()
        for qi in range(len(ys)):
            out.append([tok.decode_body(body[qi * n_draws + k]) for k in range(n_draws)])
        if (b0 // batch_queries) % 10 == 0:
            print(f"[sample] {min(b0 + batch_queries, len(y_stars))}/{len(y_stars)}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Draw-level + tail metrics
# ---------------------------------------------------------------------------


def draw_metrics(cands: list[list[dict]], train_canon: set, full_arc: set) -> dict[str, Any]:
    tot = sum(len(c) for c in cands)
    valid = [d for c in cands for d in c if d["valid_parse"]]
    keys = [canon_key(d["metal_key"], d["linker_set"], d["topology"]) for d in valid]
    in_train = sum(1 for k in keys if k in train_canon)
    strict = [k for k in keys if k not in full_arc]
    per_q_unique = [len({canon_str(d["metal_key"], d["linker_set"], d["topology"]) for d in c if d["valid_parse"]})
                    for c in cands]
    return {
        "total_draws": tot,
        "valid_parse_draws": len(valid),
        "valid_parse_pct": 100.0 * len(valid) / max(tot, 1),
        "train_memorization_draw_pct": 100.0 * in_train / max(tot, 1),
        "arc_recovery_draw_pct": 100.0 * sum(1 for k in keys if k in full_arc and k not in train_canon) / max(tot, 1),
        "strict_novel_draw_pct": 100.0 * len(strict) / max(tot, 1),
        "unique_valid_recipes": len(set(keys)),
        "unique_strict_novel_recipes": len(set(strict)),
        "mean_unique_valid_per_query": float(np.mean(per_q_unique)) if per_q_unique else float("nan"),
    }


def tail_metrics(results: list, test_y: np.ndarray) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for (lo, hi), lab in zip(Y_BINS, Y_BIN_LABS):
        rows = [r for r in results if lo <= r.y_star < hi]
        dn = [r for r in rows if r.denovo and r.y_hat is not None]
        st = [r for r in dn if r.strict_novel]
        e = np.abs(np.array([r.y_hat - r.y_star for r in st], dtype=float))
        out[lab] = {
            "n_queries": len(rows),
            "denovo_pct": 100.0 * len(dn) / max(len(rows), 1),
            "strict_novel_pct": 100.0 * len(st) / max(len(rows), 1),
            "strict_novel_mae": float(e.mean()) if e.size else float("nan"),
            "strict_novel_mae_ci": list(bootstrap_ci(e)[1:]) if e.size > 1 else [float("nan")] * 2,
        }
    for q in (90, 95, 99):
        thr = float(np.quantile(test_y, q / 100.0))
        rows = [r for r in results if r.y_star >= thr]
        hit = [r for r in rows if r.denovo and r.strict_novel and r.y_hat is not None and r.y_hat >= thr]
        out[f"SR{100 - q}"] = {"y_threshold": thr, "n_queries": len(rows),
                               "success_pct": 100.0 * len(hit) / max(len(rows), 1)}
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mofgpt-dir", default=None)
    ap.add_argument("--train-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_train.csv")
    ap.add_argument("--test-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_test.csv")
    ap.add_argument("--labels-dir", type=Path, default=A29_LABELS)
    ap.add_argument("--bridge-dir", type=Path, default=None, help="Flagship bridge: exact 5k query IDs + Ours row")
    ap.add_argument("--cache-dir", type=Path, default=HERE / "icml_baselines" / "shared_cache")
    ap.add_argument("--out-dir", type=Path, default=HERE / "icml_baselines" / "sprint3c_mofgpt")
    ap.add_argument("--out-json", type=Path, default=HERE / "sprint3c_mofgpt_5k.json")
    ap.add_argument("--surrogate", type=Path, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--pormake-python", default=os.environ.get("ABL30_PORMAKE_PY", sys.executable))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-queries", type=int, default=5000)
    ap.add_argument("--n-draws", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu")
    ap.add_argument("--n-bins", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--holdout-frac", type=float, default=0.05)
    ap.add_argument("--temperature", type=float, default=None, help="default: MOFGPT config_generation.yaml")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--batch-queries", type=int, default=64)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--skip-assemble", action="store_true", help="smoke test: no PORMake/OOF")
    args = ap.parse_args(argv)

    import torch
    import yaml

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable -> cpu", flush=True)
        device = "cpu"

    mofgpt_dir = resolve_mofgpt_dir(args.mofgpt_dir)
    gen_cfg = yaml.safe_load((mofgpt_dir / "config" / "rl" / "config_generation.yaml").read_text())
    temperature = float(args.temperature if args.temperature is not None else gen_cfg.get("temperature", 0.7))
    top_k = int(args.top_k if args.top_k is not None else gen_cfg.get("top_k", 100))
    print(f"[mofgpt] bundle={mofgpt_dir} T={temperature} top_k={top_k} top_p={args.top_p}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.cache_dir / "ckpts"
    train, test = load_labels(args.train_csv, args.test_csv)
    queries = select_queries(test, max_queries=args.max_queries, seed=args.seed, bridge_dir=args.bridge_dir)
    print(f"[data] train={len(train)} test={len(test)} queries={len(queries)} N={args.n_draws}", flush=True)
    train_canon, full_arc = build_arc_sets(args.labels_dir, args.arc_zip)
    print(f"[novelty] train_canon={len(train_canon)} full_arc_canon={len(full_arc)}", flush=True)

    t_train = time.time()
    model, tok, edges, blob = train_mofgpt(
        train, mofgpt_dir=mofgpt_dir, ckpt=ckpt_dir / "mofgpt_arc_co2_wc.pt", device=device,
        n_bins=args.n_bins, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, warmup_ratio=args.warmup_ratio, holdout_frac=args.holdout_frac,
        seed=args.seed, retrain=args.retrain,
    )
    train_sec = time.time() - t_train

    qids = queries["material_id"].astype(str).tolist()
    ys = queries["y"].astype(float).tolist()
    t_gen = time.time()
    cands = sample_mofgpt(
        model, tok, edges, ys, n_draws=args.n_draws, temperature=temperature, top_k=top_k, top_p=args.top_p,
        max_new=int(blob["max_len"]), device=device, seed=args.seed, batch_queries=args.batch_queries,
    )
    gen_sec = time.time() - t_gen
    print(f"[sample] {len(qids)} queries x {args.n_draws} in {gen_sec:.1f}s", flush=True)

    rows = [{"query_id": q, "y": y, "cand_rank": k, **c} for q, y, cs in zip(qids, ys, cands) for k, c in enumerate(cs)]
    pd.DataFrame(rows).to_csv(args.out_dir / "mofgpt_candidates.csv.gz", index=False)
    dm = draw_metrics(cands, train_canon, full_arc)
    print(f"[draws] {json.dumps(dm)}", flush=True)

    cache = RecipeCache(args.cache_dir / "recipe_cache.jsonl")
    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    a30_ckpt = Path(os.environ.get("ABL30_CKPT_DIR", hydra / "singlerun" / "ablation_30_co2_wc_staged"))
    sur_path = args.surrogate or Path(os.environ.get("ABL30_SURROGATE", a30_ckpt / "arc_co2_wc_surrogate.joblib"))
    sur = ensure_surrogate(sur_path)
    if sur is None and not args.skip_assemble:
        raise SystemExit(f"FATAL: OOF surrogate missing at {sur_path}")
    uniq = list(dict.fromkeys(d["mofid"] for cs in cands for d in cs if d["valid_parse"]))
    n_cached_before = sum(1 for m in uniq if cache.get(canon_str(*m.split(";;"))) is not None)
    print(f"[cache] unique valid recipes={len(uniq)} already cached={n_cached_before}", flush=True)
    t_asm = time.time()
    if not args.skip_assemble:
        materialize_builds(
            uniq, cache=cache, out_dir=args.cache_dir, pool_mofid=args.train_csv, arc_zip=args.arc_zip,
            pormake_py=args.pormake_python, workers=args.workers, sur=sur, train_canon=train_canon,
            full_arc=full_arc,
        )
    else:
        for m in uniq:
            sp = m.split(";;")
            can, ck = canon_str(*sp), canon_key(*sp)
            if cache.get(can) is None:
                cache.upsert(RecipeCacheRow(canonical=can, precheck_ok=None, build_ok=False,
                                            strict_novel=ck not in full_arc,
                                            arc_recovery=(ck in full_arc) and (ck not in train_canon),
                                            error="skip_assemble"))
        cache.flush()
    asm_sec = time.time() - t_asm

    results = []
    for qid, y, cs in zip(qids, ys, cands):
        t0 = time.time()
        qr = select_and_score_query(cs, y_star=y, query_id=qid, cache=cache, train_canon=train_canon, t0=t0)
        qr.valid_recipe = any(c["valid_parse"] for c in cs)
        results.append(qr)
    pd.DataFrame([asdict(r) for r in results]).to_csv(args.out_dir / "mofgpt_query_results.csv", index=False)

    y_mean = float(train["y"].mean())
    summary = summarize_baseline("mofgpt", results, all_unique_recipes=[], n_draws=args.n_draws, train_y_mean=y_mean)
    summary["method"] = METHOD_LABEL
    summary["recipe_validity_pct"] = dm["valid_parse_pct"]
    summary["sec_per_query_generation"] = gen_sec / max(len(qids), 1)
    ours = hiflow_from_bridge(args.bridge_dir, qids, y_mean) if args.bridge_dir is not None else None

    payload = {
        "sprint": "3C",
        "method": METHOD_LABEL,
        "citation": "Badrinarayanan et al., J. Chem. Inf. Model. 65(17):9049-9060 (2025), doi:10.1021/acs.jcim.5c01625",
        "protocol": {
            "train_split": str(args.train_csv.name), "test_split": str(args.test_csv.name),
            "n_train": int(len(train)), "n_queries": int(len(qids)), "n_draws": int(args.n_draws),
            "selection": "OOF folds {0,1,2} closest to y*", "scoring": "OOF folds {3,4}",
            "novelty": "canonical (linker-sorted) recipe not in full ARC-MOF",
            "assembly": "shared recipe_cache.jsonl -> precheck -> PORMake de novo",
            "skip_assemble": bool(args.skip_assemble),
        },
        "adaptation": {
            "bundle": str(mofgpt_dir),
            "released_weights_used": False,
            "network": blob.get("network_source"),
            "network_config": {k: blob["base_cfg"].get(k) for k in ("n_embd", "n_layer", "n_head", "n_inner", "activation_function")},
            "string_format": "MOFGPT '<bbs>&&<topo>.cat0' (ARC-MOF moformer_mofid), building-block tokens",
            "conditioning": f"target-quantile prefix token ({tok.n_bins} bins on train y) replacing per-target RL",
            "optimiser": blob.get("optim"), "best_epoch": blob.get("epoch"), "holdout_val_nll": blob.get("val_nll"),
            "history": blob.get("history"),
            "sampling": {"temperature": temperature, "top_k": top_k, "top_p": args.top_p, "source": "config/rl/config_generation.yaml"},
            "vocab_size": tok.vocab_size,
        },
        "draw_metrics": dm,
        "summary": summary,
        "tail": tail_metrics(results, test["y"].to_numpy(float)),
        "hiflow_same_queries": ours,
        "timing_sec": {"train_or_load": train_sec, "generation": gen_sec, "assembly_oof": asm_sec,
                       "recipes_cached_before": n_cached_before, "recipes_unique": len(uniq)},
    }
    args.out_json.write_text(json.dumps(payload, indent=2, default=float))
    print(f"[done] {args.out_json}", flush=True)
    print(json.dumps({k: summary[k] for k in ("recipe_validity_pct", "buildable_success_pct", "denovo_query_rate_pct",
                                              "strict_novel_query_pct", "strict_novel_unique", "strict_novel_mae",
                                              "strict_novel_r")}, indent=2, default=float), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
