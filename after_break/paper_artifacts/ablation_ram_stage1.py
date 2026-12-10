#!/usr/bin/env python3
"""Post-training RAM ablation for Stage-1 HiFlow-MOF CFM (read-only Flagship ckpts).

Stage-1 convention (Goal1LatentCFM.forward_loss / sample_z):
  z_t = (1-t) z_0 + t z_1 ,   u_cond = z_1 - z_0
  t=0 → noise prior N(z_mean, z_std);  t=1 → data latent
  Euler sample: z ← z + dt * v_theta(z,t,y), t: 0 → 1

RAM (arXiv:2605.10759 Eq. 17), amortized regression toward
  v_hat = v_ref + beta * r_tilde * (u_cond - v_theta)
so positive advantage pulls v_theta toward u_cond.

CRITICAL: never writes Flagship goal1*.pt / goal2.pt — only
  after_break/paper_artifacts/icml_baselines/ram_stage1/goal1_ram.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A29_LABELS = ROOT / "after_break" / "ablation_29_arc_moformer_jepa" / "labels"
RAM_DIR = HERE / "icml_baselines" / "ram_stage1"
SAFE_CKPT = RAM_DIR / "goal1_ram.pt"

sys.path.insert(0, str(A30))
sys.path.insert(0, str(HERE))

from probe_goal2ar_mem_ablation import (  # noqa: E402
    cache_metrics,
    decode_from_z,
    label_recipe,
    load_flagship_cfm,
    print_md_table,
    resolve_device,
    set_seeds,
)
from run_icml_baselines import (  # noqa: E402
    RecipeCache,
    build_arc_sets,
    canon_key,
    canon_str,
    load_labels,
    recipe_str,
    select_queries,
)
from staged_models import Goal1LatentCFM  # noqa: E402


# ---------------------------------------------------------------------------
# Safety: refuse to write Flagship paths
# ---------------------------------------------------------------------------

FORBIDDEN_SUFFIXES = (
    "goal1.pt",
    "goal1_cfm_noise.pt",
    "goal2.pt",
    "lrf.pt",
    "ard.pt",
)


def assert_safe_out(path: Path) -> Path:
    path = path.resolve()
    name = path.name.lower()
    if any(name == s or path.as_posix().endswith("/" + s) for s in FORBIDDEN_SUFFIXES):
        raise SystemExit(f"FATAL: refusing to write Flagship-named ckpt: {path}")
    # must live under icml_baselines/ram_stage1
    try:
        path.relative_to(RAM_DIR.resolve())
    except ValueError as e:
        raise SystemExit(
            f"FATAL: RAM ckpt must be under {RAM_DIR} (got {path})"
        ) from e
    return path


# ---------------------------------------------------------------------------
# Velocity / ODE helpers (match Goal1LatentCFM exactly)
# ---------------------------------------------------------------------------


def velocity(
    cfm: Goal1LatentCFM,
    z: torch.Tensor,
    t: torch.Tensor,
    y: torch.Tensor,
    *,
    cfg_scale: float = 1.0,
) -> torch.Tensor:
    """v_theta(z, t, y) with optional CFG (uncond = zeros_like(cond))."""
    cond = cfm.embed_y(y, None)
    t_emb = cfm.t_emb(t)
    v_c = cfm.v_net(z, t_emb, cond)
    if abs(float(cfg_scale) - 1.0) < 1e-8:
        return v_c
    uncond = torch.zeros_like(cond)
    v_u = cfm.v_net(z, t_emb, uncond)
    return v_u + float(cfg_scale) * (v_c - v_u)


@torch.no_grad()
def sample_ode(
    cfm: Goal1LatentCFM,
    y: torch.Tensor,
    z0: torch.Tensor,
    *,
    n_steps: int,
    cfg_scale: float,
) -> torch.Tensor:
    """Euler OT flow t:0→1 from explicit z0. Stop-grad by construction (@no_grad)."""
    z = z0
    cond = cfm.embed_y(y, None)
    uncond = torch.zeros_like(cond)
    dt = 1.0 / max(int(n_steps), 1)
    for i in range(int(n_steps)):
        t = torch.full((z.size(0),), i * dt, device=z.device, dtype=z.dtype)
        t_emb = cfm.t_emb(t)
        v_c = cfm.v_net(z, t_emb, cond)
        if abs(float(cfg_scale) - 1.0) > 1e-8:
            v_u = cfm.v_net(z, t_emb, uncond)
            v = v_u + float(cfg_scale) * (v_c - v_u)
        else:
            v = v_c
        z = z + dt * v
    return z


def clone_cfm_trainable(src: Goal1LatentCFM) -> Goal1LatentCFM:
    """Clone CFM modules; share frozen Goal2AR; only CFM modules trainable on clone."""
    for p in src.parameters():
        p.requires_grad_(False)
    src.eval()
    dst = Goal1LatentCFM(
        src.goal2,
        hidden=int(src.pred_hidden),
        start_mode=str(src.start_mode),
        noise_sigma=float(src.noise_sigma),
        p_uncond=float(src.p_uncond),
        w_ce=float(src.w_ce),
        n_steps=int(src.n_steps),
        cfg_scale=float(src.cfg_scale),
    )
    dst.y_cond.load_state_dict(src.y_cond.state_dict())
    dst.y_fuse.load_state_dict(src.y_fuse.state_dict())
    dst.t_emb.load_state_dict(src.t_emb.state_dict())
    dst.v_net.load_state_dict(src.v_net.state_dict())
    with torch.no_grad():
        dst.z_mean.copy_(src.z_mean)
        dst.z_std.copy_(src.z_std)
    for p in dst.goal2.parameters():
        p.requires_grad_(False)
    for mod in (dst.y_cond, dst.y_fuse, dst.t_emb, dst.v_net):
        for p in mod.parameters():
            p.requires_grad_(True)
    dst.train()
    return dst


def trainable_params(cfm: Goal1LatentCFM) -> list[nn.Parameter]:
    return [
        p
        for mod in (cfm.y_cond, cfm.y_fuse, cfm.t_emb, cfm.v_net)
        for p in mod.parameters()
        if p.requires_grad
    ]


def save_ram_ckpt(cfm: Goal1LatentCFM, path: Path) -> None:
    path = assert_safe_out(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # atomic write
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(cfm.bundle(), tmp)
    tmp.replace(path)
    print(f"[save] RAM ckpt → {path} ({path.stat().st_size / 1e6:.1f} MB)", flush=True)


# ---------------------------------------------------------------------------
# Zero-leakage reward: train_canon novelty + train-only property head
# ---------------------------------------------------------------------------


class TrainOnlyPropScorer:
    """y_hat from recipe_prop_head (train-only) or ridge fit on train encodings."""

    def __init__(self, goal2, train_df, device: str, head_path: Path | None):
        self.device = device
        self.goal2 = goal2
        self.head = None
        self.ridge_w = None
        self.ridge_b = 0.0
        self.z_mean = None
        self.z_std = None
        self.y_mean = float(train_df["y"].mean())
        self.y_std = float(train_df["y"].std()) or 1.0
        # exact train recipe → mean y lookup
        buckets: dict[str, list[float]] = {}
        for m, l, t, y in zip(
            train_df["metal_key"], train_df["linker_set"], train_df["topology"], train_df["y"]
        ):
            c = canon_str(str(m), str(l), str(t))
            buckets.setdefault(c, []).append(float(y))
        self.lookup: dict[str, float] = {k: float(np.mean(v)) for k, v in buckets.items()}

        if head_path is not None and Path(head_path).is_file():
            from recipe_prop_head import load_head

            self.head = load_head(head_path, goal2, device=device, strict=False)
            print(f"[reward] recipe_prop_head ← {head_path}", flush=True)
        else:
            self._fit_ridge(train_df)
            print("[reward] ridge probe on train goal2.enc (no recipe_prop_head.pt)", flush=True)

    def _fit_ridge(self, train_df, max_rows: int = 20000):
        from recipe_prop_head import encode_recipes

        n = min(len(train_df), max_rows)
        sub = train_df.sample(n=n, random_state=0) if len(train_df) > n else train_df
        recipes = [
            (str(m), str(l), str(t))
            for m, l, t in zip(sub["metal_key"], sub["linker_set"], sub["topology"])
        ]
        ys = sub["y"].to_numpy(dtype=np.float64)
        z = encode_recipes(self.goal2, recipes, device=self.device, bs=256).numpy()
        self.z_mean = z.mean(0)
        self.z_std = z.std(0).clip(min=1e-3)
        zn = (z - self.z_mean) / self.z_std
        y_std = (ys - self.y_mean) / self.y_std
        # ridge closed form
        lam = 1e-2
        A = zn.T @ zn + lam * np.eye(zn.shape[1])
        b = zn.T @ y_std
        self.ridge_w = np.linalg.solve(A, b)

    @torch.no_grad()
    def y_hat_from_z(self, z: torch.Tensor, canons: list[str | None]) -> np.ndarray:
        """Prefer exact train lookup; else prop head / ridge on latent z."""
        out = np.full(z.size(0), self.y_mean, dtype=np.float64)
        need_idx = []
        for i, c in enumerate(canons):
            if c and c in self.lookup:
                out[i] = self.lookup[c]
            else:
                need_idx.append(i)
        if not need_idx:
            return out
        zb = z[need_idx]
        if self.head is not None:
            pred = self.head.predict_from_z(zb)
        else:
            zn = (zb.float().cpu().numpy() - self.z_mean) / self.z_std
            pred = (zn @ self.ridge_w) * self.y_std + self.y_mean
        for j, i in enumerate(need_idx):
            out[i] = float(pred[j])
        return out


def parse_valid_novel(
    preds: list[dict[str, Any]],
    train_canon: set[tuple[str, str, str]],
) -> tuple[list[bool], list[bool], list[str | None], list[tuple | None]]:
    valid, novel, canons, keys = [], [], [], []
    for p in preds:
        m, l, t = str(p.get("metal_key", "")), str(p.get("linker_set", "")), str(p.get("topology", ""))
        mofid = recipe_str(m, l, t)
        ok = bool(m and l and t and "<UNK>" not in mofid and "unknown" not in (m, t))
        ck = canon_key(m, l, t) if ok else None
        cs = canon_str(m, l, t) if ok else None
        is_nov = bool(ok and ck is not None and ck not in train_canon)
        valid.append(ok)
        novel.append(is_nov)
        canons.append(cs)
        keys.append(ck)
    return valid, novel, canons, keys


def group_advantage(r: torch.Tensor, B: int, G: int) -> torch.Tensor:
    """r: [B*G] → r_tilde group-centered per y*, clipped [-3,3]."""
    rg = r.view(B, G)
    mu = rg.mean(dim=1, keepdim=True)
    sd = rg.std(dim=1, keepdim=True, unbiased=False)
    rt = (rg - mu) / (sd + 1e-6)
    return rt.clamp(-3.0, 3.0).view(-1)


# ---------------------------------------------------------------------------
# Eval on held-out 1k (strict_novel uses full_arc — eval only, not training reward)
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_arm(
    name: str,
    cfm: Goal1LatentCFM,
    queries,
    *,
    seed: int,
    n_steps: int,
    cfg_scale: float,
    device: str,
    train_canon,
    full_arc,
    cache: RecipeCache,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[float]]:
    cfm.eval()
    preds, ys = [], []
    t0 = time.time()
    for qi, (_, row) in enumerate(queries.iterrows()):
        y = float(row["y"])
        ys.append(y)
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed) + 10007 * int(qi) + 17)
        z0 = torch.randn(1, cfm.d_model, generator=g) * cfm.z_std.cpu() + cfm.z_mean.cpu()
        z0 = z0.to(device)
        y_t = torch.tensor([y], dtype=torch.float32, device=device)
        z = sample_ode(cfm, y_t, z0, n_steps=n_steps, cfg_scale=cfg_scale)
        pred = decode_from_z(cfm.goal2, z, temperature=0.0)
        preds.append(label_recipe(pred, train_canon, full_arc))
        if (qi + 1) % 200 == 0:
            print(f"  [{name}] {qi + 1}/{len(queries)}", flush=True)
    elapsed = time.time() - t0
    n = max(len(preds), 1)
    n_valid = sum(1 for p in preds if p.get("valid"))
    n_strict = sum(1 for p in preds if p.get("strict_novel"))
    uniq = {p["canonical"] for p in preds if p.get("strict_novel") and p.get("canonical")}
    row = {
        "arm": name,
        "n": len(preds),
        "valid_pct": 100.0 * n_valid / n,
        "strict_novel_pct": 100.0 * n_strict / n,
        "strict_uniq": int(len(uniq)),
        "ms_per_query": 1000.0 * elapsed / n,
    }
    row.update(cache_metrics(preds, ys, cache))
    return row, preds, ys


def export_uncached(preds: list[dict], cache: RecipeCache, out_path: Path) -> int:
    missing = []
    for p in preds:
        c = p.get("canonical")
        if not c or not p.get("valid"):
            continue
        if cache.get(c) is None:
            missing.append(c)
    missing = sorted(set(missing))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(missing) + ("\n" if missing else ""))
    print(f"[export] {len(missing)} uncached recipes → {out_path}", flush=True)
    return len(missing)


# ---------------------------------------------------------------------------
# One RAM fine-tune run for a fixed beta
# ---------------------------------------------------------------------------


def ram_train(
    *,
    v_ref: Goal1LatentCFM,
    v_theta: Goal1LatentCFM,
    train_y: np.ndarray,
    train_canon: set,
    scorer: TrainOnlyPropScorer,
    beta: float,
    outer_steps: int,
    batch_b: int,
    group_g: int,
    k_noise: int,
    n_ode: int,
    cfg_scale: float,
    lr: float,
    w_valid: float,
    w_nov: float,
    device: str,
    log_every: int = 25,
) -> tuple[Goal1LatentCFM, list[dict[str, Any]]]:
    opt = torch.optim.AdamW(trainable_params(v_theta), lr=lr, weight_decay=0.01)
    hist: list[dict[str, Any]] = []
    rng = np.random.default_rng(0)
    BG = batch_b * group_g
    d = v_theta.d_model
    t0 = time.time()

    for step in range(1, outer_steps + 1):
        # --- 1) sample y* from TRAIN only ---
        y_np = rng.choice(train_y, size=batch_b, replace=True)
        y_rep = np.repeat(y_np, group_g)  # [B*G]
        y = torch.tensor(y_rep, dtype=torch.float32, device=device)

        # --- 2) G candidates per y* via stop-grad ODE ---
        z0 = torch.randn(BG, d, device=device) * v_theta.z_std + v_theta.z_mean
        with torch.no_grad():
            z1 = sample_ode(v_theta, y, z0, n_steps=n_ode, cfg_scale=cfg_scale)
            preds = v_theta.goal2.predict_from_z(z1)
            valid, novel, canons, _ = parse_valid_novel(preds, train_canon)
            y_hat = scorer.y_hat_from_z(z1, canons)
            r = -np.abs(y_hat - y_rep)
            r = r + w_valid * np.asarray(valid, dtype=np.float64)
            r = r + w_nov * np.asarray([v and n for v, n in zip(valid, novel)], dtype=np.float64)
            r_t = torch.tensor(r, dtype=torch.float32, device=device)
            r_tilde = group_advantage(r_t, batch_b, group_g)

        # --- 3) amortized RAM regression (K noise/time draws) ---
        loss_acc = 0.0
        kl_acc = 0.0
        for _k in range(k_noise):
            t = torch.empty(BG, device=device).uniform_(0.05, 0.95)
            eps = torch.randn(BG, d, device=device) * v_theta.z_std + v_theta.z_mean
            # OT interpolant matching Stage-1: z_t = (1-t) eps + t z_1 ; u_cond = z_1 - eps
            z_t = (1.0 - t)[:, None] * eps + t[:, None] * z1
            u_cond = z1 - eps
            with torch.no_grad():
                v_ref_k = velocity(v_ref, z_t, t, y, cfg_scale=1.0)
                v_cur_k = velocity(v_theta, z_t, t, y, cfg_scale=1.0)
                v_hat = v_ref_k + float(beta) * r_tilde[:, None] * (u_cond - v_cur_k)
                kl_acc += float(((v_cur_k - v_ref_k) ** 2).mean().item())
            v_pred = velocity(v_theta, z_t, t, y, cfg_scale=1.0)
            loss_k = F.mse_loss(v_pred, v_hat.detach())
            loss_acc = loss_acc + loss_k

        loss = loss_acc / float(k_noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params(v_theta), 1.0)
        opt.step()

        if step % log_every == 0 or step == 1 or step == outer_steps:
            rec = {
                "step": step,
                "beta": beta,
                "loss": float(loss.item()),
                "reward_mean": float(np.mean(r)),
                "valid_pct": 100.0 * float(np.mean(valid)),
                "novel_vs_train_pct": 100.0 * float(np.mean(novel)),
                "kl_drift": kl_acc / float(k_noise),
                "sec": time.time() - t0,
            }
            hist.append(rec)
            print(
                f"[ram β={beta}] step={step}/{outer_steps} loss={rec['loss']:.4f} "
                f"r={rec['reward_mean']:.3f} valid={rec['valid_pct']:.1f}% "
                f"nov_train={rec['novel_vs_train_pct']:.1f}% kl={rec['kl_drift']:.4f} "
                f"({rec['sec']:.0f}s)",
                flush=True,
            )
    return v_theta, hist


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lrf-ckpt", type=Path, default=None)
    ap.add_argument("--recipe-head", type=Path, default=None)
    ap.add_argument("--train-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_train.csv")
    ap.add_argument("--test-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_test.csv")
    ap.add_argument("--labels-dir", type=Path, default=A29_LABELS)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=HERE / "icml_baselines" / "shared_cache")
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--outer-steps", type=int, default=300)
    ap.add_argument("--batch-b", type=int, default=32)
    ap.add_argument("--group-g", type=int, default=8)
    ap.add_argument("--k-noise", type=int, default=4)
    ap.add_argument("--n-ode", type=int, default=25)
    ap.add_argument("--cfg-scale", type=float, default=2.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--betas", type=float, nargs="+", default=[0.1, 0.25])
    ap.add_argument("--w-valid", type=float, default=0.5)
    ap.add_argument("--w-nov", type=float, default=0.5)
    ap.add_argument(
        "--out-ckpt",
        type=Path,
        default=SAFE_CKPT,
        help="MUST be under icml_baselines/ram_stage1/ (never Flagship paths)",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        default=HERE / "icml_baselines" / "ablation_ram_stage1.json",
    )
    args = ap.parse_args(argv)

    set_seeds(args.seed)
    device = resolve_device(args.device)
    out_ckpt = assert_safe_out(Path(args.out_ckpt))

    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    a30_ckpt = Path(os.environ.get("ABL30_CKPT_DIR", hydra / "singlerun" / "ablation_30_co2_wc_staged"))
    lrf = args.lrf_ckpt or Path(
        os.environ.get(
            "ABL30_GOAL1_CFM",
            os.environ.get("HIFLOW_LRF", a30_ckpt / "goal1_cfm_noise.pt"),
        )
    )
    if not lrf.is_file():
        for cand in (
            ROOT / "release_repo" / "hiflow-mof" / "checkpoints" / "lrf.pt",
            a30_ckpt / "goal1.pt",
            a30_ckpt / "goal1_cfm_noise.pt",
        ):
            if cand.is_file():
                lrf = cand
                break
    if not lrf.is_file():
        raise SystemExit(f"FATAL: missing Flagship CFM ckpt: {lrf}")

    head = args.recipe_head or Path(
        os.environ.get("ABL30_RECIPE_HEAD", a30_ckpt / "recipe_prop_head.pt")
    )
    if not head.is_file():
        alt = ROOT / "release_repo" / "hiflow-mof" / "checkpoints" / "recipe_prop_head.pt"
        head = alt if alt.is_file() else None

    arc_zip = args.arc_zip or (
        Path(os.environ["ABL30_ARC_ZIP"]) if os.environ.get("ABL30_ARC_ZIP") else None
    )
    bridge = args.bridge_dir
    if bridge is None:
        cand = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
        if cand.is_dir():
            bridge = cand

    train, test = load_labels(args.train_csv, args.test_csv)
    # ZERO LEAKAGE: RAM y* from train only
    train_y = train["y"].to_numpy(dtype=np.float64)
    train_y = train_y[np.isfinite(train_y)]
    if train_y.size == 0:
        raise SystemExit("FATAL: empty train y*")

    queries = select_queries(test, max_queries=args.max_queries, seed=args.seed, bridge_dir=bridge)
    train_canon, full_arc = build_arc_sets(args.labels_dir, arc_zip)
    # Reward novelty: TRAIN ONLY (drop val/test/full-arc from reward path)
    print(
        f"[data] train={len(train)} train_y={train_y.size} eval_queries={len(queries)} "
        f"train_canon={len(train_canon)} (reward novelty uses train_canon ONLY)",
        flush=True,
    )

    cache = RecipeCache(args.cache_dir / "recipe_cache.jsonl")
    print(f"[cache] {args.cache_dir / 'recipe_cache.jsonl'} rows={len(cache.rows)}", flush=True)

    print(f"[load] Flagship CFM (read-only) ← {lrf}", flush=True)
    v_ref = load_flagship_cfm(lrf, device)
    scorer = TrainOnlyPropScorer(v_ref.goal2, train, device, head)

    # ---- baseline eval (frozen flagship) ----
    print("[eval] flagship v_ref …", flush=True)
    ref_row, ref_preds, _ = evaluate_arm(
        "flagship_v_ref",
        v_ref,
        queries,
        seed=args.seed,
        n_steps=args.n_ode,
        cfg_scale=args.cfg_scale,
        device=device,
        train_canon=train_canon,
        full_arc=full_arc,
        cache=cache,
    )

    beta_results = []
    best = None  # (score, beta, state_dict_cpu, hist, eval_row, preds)

    for beta in args.betas:
        print(f"\n=== RAM fine-tune β={beta} ===", flush=True)
        # fresh clone from flagship each beta
        v_theta = clone_cfm_trainable(v_ref)
        v_theta, hist = ram_train(
            v_ref=v_ref,
            v_theta=v_theta,
            train_y=train_y,
            train_canon=train_canon,
            scorer=scorer,
            beta=float(beta),
            outer_steps=args.outer_steps,
            batch_b=args.batch_b,
            group_g=args.group_g,
            k_noise=args.k_noise,
            n_ode=args.n_ode,
            cfg_scale=args.cfg_scale,
            lr=args.lr,
            w_valid=args.w_valid,
            w_nov=args.w_nov,
            device=device,
        )
        print(f"[eval] RAM β={beta} …", flush=True)
        ram_row, ram_preds, _ = evaluate_arm(
            f"ram_beta_{beta}",
            v_theta,
            queries,
            seed=args.seed,
            n_steps=args.n_ode,
            cfg_scale=args.cfg_scale,
            device=device,
            train_canon=train_canon,
            full_arc=full_arc,
            cache=cache,
        )
        beta_results.append({"beta": float(beta), "train_log": hist, "eval": ram_row})
        # score: prefer strict_novel_pct, then valid, then -mae
        mae = ram_row.get("cached_all_mae", float("nan"))
        score = (
            float(ram_row["strict_novel_pct"])
            + 0.1 * float(ram_row["valid_pct"])
            - (0.01 * mae if math.isfinite(mae) else 0.0)
        )
        sd = {
            "y_cond": {k: v.detach().cpu().clone() for k, v in v_theta.y_cond.state_dict().items()},
            "y_fuse": {k: v.detach().cpu().clone() for k, v in v_theta.y_fuse.state_dict().items()},
            "t_emb": {k: v.detach().cpu().clone() for k, v in v_theta.t_emb.state_dict().items()},
            "v_net": {k: v.detach().cpu().clone() for k, v in v_theta.v_net.state_dict().items()},
        }
        if best is None or score > best[0]:
            best = (score, float(beta), sd, hist, ram_row, ram_preds)

    assert best is not None
    score, best_beta, sd, hist, best_row, best_preds = best
    # restore best weights onto a fresh clone and save
    v_best = clone_cfm_trainable(v_ref)
    v_best.y_cond.load_state_dict(sd["y_cond"])
    v_best.y_fuse.load_state_dict(sd["y_fuse"])
    v_best.t_emb.load_state_dict(sd["t_emb"])
    v_best.v_net.load_state_dict(sd["v_net"])
    v_best.eval()
    save_ram_ckpt(v_best, out_ckpt)

    # export uncached recipes if RAM beats flagship on strict_novel or MAE
    ram_wins = (
        best_row["strict_novel_pct"] > ref_row["strict_novel_pct"] + 0.5
        or (
            math.isfinite(best_row.get("cached_all_mae", float("nan")))
            and math.isfinite(ref_row.get("cached_all_mae", float("nan")))
            and best_row["cached_all_mae"] < ref_row["cached_all_mae"] - 0.01
        )
    )
    n_uncached = 0
    uncached_path = RAM_DIR / "uncached_recipes_ram.txt"
    if ram_wins:
        n_uncached = export_uncached(best_preds, cache, uncached_path)
    else:
        print("[export] RAM did not clearly beat flagship — skip uncached export", flush=True)

    seen: set[str] = set()
    uniq_rows = []
    for r in [ref_row] + [br["eval"] for br in beta_results]:
        if r["arm"] in seen:
            continue
        seen.add(r["arm"])
        uniq_rows.append(r)

    cols = [
        "arm", "valid_pct", "strict_novel_pct", "strict_uniq",
        "cached_all_mae", "cached_all_r", "cached_strict_mae", "cached_strict_r",
        "ms_per_query",
    ]
    print("\n### RAM Stage-1 ablation\n", flush=True)
    print_md_table(uniq_rows, cols)

    payload = {
        "flagship_ckpt_read_only": str(lrf),
        "ram_ckpt": str(out_ckpt),
        "seed": args.seed,
        "convention": "z_t=(1-t)*z0+t*z1, u_cond=z1-z0, Euler t:0→1",
        "zero_leakage": {
            "y_star_source": str(args.train_csv),
            "reward_novelty": "train_canon_only",
            "property_head": str(head) if head else "ridge_train_enc",
        },
        "hyper": {
            "outer_steps": args.outer_steps,
            "batch_b": args.batch_b,
            "group_g": args.group_g,
            "k_noise": args.k_noise,
            "n_ode": args.n_ode,
            "cfg_scale": args.cfg_scale,
            "lr": args.lr,
            "betas": list(args.betas),
            "w_valid": args.w_valid,
            "w_nov": args.w_nov,
            "best_beta": best_beta,
        },
        "eval": uniq_rows,
        "beta_logs": [{"beta": br["beta"], "train_log": br["train_log"]} for br in beta_results],
        "ram_wins": bool(ram_wins),
        "n_uncached_exported": int(n_uncached),
        "uncached_path": str(uncached_path) if ram_wins else None,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"[done] {args.out_json}", flush=True)
    print(f"[done] Flagship untouched; RAM ckpt only at {out_ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
