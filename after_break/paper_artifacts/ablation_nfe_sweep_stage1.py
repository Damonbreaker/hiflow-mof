#!/usr/bin/env python3
"""Stage-1 HiFlow-MOF CFM NFE (ODE step) sweep — read-only vs Flagship ckpts/bridges.

Fixes --seed 0 and identical per-query z0 noise, then sweeps S ∈ {1,2,5,10,20,50}
on frozen Goal1LatentCFM + frozen Goal2AR decode. Metrics reuse the ICML shared
recipe_cache.jsonl (no new builds).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A29_LABELS = ROOT / "after_break" / "ablation_29_arc_moformer_jepa" / "labels"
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
    load_labels,
    select_queries,
)
from staged_models import Goal1LatentCFM  # noqa: E402


DEFAULT_STEPS = (1, 2, 5, 10, 20, 50)


@torch.no_grad()
def make_z0(
    cfm: Goal1LatentCFM,
    *,
    seed: int,
    query_index: int,
    device: str,
) -> torch.Tensor:
    """Deterministic noise prior latent in z-space (N(z_mean, z_std)), independent of NFE."""
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed) + 10007 * int(query_index) + 17)
    z0 = torch.randn(1, cfm.d_model, generator=g) * cfm.z_std.cpu() + cfm.z_mean.cpu()
    return z0.to(device)


@torch.no_grad()
def sample_from_z0(
    cfm: Goal1LatentCFM,
    z0: torch.Tensor,
    y_star: float,
    *,
    n_steps: int,
    cfg_scale: float,
    device: str,
) -> torch.Tensor:
    y = torch.tensor([float(y_star)], dtype=torch.float32, device=device)
    return cfm.sample_z(
        None, y, y_neigh=None, n_steps=n_steps, cfg_scale=cfg_scale, start_mode="noise", z0=z0,
    )


def summarize_nfe(
    n_steps: int,
    preds: list[dict[str, Any]],
    ys: list[float],
    cache: RecipeCache,
    ms_per_query: float,
) -> dict[str, Any]:
    n = max(len(preds), 1)
    n_valid = sum(1 for p in preds if p.get("valid"))
    n_strict = sum(1 for p in preds if p.get("strict_novel"))
    uniq = {p["canonical"] for p in preds if p.get("strict_novel") and p.get("canonical")}
    row: dict[str, Any] = {
        "n_steps": int(n_steps),
        "n": len(preds),
        "valid_pct": 100.0 * n_valid / n,
        "strict_novel_pct": 100.0 * n_strict / n,
        "strict_uniq": int(len(uniq)),
        "ms_per_query": float(ms_per_query),
    }
    row.update(cache_metrics(preds, ys, cache))
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cfg-scale", type=float, default=2.5)
    ap.add_argument(
        "--n-steps-list",
        type=int,
        nargs="+",
        default=list(DEFAULT_STEPS),
        help="ODE step counts to sweep (default: 1 2 5 10 20 50)",
    )
    ap.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Goal2AR decode temperature; <=0 → greedy (deterministic)",
    )
    ap.add_argument("--lrf-ckpt", type=Path, default=None)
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
        default=HERE / "icml_baselines" / "ablation_nfe_sweep_stage1.json",
    )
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
    if not lrf.is_file():
        alt = ROOT / "release_repo" / "hiflow-mof" / "checkpoints" / "lrf.pt"
        if alt.is_file():
            lrf = alt
    if not lrf.is_file():
        # also accept goal1.pt naming
        for cand in (a30_ckpt / "goal1.pt", a30_ckpt / "goal1_cfm_noise.pt"):
            if cand.is_file():
                lrf = cand
                break
    if not lrf.is_file():
        raise SystemExit(f"FATAL: missing Stage-1 CFM ckpt: {lrf}")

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
    print(f"[data] train={len(train)} queries={len(queries)} seed={args.seed}", flush=True)
    if len(queries) == 0:
        raise SystemExit("FATAL: no test queries")

    train_canon, full_arc = build_arc_sets(args.labels_dir, arc_zip)
    print(f"[novelty] train_canon={len(train_canon)} full_arc≈{len(full_arc)}", flush=True)

    cache_path = args.cache_dir / "recipe_cache.jsonl"
    cache = RecipeCache(cache_path)
    print(f"[cache] {cache_path} rows={len(cache.rows)}", flush=True)

    print(f"[load] Stage-1 CFM + Goal2AR ← {lrf}", flush=True)
    cfm = load_flagship_cfm(lrf, device)
    goal2 = cfm.goal2
    goal2.eval()
    for p in goal2.parameters():
        p.requires_grad_(False)

    # Precompute identical z0 per query (shared across all NFE arms)
    z0s: list[torch.Tensor] = []
    ys: list[float] = []
    for qi, (_, row) in enumerate(queries.iterrows()):
        y = float(row["y"])
        ys.append(y)
        z0s.append(make_z0(cfm, seed=args.seed, query_index=qi, device=device))
    print(f"[z0] precomputed {len(z0s)} identical noise starts", flush=True)

    results = []
    for S in args.n_steps_list:
        print(f"[nfe] S={S}", flush=True)
        preds = []
        t0 = time.time()
        for qi, z0 in enumerate(z0s):
            z = sample_from_z0(
                cfm, z0, ys[qi], n_steps=int(S), cfg_scale=args.cfg_scale, device=device,
            )
            pred = decode_from_z(goal2, z, temperature=args.temperature)
            preds.append(label_recipe(pred, train_canon, full_arc))
            if (qi + 1) % 100 == 0 or qi + 1 == len(z0s):
                print(f"  [{qi + 1}/{len(z0s)}]", flush=True)
        elapsed = time.time() - t0
        ms = 1000.0 * elapsed / max(len(z0s), 1)
        row = summarize_nfe(int(S), preds, ys, cache, ms)
        results.append(row)
        print(
            f"  valid={row['valid_pct']:.1f}% strict={row['strict_novel_pct']:.1f}% "
            f"uniq={row['strict_uniq']} mae={row['cached_all_mae']} "
            f"r={row['cached_all_r']} ms/q={row['ms_per_query']:.1f}",
            flush=True,
        )

    cols = [
        "n_steps", "valid_pct", "strict_novel_pct", "strict_uniq",
        "cached_all_mae", "cached_all_r", "cached_strict_mae", "cached_strict_r",
        "ms_per_query",
    ]
    print("\n### Stage-1 NFE sweep\n", flush=True)
    print_md_table(results, cols)

    payload = {
        "lrf_ckpt": str(lrf),
        "seed": args.seed,
        "cfg_scale": args.cfg_scale,
        "temperature": args.temperature,
        "n_queries": len(queries),
        "n_steps_list": list(args.n_steps_list),
        "cache": str(cache_path),
        "bridge": str(bridge) if bridge else None,
        "arms": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"[done] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
