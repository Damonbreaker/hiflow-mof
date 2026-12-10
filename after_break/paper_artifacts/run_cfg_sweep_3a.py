#!/usr/bin/env python3
"""Sprint 3A — frozen Stage-1 LRF CFG scale sweep on 1k test queries (read-only).

Sweeps classifier-free guidance $s$ with fixed $S{=}25$ Euler steps and $N{=}64$
independent noise draws per query. Reports validity / novelty / shared-cache
buildability (+ optional local PORMake fallback) and OOF surrogate MAE/$r$.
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
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A29_LABELS = ROOT / "after_break" / "ablation_29_arc_moformer_jepa" / "labels"
sys.path.insert(0, str(A30))
sys.path.insert(0, str(HERE))

from generate_combined_ar import (  # noqa: E402
    _canon_key,
    _rank_candidates,
    _recipe_key,
    _syntactic_ok,
)
from probe_goal2ar_mem_ablation import (  # noqa: E402
    cache_metrics,
    decode_from_z,
    label_recipe,
    load_flagship_cfm,
    resolve_device,
    set_seeds,
)
from ablation_nfe_sweep_stage1 import sample_from_z0  # noqa: E402
from run_icml_baselines import (  # noqa: E402
    RecipeCache,
    build_arc_sets,
    canon_str,
    load_labels,
    materialize_builds,
    pearson_r,
    select_queries,
    split_recipe,
    score_cif_oof,
)
from eval_pore_realism import _density_g_cm3, _probe_void_metrics  # noqa: E402

try:
    import joblib

    def _load_sur(path: Path):
        return joblib.load(path)
except Exception:
    joblib = None  # type: ignore

CFG_SCALES = (0.0, 1.0, 1.5, 2.5, 3.5)
N_STEPS = 25
N_DRAWS = 64
REF_CFG_LO = 0.0
REF_CFG_HI = 2.5


def _train_recipe_sets(pool_csv: Path) -> tuple[set, set | None, set]:
    pm = pd.read_csv(pool_csv).dropna(subset=["metal_key", "linker_set", "topology"])
    train_recipes = set(zip(pm.metal_key.astype(str), pm.linker_set.astype(str), pm.topology.astype(str)))
    known = {
        "metal": set(pm.metal_key.astype(str)),
        "topo": set(pm.topology.astype(str)),
        "linker": {c for s in pm.linker_set.astype(str) for c in s.split("|") if c},
    }
    canon_train = {_canon_key(k) for k in train_recipes}
    return train_recipes, known, canon_train


@torch.no_grad()
def _draw_candidates(
    cfm,
    goal2,
    *,
    y: float,
    query_index: int,
    seed: int,
    cfg_scale: float,
    n_draws: int,
    n_steps: int,
    device: str,
) -> list[dict[str, Any]]:
    out = []
    for si in range(n_draws):
        g = torch.Generator(device="cpu")
        g.manual_seed(int(seed) + 10007 * int(query_index) + 131 * si + 17)
        z0 = torch.randn(1, cfm.d_model, generator=g) * cfm.z_std.cpu() + cfm.z_mean.cpu()
        z0 = z0.to(device)
        z = sample_from_z0(cfm, z0, y, n_steps=n_steps, cfg_scale=cfg_scale, device=device)
        pred = decode_from_z(goal2, z, temperature=0.0)
        out.append(pred)
    return out


def _select_recipe(
    preds: list[dict],
    *,
    train_recipes: set,
    known: dict,
    canon_train: set,
    y_star: float,
) -> tuple[dict, dict]:
    cands, info = _rank_candidates(
        preds,
        train_recipes,
        known,
        prefer_novel=True,
        canon_train=canon_train,
        scorer=None,
        y_star=y_star,
        max_novel=0,
        max_other=0,
    )
    sel = cands[0] if cands else (preds[0] if preds else {})
    return sel, info


def _summarize_draws(
    preds: list[dict],
    *,
    train_recipes: set,
    train_canon: set[tuple[str, str, str]],
    full_arc: set[tuple[str, str, str]],
) -> dict[str, Any]:
    labeled = [label_recipe(p, train_canon, full_arc) for p in preds]
    n = max(len(labeled), 1)
    uniq_keys = set()
    uniq_non_train = set()
    for p in labeled:
        rk = _recipe_key(p)
        if not _syntactic_ok(p, None):
            continue
        uniq_keys.add(rk)
        if rk not in train_recipes:
            uniq_non_train.add(rk)
    return {
        "draw_valid_pct": 100.0 * sum(1 for p in labeled if p.get("valid")) / n,
        "mean_unique_valid_per_query": float(len(uniq_keys)),
        "mean_unique_non_train_per_query": float(len(uniq_non_train)),
    }


def _framework_row(cif_path: str | None) -> dict[str, float]:
    if not cif_path or not Path(cif_path).is_file():
        return {"density_g_cm3": float("nan"), "void_frac_he": float("nan")}
    from ase.io import read

    try:
        atoms = read(cif_path)
        dens = _density_g_cm3(atoms)
        phi_he, _, _ = _probe_void_metrics(atoms, n_samples=800)
        return {"density_g_cm3": float(dens), "void_frac_he": float(phi_he)}
    except Exception:
        return {"density_g_cm3": float("nan"), "void_frac_he": float("nan")}


def run_cfg_arm(
    cfg: float,
    *,
    cfm,
    goal2,
    queries: pd.DataFrame,
    train_recipes: set,
    known: dict,
    canon_train: set,
    train_canon: set[tuple[str, str, str]],
    full_arc: set[tuple[str, str, str]],
    cache: RecipeCache,
    seed: int,
    device: str,
    n_draws: int,
    n_steps: int,
) -> dict[str, Any]:
    selected: list[dict] = []
    ys: list[float] = []
    draw_stats: list[dict] = []
    t0 = time.time()
    for qi, (_, row) in enumerate(queries.iterrows()):
        y = float(row["y"])
        preds = _draw_candidates(
            cfm, goal2, y=y, query_index=qi, seed=seed, cfg_scale=cfg, n_draws=n_draws, n_steps=n_steps, device=device,
        )
        labeled = [label_recipe(p, train_canon, full_arc) for p in preds]
        draw_stats.append(_summarize_draws(labeled, train_recipes=train_recipes, train_canon=train_canon, full_arc=full_arc))
        sel, _ = _select_recipe(
            labeled, train_recipes=train_recipes, known=known, canon_train=canon_train, y_star=y,
        )
        selected.append(label_recipe(sel, train_canon, full_arc))
        ys.append(y)
        if (qi + 1) % 100 == 0:
            print(f"  cfg={cfg} [{qi + 1}/{len(queries)}]", flush=True)

    n_q = max(len(selected), 1)
    n_valid_sel = sum(1 for p in selected if p.get("valid"))
    n_strict_sel = sum(1 for p in selected if p.get("strict_novel"))
    uniq_strict = {p["canonical"] for p in selected if p.get("strict_novel") and p.get("canonical")}
    uniq_non_train = {
        p["canonical"]
        for p in selected
        if p.get("valid") and p.get("canonical") and not p.get("train_mem")
    }

    cm = cache_metrics(selected, ys, cache)
    arm = {
        "cfg_scale": float(cfg),
        "n_queries": len(queries),
        "n_draws_per_query": n_draws,
        "n_euler_steps": n_steps,
        "wall_s": float(time.time() - t0),
        "ms_per_query": 1000.0 * (time.time() - t0) / n_q,
        "selected_valid_query_pct": 100.0 * n_valid_sel / n_q,
        "selected_strict_novel_query_pct": 100.0 * n_strict_sel / n_q,
        "selected_unique_strict_canonical": int(len(uniq_strict)),
        "selected_unique_non_train_canonical": int(len(uniq_non_train)),
        "draw_mean_valid_pct": float(np.mean([d["draw_valid_pct"] for d in draw_stats])),
        "draw_mean_unique_valid": float(np.mean([d["mean_unique_valid_per_query"] for d in draw_stats])),
        "draw_mean_unique_non_train": float(np.mean([d["mean_unique_non_train_per_query"] for d in draw_stats])),
        **cm,
        "per_query_selected": [
            {
                "query_id": str(queries.iloc[i]["material_id"]),
                "y": ys[i],
                "canonical": selected[i].get("canonical"),
                "valid": bool(selected[i].get("valid")),
                "strict_novel": bool(selected[i].get("strict_novel")),
                "train_mem": bool(selected[i].get("train_mem")),
            }
            for i in range(len(selected))
        ],
    }
    return arm


def framework_shift(
    arm_lo: dict,
    arm_hi: dict,
    cache: RecipeCache,
) -> dict[str, Any]:
    by_lo = {r["query_id"]: r for r in arm_lo["per_query_selected"]}
    by_hi = {r["query_id"]: r for r in arm_hi["per_query_selected"]}
    d_dens, d_void = [], []
    n_pairs = 0
    for qid, r0 in by_lo.items():
        r1 = by_hi.get(qid)
        if not r1:
            continue
        c0, c1 = r0.get("canonical"), r1.get("canonical")
        if not c0 or not c1:
            continue
        row0, row1 = cache.get(c0), cache.get(c1)
        if not row0 or not row1 or not row0.build_ok or not row1.build_ok:
            continue
        f0 = _framework_row(row0.cif_path)
        f1 = _framework_row(row1.cif_path)
        if not (math.isfinite(f0["density_g_cm3"]) and math.isfinite(f1["density_g_cm3"])):
            continue
        n_pairs += 1
        d_dens.append(f1["density_g_cm3"] - f0["density_g_cm3"])
        if math.isfinite(f0["void_frac_he"]) and math.isfinite(f1["void_frac_he"]):
            d_void.append(f1["void_frac_he"] - f0["void_frac_he"])
    return {
        "reference_cfg_low": REF_CFG_LO,
        "reference_cfg_high": REF_CFG_HI,
        "n_paired_built_queries": n_pairs,
        "median_delta_density_g_cm3": float(np.median(d_dens)) if d_dens else float("nan"),
        "median_delta_void_frac_he": float(np.median(d_void)) if d_void else float("nan"),
        "mean_delta_density_g_cm3": float(np.mean(d_dens)) if d_dens else float("nan"),
        "mean_delta_void_frac_he": float(np.mean(d_void)) if d_void else float("nan"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--n-draws", type=int, default=N_DRAWS)
    ap.add_argument("--n-steps", type=int, default=N_STEPS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lrf-ckpt", type=Path, default=None)
    ap.add_argument("--train-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_train.csv")
    ap.add_argument("--test-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_test.csv")
    ap.add_argument("--labels-dir", type=Path, default=A29_LABELS)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--cache-dir", type=Path, default=HERE / "icml_baselines" / "shared_cache")
    ap.add_argument("--surrogate", type=Path, default=None)
    ap.add_argument("--pormake-python", default=os.environ.get("ABL30_PORMAKE_PY", sys.executable))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--materialize-missing", action="store_true", help="PORMake-build recipes absent from cache")
    ap.add_argument("--out-json", type=Path, default=HERE / "sprint3a_cfg_sweep.json")
    ap.add_argument(
        "--cfg-scales",
        type=float,
        nargs="+",
        default=list(CFG_SCALES),
    )
    args = ap.parse_args(argv)

    n_draws = int(args.n_draws)
    n_steps = int(args.n_steps)

    set_seeds(args.seed)
    device = resolve_device(args.device)

    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    a30_ckpt = Path(os.environ.get("ABL30_CKPT_DIR", hydra / "singlerun" / "ablation_30_co2_wc_staged"))
    lrf = args.lrf_ckpt or Path(os.environ.get("HIFLOW_LRF", os.environ.get("ABL30_GOAL1_CFM", a30_ckpt / "lrf.pt")))
    for cand in (lrf, a30_ckpt / "lrf.pt", a30_ckpt / "goal1_cfm_noise.pt", ROOT / "release_repo" / "hiflow-mof" / "checkpoints" / "lrf.pt"):
        if cand.is_file():
            lrf = cand
            break
    if not lrf.is_file():
        raise SystemExit(f"FATAL: missing frozen LRF ckpt (tried lrf.pt / goal1_cfm_noise.pt): {lrf}")

    arc_zip = args.arc_zip or (Path(os.environ["ABL30_ARC_ZIP"]) if os.environ.get("ABL30_ARC_ZIP") else None)
    bridge = args.bridge_dir
    if bridge is None:
        cand = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
        if cand.is_dir():
            bridge = cand

    sur_path = args.surrogate or Path(os.environ.get("PAPER_EVAL_PROP", os.environ.get("ABL30_SURROGATE", a30_ckpt / "arc_co2_wc_surrogate.joblib")))
    sur = _load_sur(sur_path) if sur_path.is_file() and joblib else None

    train, test = load_labels(args.train_csv, args.test_csv)
    queries = select_queries(test, max_queries=args.max_queries, seed=args.seed, bridge_dir=bridge)
    train_canon, full_arc = build_arc_sets(args.labels_dir, arc_zip)
    train_recipes, known, canon_train_set = _train_recipe_sets(args.train_csv)

    cache_path = args.cache_dir / "recipe_cache.jsonl"
    cache = RecipeCache(cache_path)
    print(f"[data] queries={len(queries)} train={len(train)} cache_rows={len(cache.rows)}", flush=True)

    cfm = load_flagship_cfm(lrf, device)
    goal2 = cfm.goal2
    goal2.eval()

    arms: list[dict] = []
    arms_by_cfg: dict[float, dict] = {}
    for cfg in args.cfg_scales:
        print(f"[cfg] s={cfg}", flush=True)
        arm = run_cfg_arm(
            float(cfg),
            cfm=cfm,
            goal2=goal2,
            queries=queries.reset_index(drop=True),
            train_recipes=train_recipes,
            known=known,
            canon_train=canon_train_set,
            train_canon=train_canon,
            full_arc=full_arc,
            cache=cache,
            seed=args.seed,
            device=device,
            n_draws=n_draws,
            n_steps=n_steps,
        )
        arms.append(arm)
        arms_by_cfg[float(cfg)] = arm

    all_canon = set()
    for arm in arms:
        for r in arm["per_query_selected"]:
            if r.get("canonical"):
                all_canon.add(r["canonical"])

    if args.materialize_missing and sur is not None and arc_zip and arc_zip.is_file():
        recipes = []
        for c in sorted(all_canon):
            row = cache.get(c)
            if row and row.build_ok:
                continue
            parts = c.split(";;")
            if len(parts) == 3:
                recipes.append(f"{parts[0]};;{parts[1]};;{parts[2]}")
        print(f"[materialize] up to {len(recipes)} missing canonical recipes", flush=True)
        materialize_builds(
            recipes,
            cache=cache,
            out_dir=args.cache_dir / "_sprint3a_builds",
            pool_mofid=args.train_csv,
            arc_zip=arc_zip,
            pormake_py=args.pormake_python,
            workers=args.workers,
            sur=sur,
            train_canon=train_canon,
            full_arc=full_arc,
        )
        # refresh cache metrics after builds
        for arm in arms:
            sel, ys = [], []
            for r in arm["per_query_selected"]:
                ys.append(float(r["y"]))
                sel.append(
                    {
                        "canonical": r.get("canonical"),
                        "valid": r.get("valid"),
                        "strict_novel": r.get("strict_novel"),
                    }
                )
            arm.update({k: v for k, v in cache_metrics(sel, ys, cache).items() if k not in arm})

    payload = {
        "lrf_ckpt": str(lrf),
        "seed": args.seed,
        "n_queries": len(queries),
        "n_draws_per_query": n_draws,
        "n_euler_steps": n_steps,
        "cfg_scales": list(args.cfg_scales),
        "cache": str(cache_path),
        "surrogate": str(sur_path) if sur_path.is_file() else None,
        "bridge": str(bridge) if bridge else None,
        "arms": arms,
        "framework_shift_s0_vs_s2p5": framework_shift(
            arms_by_cfg.get(REF_CFG_LO, arms[0]),
            arms_by_cfg.get(REF_CFG_HI, arms[-1]),
            cache,
        ),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"[done] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())