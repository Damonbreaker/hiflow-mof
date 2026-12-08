#!/usr/bin/env python3
"""End-to-end Flagship-style sampling: LRF+ARD → buildability/PORMake → SHCF.

Creates a one-row query CSV from ``--y-star`` and calls the Stage-1 generator
with Flagship defaults (N draws, CFG, ODE steps), then assembly + optional SHCF.

Minimal collaborator usage (after ``bash scripts/download_checkpoints.sh``)::

    python scripts/sample.py --y-star 2.8
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd)
    if rc:
        raise SystemExit(rc)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--y-star", type=float, required=True, help="target CO2-WC (mmol/g)")
    ap.add_argument("--config-lrf", type=Path, default=ROOT / "configs/stage1_lrf.yaml")
    ap.add_argument("--config-shcf", type=Path, default=ROOT / "configs/stage3_shcf.yaml")
    ap.add_argument("--lrf-ckpt", type=Path, default=ROOT / "checkpoints/lrf.pt")
    ap.add_argument("--ard-ckpt", type=Path, default=ROOT / "checkpoints/ard.pt",
                    help="unused when LRF ckpt embeds Goal2; kept for API compatibility")
    ap.add_argument("--shcf-ckpt", type=Path, default=ROOT / "checkpoints/shcf.pt")
    ap.add_argument("--recipe-vocab", type=Path, default=ROOT / "checkpoints/recipe_vocab.json")
    ap.add_argument(
        "--surrogate",
        type=Path,
        default=ROOT / "checkpoints/arc_co2_wc_surrogate.joblib",
        help="fold-disjoint OOF surrogate for assembly ranking when present",
    )
    ap.add_argument("--pool-mofid", type=Path, default=ROOT / "data/mofid_arc_co2_wc_train.csv",
                    help="train recipe pool (novelty + known building-block filter)")
    ap.add_argument("--n-draws", type=int, default=None, help="override Flagship N (default 64)")
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--ode-steps", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results/sample")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prefer-novel", action="store_true", default=True)
    ap.add_argument("--allow-seen", action="store_true", help="do not prefer novel recipes")
    args = ap.parse_args(argv)

    if not args.lrf_ckpt.is_file():
        raise SystemExit(
            f"missing {args.lrf_ckpt}; run: bash scripts/download_checkpoints.sh"
        )
    if not args.pool_mofid.is_file():
        raise SystemExit(
            f"missing {args.pool_mofid}; place ARC train labels under data/ "
            "(see data/README.md)"
        )

    lrf_cfg = yaml.safe_load(args.config_lrf.read_text())
    shcf_cfg = yaml.safe_load(args.config_shcf.read_text())
    lrf = lrf_cfg.get("lrf", {})
    n_draws = args.n_draws if args.n_draws is not None else int(lrf.get("n_draws", 64))
    cfg = args.cfg if args.cfg is not None else float(lrf.get("cfg_scale", 2.5))
    ode = args.ode_steps if args.ode_steps is not None else int(lrf.get("ode_steps", 25))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    queries = out / "queries.csv"
    queries.write_text(
        "query_id,y_star,co2_wc,y\n"
        f"sample_0,{args.y_star},{args.y_star},{args.y_star}\n",
        encoding="utf-8",
    )

    pred_csv = out / "pred.csv"
    cand_csv = out / "pred_candidates.csv"
    cmd = [
        sys.executable, "-m", "hiflow_mof.stage1_lrf.generate_combined_ar",
        "--ckpt", str(args.lrf_ckpt),
        "--queries", str(queries),
        "--pool-mofid", str(args.pool_mofid),
        "--out", str(pred_csv),
        "--candidates-out", str(cand_csv),
        "--n-samples", str(n_draws),
        "--cfg-scale", str(cfg),
        "--n-steps", str(ode),
        "--start-mode", "noise",
        "--device", args.device,
        "--seed", "0",
    ]
    if args.prefer_novel and not args.allow_seen:
        cmd.append("--prefer-novel")
    head = ROOT / "checkpoints" / "recipe_prop_head.pt"
    if head.is_file():
        cmd += ["--recipe-prop-head", str(head)]
    _run(cmd)

    assembled = out / "assembled"
    recipes = cand_csv if cand_csv.is_file() else pred_csv
    assemble_cmd = [
        sys.executable, "-m", "hiflow_mof.stage2_assembly.assemble_and_refine",
        "--pred-csv", str(recipes),
        "--out-dir", str(assembled),
        "--pool-mofid", str(args.pool_mofid),
    ]
    if args.surrogate.is_file():
        assemble_cmd += [
            "--rerank-surrogate", str(args.surrogate),
            "--rerank-models", "0,1,2",
        ]
    _run(assemble_cmd)

    selected = assembled / "selected.cif"
    relaxed = out / "relaxed.cif"
    if selected.is_file() and args.shcf_ckpt.is_file():
        _run([
            sys.executable, "-m", "hiflow_mof.stage3_shcf.refine_sequential",
            "--cif", str(selected),
            "--ckpt", str(args.shcf_ckpt),
            "--out", str(relaxed),
            "--r-halo", str(float(shcf_cfg.get("halo", {}).get("r_halo", 3.5))),
            "--device", args.device,
        ])
    else:
        print(
            f"[warn] skip SHCF (missing {selected} or {args.shcf_ckpt}). "
            "Ensure checkpoints/shcf.pt is present (bash scripts/download_checkpoints.sh).",
            flush=True,
        )
    print(f"done → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
