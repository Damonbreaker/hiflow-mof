#!/usr/bin/env python3
"""End-to-end Flagship sampling: LRF+ARD → buildability/PORMake → SHCF."""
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
    ap.add_argument("--lrf-ckpt", type=Path, default=Path("checkpoints/lrf.pt"))
    ap.add_argument("--ard-ckpt", type=Path, default=Path("checkpoints/ard.pt"))
    ap.add_argument("--shcf-ckpt", type=Path, default=Path("checkpoints/shcf.pt"))
    ap.add_argument("--n-draws", type=int, default=None, help="override Flagship N (default 64)")
    ap.add_argument("--cfg", type=float, default=None)
    ap.add_argument("--ode-steps", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("results/sample"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)

    lrf_cfg = yaml.safe_load(args.config_lrf.read_text())
    shcf_cfg = yaml.safe_load(args.config_shcf.read_text())
    lrf = lrf_cfg.get("lrf", {})
    n_draws = args.n_draws if args.n_draws is not None else int(lrf.get("n_draws", 64))
    cfg = args.cfg if args.cfg is not None else float(lrf.get("cfg_scale", 2.5))
    ode = args.ode_steps if args.ode_steps is not None else int(lrf.get("ode_steps", 25))
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    recipes = out / "recipes.jsonl"
    _run([
        sys.executable, "-m", "hiflow_mof.stage1_lrf.generate_combined_ar",
        "--y-star", str(args.y_star),
        "--n-draws", str(n_draws),
        "--cfg", str(cfg),
        "--ode-steps", str(ode),
        "--ckpt", str(args.lrf_ckpt),
        "--goal2-ckpt", str(args.ard_ckpt),
        "--out", str(recipes),
        "--device", args.device,
    ])

    assembled = out / "assembled"
    _run([
        sys.executable, "-m", "hiflow_mof.stage2_assembly.assemble_and_refine",
        "--recipes", str(recipes),
        "--out", str(assembled),
    ])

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
        print(f"[warn] skip SHCF (missing {selected} or {args.shcf_ckpt})", flush=True)
    print(f"done → {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
