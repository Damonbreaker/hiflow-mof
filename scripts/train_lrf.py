#!/usr/bin/env python3
"""Train Latent Recipe Flow (LRF) and/or Autoregressive Recipe Decoder (ARD)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/stage1_lrf.yaml")
    ap.add_argument("--stage", choices=["ard", "lrf", "both"], default="both")
    ap.add_argument("--pairs", type=Path, default=None, help="recipe pair CSV")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    paths = cfg.get("paths", {})
    pairs = args.pairs or Path(paths.get("train_pairs", "data/recipe_pairs_train.csv"))
    out = args.out_dir or Path(paths.get("out_dir", "results/lrf"))
    out.mkdir(parents=True, exist_ok=True)

    py = sys.executable
    rc = 0
    if args.stage in ("ard", "both"):
        rc = _run([
            py, "-m", "hiflow_mof.stage1_lrf.train_goal2_mof",
            "--pairs", str(pairs),
            "--out", str(out / "ard.pt"),
            "--device", args.device,
        ]) or rc
    if args.stage in ("lrf", "both"):
        goal2 = paths.get("goal2_ckpt", str(out / "ard.pt"))
        rc = _run([
            py, "-m", "hiflow_mof.stage1_lrf.train_goal1_recipe",
            "--mode", "cfm",
            "--pairs", str(pairs),
            "--goal2-ckpt", str(goal2),
            "--out", str(out / "lrf.pt"),
            "--device", args.device,
        ]) or rc
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
