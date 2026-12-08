#!/usr/bin/env python3
"""Property-control / novelty / UMA evaluation entrypoints."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str]) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--task",
        choices=["novelty", "controls", "strict-novel", "uma"],
        required=True,
    )
    ap.add_argument("--bridge", type=Path, required=True, help="assembly bridge directory")
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/eval"))
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    py = sys.executable

    if args.task == "novelty":
        return _run([
            py, "-m", "hiflow_mof.stage2_assembly.check_full_arc_novelty",
            "--bridge", str(args.bridge),
            *(["--arc-zip", str(args.arc_zip)] if args.arc_zip else []),
            "--out", str(args.out / "novelty.json"),
        ])
    if args.task == "controls":
        return _run([
            py, "-m", "hiflow_mof.stage2_assembly.recipe_stage_control",
            "--bridge", str(args.bridge),
            "--out", str(args.out / "recipe_stage_control.json"),
        ])
    if args.task == "strict-novel":
        return _run([
            py, "-m", "hiflow_mof.stage2_assembly.eval_strict_novel_subset",
            "--bridge", str(args.bridge),
            "--out", str(args.out / "strict_novel_control.json"),
        ])
    if args.task == "uma":
        return _run([
            py, "-m", "hiflow_mof.stage3_shcf.uma_compare_stages",
            "--bridge", str(args.bridge),
            "--out", str(args.out / "uma_compare.json"),
        ])
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
