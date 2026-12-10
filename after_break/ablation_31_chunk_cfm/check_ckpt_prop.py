#!/usr/bin/env python3
"""Validate an Ab31 chunk CFM ckpt is the ARC co2_wc model (never the ODAC co2_up one).

  python check_ckpt_prop.py --ckpt .../ablation_31_co2_wc_mean_fd/chunk_cfm.pt \
      --cache-json .../clouds/chunks_train_co2_wc_mean_fd.json --want-prop co2_wc_mean

Exit codes:
  0  OK
  3  ckpt missing / empty / unreadable
  4  forbidden path (contains co2_up / odac)
  5  stored prop tag != want-prop
  6  y_mean/y_std do not match the ARC co2_wc cache metadata
  7  cache json missing (cannot verify y-scale)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--cache-json", type=Path, required=True)
    ap.add_argument("--want-prop", type=str, default="co2_wc_mean")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()

    s = str(args.ckpt).lower()
    if "co2_up" in s or "odac" in s:
        print(f"FORBIDDEN ckpt path (ODAC/co2_up model): {args.ckpt}")
        return 4
    if not args.ckpt.is_file() or args.ckpt.stat().st_size == 0:
        print(f"MISSING ckpt: {args.ckpt}")
        return 3

    import torch  # noqa: WPS433 (runs under JOINT_PYTHON)

    try:
        blob = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    except Exception as e:  # pragma: no cover
        print(f"UNREADABLE ckpt: {e}")
        return 3

    prop = blob.get("prop")
    if prop is not None and str(prop) != args.want_prop:
        print(f"PROP MISMATCH: ckpt prop={prop!r} want={args.want_prop!r}")
        return 5

    if not args.cache_json.is_file():
        print(f"CACHE JSON MISSING (cannot verify y-scale): {args.cache_json}")
        return 7
    meta = json.loads(args.cache_json.read_text())
    y_mean_ref = float(meta["y_mean"])
    y_std_ref = float(meta["y_std"])
    y_mean = float(blob.get("y_mean", float("nan")))
    y_std = float(blob.get("y_std", float("nan")))
    if not (abs(y_mean - y_mean_ref) <= args.tol and abs(y_std - y_std_ref) <= args.tol * 100):
        print(
            f"Y-SCALE MISMATCH: ckpt y_mean={y_mean:.4f} y_std={y_std:.4f} "
            f"vs ARC cache y_mean={y_mean_ref:.4f} y_std={y_std_ref:.4f}"
        )
        return 6

    print(
        f"OK ckpt={args.ckpt} prop={prop!r} y_mean={y_mean:.4f} y_std={y_std:.4f} "
        f"(matches ARC cache)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
