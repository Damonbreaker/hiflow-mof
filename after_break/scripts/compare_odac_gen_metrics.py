"""Print a side-by-side table of ODAC gen metrics JSON files.

    python after_break/scripts/compare_odac_gen_metrics.py \\
      --seq /path/to/generated_aggregate/eval_metrics.json \\
      --cf  /path/to/DNG-odac_nle150/eval_metrics_cmp1000.json \\
      --cdvae /path/to/odac_nle150_max150/eval_metrics_cmp1000.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KEYS = [
    "n_generated",
    "n_valid",
    "valid",
    "comp_valid",
    "struct_valid",
    "wdist_density",
    "wdist_num_elems",
    "cov_recall",
    "cov_precision",
    "wdist_n_samples",
    "ignore_smact",
]


def load(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        print(f"missing: {p}")
        return None
    with open(p) as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seq", default="", help="Part B eval_metrics.json")
    parser.add_argument("--cf", default="", help="CrystalFlow DNG metrics JSON")
    parser.add_argument("--cdvae", default="", help="CDVAE metrics JSON")
    args = parser.parse_args()

    cols = [
        ("seq Part B", load(args.seq) if args.seq else None),
        ("CrystalFlow DNG", load(args.cf) if args.cf else None),
        ("CDVAE", load(args.cdvae) if args.cdvae else None),
    ]
    cols = [(n, d) for n, d in cols if d is not None]
    if not cols:
        raise SystemExit("pass at least one of --seq / --cf / --cdvae")

    width = 16
    header = f"{'metric':22}" + "".join(f"{n:>{width}}" for n, _ in cols)
    print(header)
    print("-" * len(header))
    for key in KEYS:
        row = f"{key:22}"
        for _, data in cols:
            val = data.get(key, "")
            if isinstance(val, float):
                cell = f"{val:.4g}"
            else:
                cell = str(val)
            row += f"{cell:>{width}}"
        print(row)


if __name__ == "__main__":
    main()
