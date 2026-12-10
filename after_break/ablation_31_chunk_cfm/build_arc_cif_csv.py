#!/usr/bin/env python3
"""Build ODAC-style CSV (material_id, cif, y) from ARC labels + ARCMOF zip.

Needed so Ab31 chunk CFM can train with ``y_mean/y_std`` matched to ARC ``co2_wc``
(the property on Ab30 ``ab31_queries.csv``), not ODAC ``co2_up_mean``.

  python build_arc_cif_csv.py \\
    --labels ../ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_train.csv \\
    --arc-zip /path/to/ARCMOF_20230516.zip \\
    --out data/arc_co2_wc/train.csv --limit 0
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import pandas as pd
from tqdm import tqdm


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True, help="mofid_arc_* CSV with y")
    ap.add_argument("--arc-zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--y-col", type=str, default="y")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--require-in-zip", action="store_true", default=True)
    args = ap.parse_args()

    lab = pd.read_csv(args.labels)
    if "ok" in lab.columns:
        lab = lab[lab["ok"] == 1]
    if args.y_col not in lab.columns:
        raise SystemExit(f"missing {args.y_col} in {args.labels}")
    lab = lab.dropna(subset=[args.y_col, "material_id"]).drop_duplicates("material_id")
    if args.limit and args.limit > 0:
        lab = lab.head(args.limit)

    print(f"indexing zip {args.arc_zip} ...", flush=True)
    with zipfile.ZipFile(args.arc_zip) as zf:
        by_stem = {Path(n).stem: n for n in zf.namelist() if n.endswith(".cif")}
        rows = []
        n_miss = 0
        for _, r in tqdm(lab.iterrows(), total=len(lab), desc="cif"):
            mid = str(r["material_id"])
            name = by_stem.get(mid)
            if name is None and mid.endswith("_repeat"):
                name = by_stem.get(mid[: -len("_repeat")])
            if name is None:
                n_miss += 1
                continue
            cif = zf.read(name).decode("utf-8", errors="replace")
            if "data_" not in cif[:2000]:
                n_miss += 1
                continue
            y = float(r[args.y_col])
            rows.append(
                {
                    "material_id": mid,
                    "mof_name": str(r.get("mof_name", mid)),
                    "parent": str(r.get("parent", mid)),
                    "y": y,
                    "prop_y": y,
                    "cif": cif,
                    "natoms": 0,
                    "has_label": 1,
                }
            )
    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        f"wrote {args.out} n={len(out)} miss={n_miss} "
        f"y_mean={out.y.mean():.4f} y_std={out.y.std():.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
