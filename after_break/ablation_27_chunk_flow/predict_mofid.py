#!/usr/bin/env python3
"""Predict MOFid (recipe) from CO2 uptake for query rows.

    python predict_mofid.py \\
      --ckpt checkpoints/mofid_inv_co2.pt \\
      --queries data/.../queries_test.csv \\
      --labels after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \\
      --prop co2_up_mean \\
      --out labels/queries_pred_mofid_co2.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mofid_model import MofidBundle  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--prop", default="co2_up_mean")
    ap.add_argument("--prop-col", default="prop_y", help="column on queries if present")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    q = pd.read_csv(args.queries, dtype={"material_id": str})
    if args.prop_col in q.columns:
        y = q[args.prop_col].astype(float)
    elif "energy_total" in q.columns and args.prop in ("co2_up_mean", "h2o_up_mean", "prop_y"):
        # Ab20 queries often stash the target property in energy_total
        y = q["energy_total"].astype(float)
    else:
        y = pd.Series(np.nan, index=q.index)
    if args.labels and Path(args.labels).is_file():
        lab = pd.read_csv(args.labels)
        key = "mof_name" if "mof_name" in lab.columns else "material_id"
        amap = {
            str(r[key]): float(r[args.prop])
            for _, r in lab.iterrows()
            if args.prop in lab.columns and pd.notna(r[args.prop])
        }
        fill = []
        for i, r in q.iterrows():
            if np.isfinite(y.loc[i]):
                fill.append(float(y.loc[i]))
            else:
                fill.append(
                    amap.get(
                        str(r.get("mof_name", "")),
                        amap.get(str(r.get("material_id", "")), float("nan")),
                    )
                )
        y = pd.Series(fill, index=q.index)

    model = MofidBundle.load_bundle(args.ckpt, map_location=args.device).to(args.device)
    model.eval()
    preds = []
    for i, r in q.iterrows():
        yi = float(y.loc[i])
        row = {
            "material_id": str(r.get("material_id", "")),
            "mof_name": str(r.get("mof_name", "")),
            "natoms": int(r.get("natoms", 0) or 0),
            "y": yi,
        }
        if not np.isfinite(yi):
            row.update(
                {
                    "metal_key": "",
                    "linker_set": "",
                    "topology": "",
                    "mofid": "",
                    "ok": 0,
                }
            )
            preds.append(row)
            continue
        p = model.predict_mofid(torch.tensor([yi], device=args.device))[0]
        row.update(p)
        row["ok"] = 1
        preds.append(row)

    out = pd.DataFrame(preds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}  n={len(out)} ok={int(out['ok'].sum())}")


if __name__ == "__main__":
    main()
