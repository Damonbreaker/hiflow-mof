#!/usr/bin/env python3
"""Build JEPA pairs: true ARC MOF + k=5 property neighbours.

    python build_jepa_pairs.py \\
      --mofid-csv labels/mofid_arc_co2_wc_train.csv \\
      --out labels/jepa_pairs_train_co2_wc.csv --k 5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mofid-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--max-true",
        type=int,
        default=0,
        help="limit number of true anchors (0=all); useful for smoke/laptop",
    )
    args = ap.parse_args()

    df = pd.read_csv(args.mofid_csv)
    df = df[df.get("ok", 1) == 1].dropna(subset=["y", "metal_key", "linker_set", "topology"])
    df = df.drop_duplicates("material_id").reset_index(drop=True)
    if "parent" not in df.columns:
        df["parent"] = df["material_id"].astype(str)
    if "mofid" not in df.columns:
        df["mofid"] = ""
    if "moformer_mofid" not in df.columns:
        df["moformer_mofid"] = ""

    ys = df["y"].to_numpy(dtype=np.float64)
    parents = df["parent"].astype(str).to_list()
    n = len(df)
    idx_all = np.arange(n)
    if args.max_true and args.max_true < n:
        rng = np.random.default_rng(args.seed)
        anchors = rng.choice(idx_all, size=args.max_true, replace=False)
    else:
        anchors = idx_all

    rows = []
    for i in anchors:
        yi, pi = ys[i], parents[i]
        d = np.abs(ys - yi)
        d[i] = np.inf
        for j in range(n):
            if parents[j] == pi:
                d[j] = np.inf
        order = np.argsort(d)
        picked = [int(j) for j in order[: args.k] if np.isfinite(d[j])]
        if not picked:
            continue
        true = df.iloc[i]
        for rank, j in enumerate(picked):
            neigh = df.iloc[j]
            rows.append(
                {
                    "true_id": true["material_id"],
                    "true_mof": true.get("mof_name", true["material_id"]),
                    "true_parent": true["parent"],
                    "y": float(true["y"]),
                    "true_metal": true["metal_key"],
                    "true_linker": true["linker_set"],
                    "true_topo": true["topology"],
                    "true_mofid": true["mofid"],
                    "true_moformer_mofid": true["moformer_mofid"],
                    "neigh_id": neigh["material_id"],
                    "neigh_mof": neigh.get("mof_name", neigh["material_id"]),
                    "neigh_y": float(neigh["y"]),
                    "neigh_metal": neigh["metal_key"],
                    "neigh_linker": neigh["linker_set"],
                    "neigh_topo": neigh["topology"],
                    "neigh_mofid": neigh["mofid"],
                    "neigh_moformer_mofid": neigh["moformer_mofid"],
                    "rank": rank,
                    "dy": float(abs(neigh["y"] - true["y"])),
                }
            )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        f"wrote {args.out} pairs={len(out)} unique_true={out.true_id.nunique()} "
        f"k={args.k} mean_dy={out.dy.mean():.4f}"
    )


if __name__ == "__main__":
    main()
