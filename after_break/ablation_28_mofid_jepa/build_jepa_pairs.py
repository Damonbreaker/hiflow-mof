#!/usr/bin/env python3
"""Build JEPA training pairs: true MOF + k property neighbours (MOFid rows).

    python build_jepa_pairs.py \\
      --mofid-csv ../ablation_27_chunk_flow/labels/mofid_train_co2_up_mean_fd.csv \\
      --out labels/jepa_pairs_train_co2.csv --k 5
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
    ap.add_argument("--n-tol", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.mofid_csv)
    df = df[df["ok"] == 1].dropna(subset=["y", "metal_key", "linker_set", "topology"]).copy()
    df["mof_name"] = df.get("mof_name", df["material_id"]).astype(str)
    if "parent" not in df.columns:
        df["parent"] = df["mof_name"].astype(str)
    if "natoms" not in df.columns:
        df["natoms"] = 0

    # one row per material_id (keep first)
    df = df.drop_duplicates("material_id").reset_index(drop=True)
    ys = df["y"].to_numpy(dtype=np.float64)
    ns = df["natoms"].to_numpy(dtype=np.int64)
    parents = df["parent"].astype(str).to_list()
    mids = df["material_id"].astype(str).to_list()

    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(len(df)):
        yi, ni, pi = ys[i], int(ns[i]), parents[i]
        d = np.abs(ys - yi)
        d[i] = np.inf
        for j in range(len(df)):
            if parents[j] == pi:
                d[j] = np.inf
            if ni > 0 and abs(int(ns[j]) - ni) > args.n_tol:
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
                    "true_mof": true["mof_name"],
                    "true_parent": true["parent"],
                    "y": float(true["y"]),
                    "true_metal": true["metal_key"],
                    "true_linker": true["linker_set"],
                    "true_topo": true["topology"],
                    "true_mofid": true.get("mofid", ""),
                    "neigh_id": neigh["material_id"],
                    "neigh_mof": neigh["mof_name"],
                    "neigh_y": float(neigh["y"]),
                    "neigh_metal": neigh["metal_key"],
                    "neigh_linker": neigh["linker_set"],
                    "neigh_topo": neigh["topology"],
                    "neigh_mofid": neigh.get("mofid", ""),
                    "rank": rank,
                    "dy": float(abs(neigh["y"] - true["y"])),
                }
            )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        f"wrote {args.out}  pairs={len(out)}  unique_true={out.true_id.nunique()}  "
        f"k={args.k}  mean_dy={out.dy.mean():.4f}"
    )


if __name__ == "__main__":
    main()
