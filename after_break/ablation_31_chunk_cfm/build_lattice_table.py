#!/usr/bin/env python3
"""Build cell-level lattice pairs for CellLatticeHead.

For each material with property y, use a property-neighbour's lattice as input
and the material's own lattice as target (teaches Δ-lattice / absolute map).

  python build_lattice_table.py \\
    --csv data/.../train.csv --labels ... --prop co2_up_mean \\
    --out labels/lattice_pairs_train.pt --k 1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
A27 = HERE.parent / "ablation_27_chunk_flow"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A27))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "after_break" / "ablation_21_cg_gnn"))

from chunks import cell_from_cif  # noqa: E402
from lattice_head import cell_to_params  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--prop", default="co2_up_mean")
    ap.add_argument("--k", type=int, default=1, help="property neighbours as lattice sources")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--n-tol", type=int, default=30)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.limit:
        df = df.head(args.limit)

    # property
    if args.prop in df.columns:
        df["_y"] = df[args.prop].astype(float)
    elif "prop_y" in df.columns:
        df["_y"] = df["prop_y"].astype(float)
    elif args.labels and Path(args.labels).is_file():
        lab = pd.read_csv(args.labels)
        key = "mof_name" if "mof_name" in lab.columns else "material_id"
        amap = {
            str(r[key]): float(r[args.prop])
            for _, r in lab.iterrows()
            if args.prop in lab.columns and pd.notna(r[args.prop])
        }
        df["_y"] = [
            amap.get(str(r.get("mof_name", "")), amap.get(str(r.get("material_id", "")), np.nan))
            for _, r in df.iterrows()
        ]
    else:
        raise SystemExit("need prop column or --labels")

    df = df[np.isfinite(df["_y"])].reset_index(drop=True)
    if "natoms" not in df.columns:
        df["natoms"] = 0
    if "parent" not in df.columns:
        df["parent"] = df.get("mof_name", df["material_id"]).astype(str)

    # parse lattices
    params = []
    ok_idx = []
    for i, r in tqdm(df.iterrows(), total=len(df), desc="lattice"):
        try:
            _Z, _f, cell = cell_from_cif(str(r["cif"]))
            L, A = cell_to_params(cell)
            params.append(np.concatenate([L, A]))
            ok_idx.append(i)
        except Exception:
            continue
    df = df.loc[ok_idx].reset_index(drop=True)
    P = np.asarray(params, dtype=np.float64)
    ys = df["_y"].to_numpy(dtype=np.float64)
    ns = df["natoms"].to_numpy(dtype=np.int64)
    parents = df["parent"].astype(str).tolist()

    rows_y, rows_n, rows_t = [], [], []
    for i in tqdm(range(len(df)), desc="pairs"):
        d = np.abs(ys - ys[i])
        d[i] = np.inf
        for j in range(len(df)):
            if parents[j] == parents[i]:
                d[j] = np.inf
            if ns[i] > 0 and abs(int(ns[j]) - int(ns[i])) > args.n_tol:
                d[j] = np.inf
        order = np.argsort(d)[: args.k]
        for j in order:
            if not np.isfinite(d[j]):
                continue
            rows_y.append(ys[i])
            rows_n.append(P[j])  # neighbour lattice as start
            rows_t.append(P[i])  # target = self

    blob = {
        "y": np.asarray(rows_y, dtype=np.float32),
        "neigh_params": np.asarray(rows_n, dtype=np.float32),
        "target_params": np.asarray(rows_t, dtype=np.float32),
        "prop": args.prop,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, args.out)
    print(f"wrote {args.out} pairs={len(rows_y)} y_mean={blob['y'].mean():.4f}")


if __name__ == "__main__":
    main()
