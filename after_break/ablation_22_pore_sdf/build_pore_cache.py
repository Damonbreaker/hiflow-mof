#!/usr/bin/env python3
"""SDF pore descriptors for every crystal of a split CSV.

    python after_break/ablation_22_pore_sdf/build_pore_cache.py \
        --csv $ODAC_DATA_ROOT/train.csv --out $ABL22_CACHE/pore_train.pt --workers 16 \
        --frames-per-mof 4

``--frames-per-mof N`` keeps N evenly spaced frames per MOF (0 = all). Pore geometry is
nearly identical across the frames of one MOF, so a few frames are enough for the
property probes and keep the energy-pool diagnostics well populated.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pore_sdf import FEATURES, pore_descriptors  # noqa: E402


def _work(item):
    mid, cif, spacing = item
    try:
        from ase.io import read

        a = read(io.StringIO(cif), format="cif")
        return mid, pore_descriptors(a.get_atomic_numbers(), a.get_scaled_positions(), a.cell.array, spacing)
    except Exception as exc:
        return mid, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--spacing", type=float, default=0.8)
    ap.add_argument("--frames-per-mof", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, usecols=["material_id", "mof_name", "cif", "energy_total", "pretty_formula", "natoms"])
    if args.frames_per_mof > 0:
        keep = []
        for _, g in df.groupby("mof_name", sort=False):
            pos = np.linspace(0, len(g) - 1, min(args.frames_per_mof, len(g))).round().astype(int)
            keep.append(g.iloc[np.unique(pos)])
        df = pd.concat(keep)
    t0 = time.time()
    items = [(str(m), c, args.spacing) for m, c in zip(df["material_id"], df["cif"])]
    with Pool(args.workers) as pool:
        out = pool.map(_work, items, chunksize=16)
    ok = {m: f for m, f in out if not isinstance(f, str)}
    bad = [(m, f) for m, f in out if isinstance(f, str)]
    df = df[df["material_id"].astype(str).isin(ok)].reset_index(drop=True)
    feat = np.stack([ok[str(m)] for m in df["material_id"]])
    print(f"{len(df)} ok, {len(bad)} failed, {time.time() - t0:.0f}s")
    for m, e in bad[:5]:
        print("failed", m, e)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "material_id": df["material_id"].astype(str).tolist(),
            "mof_name": df["mof_name"].astype(str).tolist(),
            "energy_total": df["energy_total"].astype(float).tolist(),
            "natoms": df["natoms"].astype(int).tolist(),
            "formula": df["pretty_formula"].astype(str).tolist(),
            "feat": torch.as_tensor(feat),
            "feature_names": FEATURES,
        },
        args.out,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
