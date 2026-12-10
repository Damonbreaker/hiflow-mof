#!/usr/bin/env python3
"""Coarse-grain every crystal of an ODAC split CSV and cache the super-node graphs.

    python after_break/ablation_21_cg_gnn/build_cg_cache.py \
        --csv $ODAC_DATA_ROOT/train.csv --out $ABL21_OUT/cg_train.pt --workers 8

The CSV needs ``material_id``, ``mof_name``, ``cif``, ``energy_total``. Output is one
``torch.save`` file with ``records`` (see ``sbu.decompose``) and aligned ``meta``.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from after_break.ablation_21_cg_gnn.sbu import decompose, summarize  # noqa: E402


def _work(item):
    mid, cif = item
    try:
        from ase.io import read

        a = read(io.StringIO(cif), format="cif")
        return mid, decompose(a.get_atomic_numbers(), a.get_scaled_positions(), a.cell.array)
    except Exception as exc:  # keep going, report at the end
        return mid, f"{type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, usecols=["material_id", "mof_name", "cif", "energy_total", "pretty_formula"])
    if args.max_rows:
        df = df.head(args.max_rows)
    t0 = time.time()
    items = list(zip(df["material_id"].astype(str), df["cif"]))
    with Pool(args.workers) as pool:
        out = pool.map(_work, items, chunksize=32)
    ok = {mid: rec for mid, rec in out if isinstance(rec, dict)}
    bad = [(mid, rec) for mid, rec in out if not isinstance(rec, dict)]
    keep = df[df["material_id"].astype(str).isin(ok)].reset_index(drop=True)
    records = [ok[str(m)] for m in keep["material_id"]]
    stats = pd.DataFrame([summarize(r) for r in records])
    print(f"{len(records)} crystals ok, {len(bad)} failed in {time.time() - t0:.0f}s")
    print(stats.describe().loc[["mean", "50%", "max"]].round(2).to_string())
    for mid, err in bad[:5]:
        print("failed", mid, err)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "records": records,
            "material_id": keep["material_id"].astype(str).tolist(),
            "mof_name": keep["mof_name"].astype(str).tolist(),
            "energy_total": keep["energy_total"].astype(float).tolist(),
            "formula": keep["pretty_formula"].astype(str).tolist(),
            "natoms": [int(len(r["Z"])) for r in records],
            "stats": stats.mean().to_dict(),
        },
        args.out,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
