#!/usr/bin/env python3
"""Cache every crystal of an ODAC split in all the representations Ablation 24 compares.

Per crystal (see ``ablation_21_cg_gnn/sbu.py`` for the block decomposition):

* atoms: element ``Z`` and the periodic covalent bond graph ``a_src, a_dst, a_len``
  (covalent-radius cutoff x1.15, both directions, bond length only);
* blocks: ``sbu`` (atom -> block), ``kind`` (0 metal cluster, 1 linker, 2 other), the
  block-block bond graph ``b_src, b_dst, b_vec, b_cnt`` (centroid-to-centroid vector of
  every bonded block pair, number of atom bonds);
* ``has_co2``: some block is exactly CO2 (dropped by default downstream).

    python after_break/ablation_24_representations/build_repr_cache.py \
        --csv $ODAC_DATA_ROOT/train.csv --out <cache>/rep_train.pt --workers 16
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


def build_record(numbers, frac, cell, mult: float = 1.15) -> dict:
    from ase import Atoms
    from ase.neighborlist import natural_cutoffs, neighbor_list

    rec = decompose(numbers, frac, cell, mult=mult)
    atoms = Atoms(numbers=numbers, scaled_positions=frac, cell=cell, pbc=True)
    i, j, d = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=mult))
    rec["a_src"] = i.astype(np.int16)
    rec["a_dst"] = j.astype(np.int16)
    rec["a_len"] = d.astype(np.float32)
    sbu = rec["sbu"]
    co2 = False
    for s in range(len(rec["kind"])):
        zs = np.sort(rec["Z"][sbu == s])
        if len(zs) == 3 and zs.tolist() == [6, 8, 8]:
            co2 = True
    rec["has_co2"] = co2
    # positions are not needed by the invariant models; drop to keep the cache small
    for k in ("rel", "cent"):
        rec.pop(k, None)
    return rec


def _work(item):
    mid, cif = item
    try:
        from ase.io import read

        a = read(io.StringIO(cif), format="cif")
        return mid, build_record(a.get_atomic_numbers(), a.get_scaled_positions(), a.cell.array)
    except Exception as exc:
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
    with Pool(args.workers) as pool:
        out = pool.map(_work, list(zip(df["material_id"].astype(str), df["cif"])), chunksize=32)
    ok = {m: r for m, r in out if isinstance(r, dict)}
    bad = [(m, r) for m, r in out if not isinstance(r, dict)]
    keep = df[df["material_id"].astype(str).isin(ok)].reset_index(drop=True)
    records = [ok[str(m)] for m in keep["material_id"]]
    stats = pd.DataFrame([summarize(r) for r in records])
    stats["atom_edges"] = [len(r["a_src"]) for r in records]
    print(f"{len(records)} crystals ok, {len(bad)} failed in {time.time() - t0:.0f}s")
    print(stats.describe().loc[["mean", "50%", "max"]].round(1).to_string())
    for m, e in bad[:5]:
        print("failed", m, e)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "records": records,
            "material_id": keep["material_id"].astype(str).tolist(),
            "mof_name": keep["mof_name"].astype(str).tolist(),
            "energy_total": keep["energy_total"].astype(float).tolist(),
            "formula": keep["pretty_formula"].astype(str).tolist(),
            "natoms": [int(len(r["Z"])) for r in records],
        },
        args.out,
    )
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
