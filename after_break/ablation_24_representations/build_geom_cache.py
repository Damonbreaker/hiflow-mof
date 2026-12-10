#!/usr/bin/env python3
"""Cache atomic coordinates, cells, and periodic radius graphs for ODAC splits.

Reads ``{split}.csv`` in the exact same row order as ``rep_{split}.pt`` (drops nothing;
downstream ``GeomData`` filters CO2 frames via ``rep_{split}.pt``). Stores compact flat
CSR tensors:

* ``Z`` (uint8), ``pos`` (float32, Cartesian A), ``cell`` (float32, 3x3)
* ``src`` (int16, sender j), ``dst`` (int16, sorted receiver i),
  ``cell_offset`` (int8, integer shift S so vec(dst->src) = pos[src] - pos[dst] + S @ cell)
* ``atom_ptr``, ``edge_ptr`` (int64)

    python after_break/ablation_24_representations/build_geom_cache.py \
        --csv baselines/crystalflow/data/odac_nle150/train.csv \
        --rep-cache /media/user/New/Jatin/abl24_cache/rep_train.pt \
        --out /media/user/New/Jatin/abl24_cache/geom_train.pt --workers 16
"""
from __future__ import annotations

import argparse
import io
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch

_CUTOFF = 6.0
_MAX_NEIGHBORS = 32


def _init_worker(cutoff: float, max_neighbors: int) -> None:
    global _CUTOFF, _MAX_NEIGHBORS
    _CUTOFF = float(cutoff)
    _MAX_NEIGHBORS = int(max_neighbors)


def _work(item: tuple[str, str]):
    mid, cif = item
    from ase.io import read
    from ase.neighborlist import neighbor_list

    atoms = read(io.StringIO(cif), format="cif")
    n = len(atoms)
    assert n <= 32767, f"{mid}: n_atoms={n} exceeds int16"
    z = atoms.get_atomic_numbers().astype(np.uint8)
    pos = atoms.get_positions().astype(np.float32)
    cell = atoms.cell.array.astype(np.float32)

    i, j, S, d = neighbor_list("ijSd", atoms, _CUTOFF)
    if len(i) > 0:
        order = np.lexsort((d, i))
        i, j, S = i[order], j[order], S[order]
        counts = np.bincount(i, minlength=n)
        starts = np.repeat(np.cumsum(counts) - counts, counts)
        keep = (np.arange(len(i)) - starts) < _MAX_NEIGHBORS
        i, j, S = i[keep], j[keep], S[keep]
        if len(S):
            assert int(np.abs(S).max()) <= 127, f"{mid}: cell offset exceeds int8"
    return (
        mid,
        z,
        pos,
        cell,
        j.astype(np.int16),
        i.astype(np.int16),
        S.astype(np.int8),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rep-cache", default="", help="optional rep_<split>.pt to verify row order & atom counts")
    ap.add_argument("--cutoff", type=float, default=6.0)
    ap.add_argument("--max-neighbors", type=int, default=32)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, usecols=["material_id", "cif"])
    if args.max_rows:
        df = df.head(args.max_rows)
    mids = df["material_id"].astype(str).tolist()
    cifs = df["cif"].tolist()

    rep = None
    if args.rep_cache:
        rep = torch.load(args.rep_cache, map_location="cpu", weights_only=False)
        rep_mids = [str(m) for m in rep["material_id"]]
        if args.max_rows:
            rep_mids = rep_mids[: args.max_rows]
        assert mids == rep_mids, f"material_id mismatch between {args.csv} and {args.rep_cache}"

    t0 = time.time()
    items = list(zip(mids, cifs))
    if args.workers > 1:
        with Pool(args.workers, initializer=_init_worker, initargs=(args.cutoff, args.max_neighbors)) as pool:
            out = pool.map(_work, items, chunksize=32)
    else:
        _init_worker(args.cutoff, args.max_neighbors)
        out = [_work(it) for it in items]

    if rep is not None:
        for idx, rec in enumerate(out):
            assert len(rec[1]) == len(rep["records"][idx]["Z"]), f"atom count mismatch at {idx} ({rec[0]})"

    n_atoms = np.array([len(r[1]) for r in out], dtype=np.int64)
    n_edges = np.array([len(r[4]) for r in out], dtype=np.int64)
    atom_ptr = np.concatenate([[0], np.cumsum(n_atoms)])
    edge_ptr = np.concatenate([[0], np.cumsum(n_edges)])

    payload = {
        "material_id": [r[0] for r in out],
        "cutoff": float(args.cutoff),
        "max_neighbors": int(args.max_neighbors),
        "atom_ptr": torch.from_numpy(atom_ptr),
        "edge_ptr": torch.from_numpy(edge_ptr),
        "Z": torch.from_numpy(np.concatenate([r[1] for r in out])),
        "pos": torch.from_numpy(np.concatenate([r[2] for r in out], axis=0)),
        "cell": torch.from_numpy(np.stack([r[3] for r in out], axis=0)),
        "src": torch.from_numpy(np.concatenate([r[4] for r in out])),
        "dst": torch.from_numpy(np.concatenate([r[5] for r in out])),
        "cell_offset": torch.from_numpy(np.concatenate([r[6] for r in out], axis=0)),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    mb = Path(args.out).stat().st_size / (1024 * 1024)
    print(
        f"wrote {args.out} ({mb:.1f} MB): {len(out)} crystals, "
        f"{int(atom_ptr[-1])} atoms, {int(edge_ptr[-1])} edges "
        f"(mean deg {edge_ptr[-1] / max(atom_ptr[-1], 1):.1f}) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
