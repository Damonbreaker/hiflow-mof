"""Periodic halo construction for SBU chunks (Ablation 32).

Chunk = one SBU from ``sbu.decompose`` (Ab21), exactly as in Ab27/Ab31. The new ingredient is the **halo**:
atoms of *other* SBUs (and periodic images of the chunk's own atoms) that lie within ``r_halo`` of any active
atom, found with a periodic neighbour list (minimum-image convention generalised to every image that is in
range, so it is also right for cells shorter than 2 * r_halo).

Frames: all coordinates of one chunk sample are expressed relative to ``cent[s]`` (Ab27 convention), i.e.
``active_x = rel`` and ``halo_x = pos_halo - cent[s]``. Cartesian position of a cell atom = ``cent[sbu] + rel``.

This module is numpy / ase only (no torch) so cache building and tests stay light.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
for _p in (AFTER_BREAK / "ablation_27_chunk_flow", AFTER_BREAK / "ablation_21_cg_gnn"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from chunks import CellRecord, build_cell_record, cell_from_cif  # noqa: E402,F401
from sbu import KIND_GUEST, KIND_LINKER, KIND_METAL  # noqa: E402,F401

R_HALO = 3.5
MAX_HALO = 96
N_MAX = 40
N_MIN_LINKER = 2
N_MIN_METAL = 2  # n == 1 metals are never flowed (clean anchors)

STAGE_KIND = {"metal": KIND_METAL, "linker": KIND_LINKER}


@dataclass
class Halo:
    """Halo of one chunk. ``x`` is relative to ``cent[sbu]``."""

    z: np.ndarray  # (m,) int64
    x: np.ndarray  # (m, 3) float64
    src: np.ndarray  # (m,) index of the cell atom the halo atom is an image of
    shift: np.ndarray  # (m, 3) integer lattice shift of that image
    dmin: np.ndarray  # (m,) distance to the nearest active atom


def cell_positions(rec: CellRecord, rel: np.ndarray | None = None) -> np.ndarray:
    """Cartesian positions of every atom (chunk frames re-attached to their centroids)."""
    r = rec.rel if rel is None else rel
    return rec.cent[rec.sbu] + r


def chunk_ids(rec: CellRecord, stage: str, n_max: int = N_MAX, n_min: int | None = None) -> list[int]:
    """SBU indices flowed in ``stage`` ('metal' | 'linker'); n==1 metals and guests are excluded."""
    kind = STAGE_KIND[stage]
    lo = (N_MIN_METAL if stage == "metal" else N_MIN_LINKER) if n_min is None else n_min
    sizes = np.bincount(rec.sbu, minlength=len(rec.kind))
    return [
        int(s)
        for s in range(len(rec.kind))
        if int(rec.kind[s]) == kind and lo <= int(sizes[s]) <= n_max
    ]


def build_halos(
    rec: CellRecord,
    rel: np.ndarray,
    sbu_ids: list[int],
    *,
    r_halo: float = R_HALO,
    max_halo: int = MAX_HALO,
) -> dict[int, Halo]:
    """Periodic halos for the requested chunks, from the *current* coordinates ``rel``.

    Called again after every stage, so a later stage sees the already-updated atoms of earlier stages.
    """
    from ase import Atoms
    from ase.neighborlist import neighbor_list

    pos = cell_positions(rec, rel)
    cell = np.asarray(rec.cell, dtype=np.float64)
    atoms = Atoms(numbers=rec.atom_types, positions=pos, cell=cell, pbc=True)
    i, j, S, D = neighbor_list("ijSD", atoms, float(r_halo))
    d = np.linalg.norm(D, axis=1)
    sbu_i = rec.sbu[i]
    order = np.argsort(sbu_i, kind="stable")
    i, j, S, d, sbu_i = i[order], j[order], S[order], d[order], sbu_i[order]
    bounds = np.searchsorted(sbu_i, np.arange(len(rec.kind) + 1))
    out: dict[int, Halo] = {}
    for s in sbu_ids:
        lo, hi = int(bounds[s]), int(bounds[s + 1])
        jj, SS, dd = j[lo:hi], S[lo:hi], d[lo:hi]
        # drop the chunk's own atoms in the home image (they are the active atoms)
        own = (rec.sbu[jj] == s) & np.all(SS == 0, axis=1)
        jj, SS, dd = jj[~own], SS[~own], dd[~own]
        if jj.size == 0:
            out[s] = Halo(
                np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0, np.int64), np.zeros((0, 3), np.int64), np.zeros(0)
            )
            continue
        key = np.concatenate([jj[:, None], SS], axis=1)
        uniq, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        dmin = np.full(len(uniq), np.inf)
        np.minimum.at(dmin, inv, dd)
        keep = np.argsort(dmin, kind="stable")[: int(max_halo)]
        uniq, dmin = uniq[keep], dmin[keep]
        hj, hS = uniq[:, 0].astype(np.int64), uniq[:, 1:].astype(np.int64)
        hx = pos[hj] + hS @ cell - rec.cent[s]
        out[s] = Halo(rec.atom_types[hj].astype(np.int64), hx, hj, hS, dmin)
    return out


def sample_dict(
    rec: CellRecord,
    rel: np.ndarray,
    s: int,
    halo: Halo,
    *,
    y: float = float("nan"),
    mid: str = "",
) -> dict:
    """One chunk sample (numpy). ``x`` is the active chunk in its own frame."""
    idx = np.where(rec.sbu == s)[0]
    return {
        "z": rec.atom_types[idx].astype(np.int16),
        "x": np.asarray(rel[idx], dtype=np.float32),
        "hz": halo.z.astype(np.int16),
        "hx": halo.x.astype(np.float32),
        "kind": int(rec.kind[s]),
        "sbu_index": int(s),
        "atom_indices": idx.astype(np.int32),
        "y": float(y),
        "material_id": str(mid),
    }


def cell_to_samples(
    rec: CellRecord,
    *,
    y: float,
    mid: str = "",
    r_halo: float = R_HALO,
    max_halo: int = MAX_HALO,
    n_max: int = N_MAX,
    max_chunks: int = 0,
    rng: np.random.Generator | None = None,
) -> list[dict]:
    """All trainable chunks of one cell (true geometry, true halos). ``max_chunks`` subsamples per cell."""
    ids = chunk_ids(rec, "metal", n_max) + chunk_ids(rec, "linker", n_max)
    if max_chunks and len(ids) > max_chunks:
        rng = rng or np.random.default_rng(0)
        ids = sorted(rng.choice(ids, size=max_chunks, replace=False).tolist())
    halos = build_halos(rec, rec.rel, ids, r_halo=r_halo, max_halo=max_halo)
    return [sample_dict(rec, rec.rel, s, halos[s], y=y, mid=mid) for s in ids]


def cif_to_record(path_or_text: str) -> tuple[CellRecord, np.ndarray, np.ndarray, np.ndarray]:
    """(rec, Z, frac, cell) from a CIF file path or CIF text. ``rec.cell`` is the exact input cell."""
    text = path_or_text
    if "data_" not in path_or_text[:4000] and Path(path_or_text).is_file():
        text = Path(path_or_text).read_text()
    Z, frac, cell = cell_from_cif(text)
    rec = build_cell_record(Z, frac, cell)
    rec.cell = np.asarray(cell, dtype=np.float64)  # decompose() stores float32; keep the exact cell
    return rec, Z, frac, cell
