"""Geometry metrics used by Ab32 refine / smoke test (numpy + ase only)."""
from __future__ import annotations

import numpy as np


def min_dist(atoms, cutoff: float = 3.0) -> float:
    from ase.neighborlist import neighbor_list

    if len(atoms) < 2:
        return float("inf")
    d = neighbor_list("d", atoms, cutoff)
    return float(d.min()) if len(d) else float(cutoff)


def bond_pairs(atoms, mult: float = 1.15) -> tuple[np.ndarray, np.ndarray]:
    """Unique bonded pairs (i<j): r <= mult * (r_cov_i + r_cov_j), periodic."""
    from ase.neighborlist import natural_cutoffs, neighbor_list

    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=mult))
    m = i < j
    pairs = np.unique(np.stack([i[m], j[m]], axis=1), axis=0)
    return pairs[:, 0], pairs[:, 1]


def pair_lengths(atoms, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    from ase.geometry import find_mic

    D = atoms.positions[j] - atoms.positions[i]
    Dm, _ = find_mic(D, atoms.cell, atoms.pbc)
    return np.linalg.norm(Dm, axis=1)


def bond_dev_pairmedian(atoms, i: np.ndarray, j: np.ndarray) -> float:
    """Reference-free proxy: mean |d - median(d of the same element pair)| over the given bonds (A)."""
    d = pair_lengths(atoms, i, j)
    Z = atoms.get_atomic_numbers()
    a, b = np.minimum(Z[i], Z[j]), np.maximum(Z[i], Z[j])
    key = a.astype(np.int64) * 1000 + b
    dev = np.zeros_like(d)
    for k in np.unique(key):
        m = key == k
        dev[m] = np.abs(d[m] - np.median(d[m]))
    return float(dev.mean()) if len(dev) else 0.0


def bond_mae_vs_ref(atoms, ref, i: np.ndarray, j: np.ndarray) -> float:
    """Mean |d(atoms) - d(ref)| over bonds (i, j) taken from ``ref`` (same atom order), minimum image (A)."""
    return float(np.abs(pair_lengths(atoms, i, j) - pair_lengths(ref, i, j)).mean()) if len(i) else 0.0


def max_min_image_shift(a0, a1) -> tuple[float, float]:
    """(max, rms) per-atom displacement between two structures of identical cell and atom order."""
    ds = a1.get_scaled_positions(wrap=False) - a0.get_scaled_positions(wrap=False)
    ds -= np.round(ds)
    d = np.linalg.norm(ds @ np.asarray(a0.cell), axis=1)
    return float(d.max()), float(np.sqrt((d**2).mean()))
