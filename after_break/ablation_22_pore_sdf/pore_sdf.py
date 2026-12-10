"""Signed-distance pore descriptors of a periodic crystal (numpy / scipy / ase only).

For every point x of a regular grid in the cell we compute the *free radius*

    R(x) = min_i ( |x - a_i| - r_i )          (a_i atom centres incl. periodic images,
                                                r_i van der Waals radii)

and the signed distance function is ``sdf(x) = -R(x)``: negative inside the pore
(magnitude = radius of the largest empty sphere centred at x), zero on the vdW surface,
positive inside the framework. A probe of radius p can be centred at x iff ``R(x) >= p``,
which is how the probe-accessible volume, the channel percolation and the pore-limiting
diameter are obtained (the same quantities Zeo++ reports, at grid resolution).

Descriptors (``FEATURES``) are split in two groups so the probes can separate "bulk
cell size" from "pore geometry":

* ``CELL_FEATURES``: log atom count, log cell volume, volume per atom, density;
* ``PORE_FEATURES``: LCD, PLD, void fraction, accessible fraction / channel
  dimensionality / surface proxy for probes sized for H2O, CO2 and larger guests,
  and a histogram of R over the cell.
"""
from __future__ import annotations

import numpy as np
from ase.data import atomic_masses, vdw_radii
from scipy import ndimage
from scipy.spatial import cKDTree

PROBES = (1.0, 1.4, 1.65, 2.0, 3.0)  # Angstrom radii; 1.4 ~ H2O, 1.65 ~ CO2 (3.3 A)
HIST_EDGES = (0.0, 1.0, 1.4, 1.65, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 1e9)

CELL_FEATURES = ["log_natoms", "log_volume", "volume_per_atom", "density"]
PORE_FEATURES = (
    ["lcd", "pld", "void_fraction"]
    + [f"{k}_{p}" for p in PROBES for k in ("acc", "perc", "asa")]
    + [f"hist_{i}" for i in range(len(HIST_EDGES) - 1)]
    + ["r_mean_void", "r_std_void"]
)
FEATURES = CELL_FEATURES + PORE_FEATURES

_RADII = np.where(np.isnan(vdw_radii), 2.0, vdw_radii)
_RADII[0] = 1.2


def free_radius_grid(numbers, frac, cell, spacing: float = 0.8, max_pts: int = 200_000):
    """R(x) on a fractional grid; returns (R[n1,n2,n3], spacing_used, volume)."""
    cell = np.asarray(cell, dtype=np.float64)
    frac = np.asarray(frac, dtype=np.float64) % 1.0
    vol = abs(np.linalg.det(cell))
    lens = np.linalg.norm(cell, axis=1)
    n = np.maximum(np.ceil(lens / spacing).astype(int), 4)
    while n.prod() > max_pts:
        n = np.maximum((n * 0.9).astype(int), 4)
    spacing_used = float(np.mean(lens / n))
    heights = vol / np.linalg.norm(np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1)
    rep = 2 if heights.min() < 6.0 else 1
    shifts = np.array([(i, j, k) for i in range(-rep, rep + 1) for j in range(-rep, rep + 1)
                       for k in range(-rep, rep + 1)], dtype=np.float64)
    rad = _RADII[np.asarray(numbers, dtype=int)]
    pos = ((frac[None] + shifts[:, None, :]).reshape(-1, 3)) @ cell
    rads = np.tile(rad, len(shifts))
    tree = cKDTree(pos)
    g = [(np.arange(k) + 0.5) / k for k in n]
    pts = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3) @ cell
    k = min(16, len(pos))
    d, idx = tree.query(pts, k=k, workers=-1)
    d = d.reshape(len(pts), -1)
    idx = idx.reshape(len(pts), -1)
    r = (d - rads[idx]).min(1)
    return r.reshape(tuple(n)), spacing_used, vol


def percolating_axes(mask: np.ndarray) -> int:
    """Number of lattice axes along which the True region connects to its own image."""
    if not mask.any():
        return 0
    tiled = np.tile(mask, (2, 2, 2))
    lab, _ = ndimage.label(tiled)
    count = 0
    for ax in range(3):
        n = mask.shape[ax]
        a = np.take(lab, 0, axis=ax)
        b = np.take(lab, n, axis=ax)
        both = (a > 0) & (a == b)
        count += int(both.any())
    return count


def pore_limiting_radius(r: np.ndarray, step: float = 0.25) -> float:
    """Largest probe radius whose accessible region percolates along at least one axis."""
    rmax = float(r.max())
    if rmax <= 0:
        return 0.0
    cand = np.arange(step, rmax + 1e-9, step)
    lo, hi, best = 0, len(cand) - 1, 0.0
    while lo <= hi:  # percolation is monotone decreasing in the probe radius
        mid = (lo + hi) // 2
        if percolating_axes(r >= cand[mid]) >= 1:
            best, lo = float(cand[mid]), mid + 1
        else:
            hi = mid - 1
    return best


def pore_descriptors(numbers, frac, cell, spacing: float = 0.8) -> np.ndarray:
    numbers = np.asarray(numbers, dtype=int)
    r, h, vol = free_radius_grid(numbers, frac, cell, spacing)
    natoms = len(numbers)
    mass = float(atomic_masses[numbers].sum())
    density = mass * 1.66054 / vol  # amu / A^3 -> g / cm^3
    cell_f = [np.log(natoms), np.log(vol), vol / natoms, density]

    lcd = 2.0 * max(float(r.max()), 0.0)
    pld = 2.0 * pore_limiting_radius(r)
    feats = [lcd, pld, float((r > 0).mean())]
    for p in PROBES:
        acc = r >= p
        shell = (r >= p) & (r < p + h)
        feats += [float(acc.mean()), float(percolating_axes(acc)) if acc.any() else 0.0,
                  float(shell.mean() / h)]
    hist = np.histogram(r[r > 0], bins=HIST_EDGES)[0] / r.size
    void = r[r > 0]
    feats += hist.tolist()
    feats += [float(void.mean()) if len(void) else 0.0, float(void.std()) if len(void) else 0.0]
    out = np.asarray(cell_f + feats, dtype=np.float32)
    assert len(out) == len(FEATURES)
    return out
