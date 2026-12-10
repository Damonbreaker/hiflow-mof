"""Cheap, deterministic CIF descriptors shared by ``train_arc_surrogate.py`` and ``eval_e2e_cifs.py``.

Pure ase/numpy (no GPU, no torch). Feature vector (length ``N_FEAT``):

  [0]  log(natoms)
  [1]  log(volume)
  [2]  density (g/cm^3)
  [3]  volume per atom
  [4:7]  sorted cell lengths a<=b<=c
  [7:10] cell angles (alpha, beta, gamma)
  [10]   fraction of "heavy" (non-H/C/N/O/F/S/P/Cl/Br/I) atoms (metal proxy)
  [11:111] element fractions for Z = 1..100
"""
from __future__ import annotations

import io

import numpy as np

HEAVY_LIGHT = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
N_FEAT = 11 + 100


def atoms_from_text(cif: str):
    from ase.io import read

    return read(io.StringIO(cif), format="cif")


def cif_features(atoms) -> np.ndarray | None:
    n = len(atoms)
    if n < 2:
        return None
    try:
        vol = float(atoms.get_volume())
    except Exception:
        return None
    if not np.isfinite(vol) or vol <= 0:
        return None
    cell = atoms.cell.cellpar()  # a b c alpha beta gamma
    masses = float(np.sum(atoms.get_masses()))
    density = masses * 1.66053906660 / vol  # amu/Å^3 -> g/cm^3
    z = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    frac = np.bincount(np.clip(z, 0, 100), minlength=101)[1:101].astype(np.float64) / n
    heavy = float(np.mean([int(x) not in HEAVY_LIGHT for x in z]))
    feat = np.concatenate(
        [
            [np.log(n), np.log(vol), density, vol / n],
            np.sort(np.asarray(cell[:3], dtype=np.float64)),
            np.asarray(cell[3:6], dtype=np.float64),
            [heavy],
            frac,
        ]
    )
    assert feat.shape[0] == N_FEAT
    return feat.astype(np.float32)


def cif_text_features(cif: str) -> np.ndarray | None:
    try:
        return cif_features(atoms_from_text(cif))
    except Exception:
        return None


# ---------------------------------------------------------------- v2: smooth, geometry-sensitive
LIGHT = ["H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I"]
METAL_LIST = [
    "Li", "Na", "Mg", "Al", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Sr", "Y", "Zr", "Ag", "Cd", "In", "Ba", "La", "Ce", "Hf", "Pb", "Bi", "U",
]
RDF_CENTERS = np.arange(0.8, 8.0 + 1e-9, 0.2)  # 37 bins, total RDF
MRDF_CENTERS = np.arange(1.6, 4.0 + 1e-9, 0.2)  # 13 bins, metal-centred RDF
RDF_SIGMA = 0.15
PORE_GRID = 8  # 8^3 fixed fractional grid points
PROBE = 1.65  # CO2 kinetic radius (Å)
N_FEAT_V2 = 4 + 6 + 1 + 4 + 5 + len(RDF_CENTERS) + len(MRDF_CENTERS) + len(LIGHT) + 1 + len(METAL_LIST)
FEATURE_VERSION_V2 = "v2_rdf_pore"


def _smear(d: np.ndarray, centers: np.ndarray) -> np.ndarray:
    if d.size == 0:
        return np.zeros(len(centers))
    return np.exp(-((d[:, None] - centers[None, :]) ** 2) / (2 * RDF_SIGMA**2)).sum(0)


def cif_features_v2(atoms) -> np.ndarray | None:
    """Smooth in atomic coordinates (Gaussian-smeared RDFs, fixed-grid pore probes) -> no HGB-style ties."""
    from ase.data import atomic_numbers, vdw_radii
    from ase.neighborlist import natural_cutoffs, neighbor_list
    from scipy.spatial import cKDTree

    n = len(atoms)
    if n < 2:
        return None
    try:
        vol = float(atoms.get_volume())
    except Exception:
        return None
    if not np.isfinite(vol) or vol <= 0:
        return None
    sym = np.asarray(atoms.get_chemical_symbols())
    z = np.asarray(atoms.get_atomic_numbers(), dtype=int)
    masses = float(np.sum(atoms.get_masses()))
    density = masses * 1.66053906660 / vol
    cell = atoms.cell.cellpar()
    rv = np.array([vdw_radii[k] if np.isfinite(vdw_radii[k]) else 2.0 for k in z])
    packing = float(np.sum(4.0 / 3.0 * np.pi * rv**3) / vol)

    i, j, d = neighbor_list("ijd", atoms, float(RDF_CENTERS[-1] + 3 * RDF_SIGMA))
    nn = np.full(n, 8.0)
    if d.size:
        np.minimum.at(nn, i, d)
    ci, _cj = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=1.2))
    coord = np.bincount(ci, minlength=n).astype(np.float64)
    rho = n / vol
    shell = 4 * np.pi * RDF_CENTERS**2 * np.sqrt(2 * np.pi) * RDF_SIGMA
    g = _smear(d, RDF_CENTERS) / (n * rho * shell)
    is_m = np.isin(sym, METAL_LIST)
    n_m = int(is_m.sum())
    if n_m:
        dm = d[is_m[i]]
        mshell = 4 * np.pi * MRDF_CENTERS**2 * np.sqrt(2 * np.pi) * RDF_SIGMA
        gm = _smear(dm, MRDF_CENTERS) / (n_m * rho * mshell)
    else:
        gm = np.zeros(len(MRDF_CENTERS))

    # pore probes: fixed fractional grid, free distance = |r - atom| - r_vdw (3x3x3 images)
    g1 = (np.arange(PORE_GRID) + 0.5) / PORE_GRID
    grid = np.stack(np.meshgrid(g1, g1, g1, indexing="ij"), -1).reshape(-1, 3) @ atoms.cell.array
    frac = atoms.get_scaled_positions(wrap=True)
    shifts = np.array([[a, b, c] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)], dtype=float)
    pos = ((frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)) @ atoms.cell.array
    rr = np.tile(rv, len(shifts))
    tree = cKDTree(pos)
    dd, idx = tree.query(grid, k=min(8, len(pos)))
    free = (dd - rr[idx]).min(1)
    pore = [float(free.max()), float(free.mean()), float((free > PROBE).mean()), float((free > 3.0).mean())]

    comp = np.array([(sym == e).mean() for e in LIGHT])
    mcomp = np.array([(sym == e).mean() for e in METAL_LIST])
    feat = np.concatenate(
        [
            [np.log(n), np.log(vol), density, vol / n],
            np.sort(np.asarray(cell[:3], dtype=np.float64)),
            np.asarray(cell[3:6], dtype=np.float64),
            [packing],
            pore,
            [float(nn.min()), float(nn.mean()), float(nn.std()), float(coord.mean()), float((coord == 0).mean())],
            g,
            gm,
            comp,
            [n_m / n],
            mcomp,
        ]
    )
    assert feat.shape[0] == N_FEAT_V2, (feat.shape, N_FEAT_V2)
    if not np.all(np.isfinite(feat)):
        return None
    return feat.astype(np.float32)


def single_thread_worker() -> None:
    """ProcessPool initializer: 1 BLAS/OpenMP thread per worker (else n_workers x n_cores oversubscription)."""
    import os

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except Exception:
        pass


def clip8(X):
    """Post-StandardScaler clip (module-level so joblib can pickle the surrogate pipeline)."""
    return np.clip(X, -8.0, 8.0)


def features_for_version(version: str):
    return cif_features_v2 if version == FEATURE_VERSION_V2 else cif_features
