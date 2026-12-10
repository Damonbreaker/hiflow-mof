"""Element families, site classification and the continuous atom-type codebook (Ablation 34).

Site classes (``cls``), computed on the full periodic cell with the same covalent-radius rule as ``sbu.decompose``
(bonded if r <= 1.15 (r_cov_i + r_cov_j)):

  0 PIN       backbone (C/N/O/S/P/B/Si/...), non-terminal atoms, heteroatom-bound terminal H, exotic metals
  1 METAL_M2  isovalent M2+ family  {Zn, Cu, Co, Ni, Mg, Mn, Cd}
  2 METAL_M3  isovalent M3+ family  {Fe, Al, Cr, V, Sc, In}
  3 METAL_OTH metal outside both families (Zr, Hf, Ti, Ca, Sr, ...)  -> pinned (not exchangeable)
  4 TERM_H    terminal H bonded to exactly one carbon
  5 TERM_X    terminal F / Cl / Br bonded to exactly one carbon
  6 TERM_HET  terminal monovalent H/F/Cl/Br bonded to exactly one NON-carbon atom (O-H, N-H, metal-X, ...) -> pinned

Mutable classes: {1, 2, 4, 5}. The allowed element set of a mutable site is its family:
  1 -> M2, 2 -> M3, 4/5 -> {H, F, Cl, Br}.
Single-atom substitution inside a family preserves the atom count N and the formal valence.
"""
from __future__ import annotations

import numpy as np

M2 = (30, 29, 27, 28, 12, 25, 48)  # Zn Cu Co Ni Mg Mn Cd
M3 = (26, 13, 24, 23, 21, 49)  # Fe Al Cr V Sc In
TERM = (1, 9, 17, 35)  # H F Cl Br
TERM_HALOGEN = (9, 17, 35)

PIN, METAL_M2, METAL_M3, METAL_OTH, TERM_H, TERM_X, TERM_HET = range(7)
N_CLS = 7
MUTABLE_CLS = (METAL_M2, METAL_M3, TERM_H, TERM_X)
CLS_NAME = ["pin", "metal_M2", "metal_M3", "metal_other", "term_H_on_C", "term_X_on_C", "term_on_heteroatom"]

# Non-metals as in ablation_21_cg_gnn/sbu.py
NONMETAL_Z = frozenset({1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54, 85, 86})

VOCAB = 101  # atomic numbers 0..100 (0 = padding)

SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 20: "Ca",
    21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga",
    35: "Br", 38: "Sr", 40: "Zr", 47: "Ag", 48: "Cd", 49: "In", 53: "I", 56: "Ba", 57: "La", 72: "Hf", 82: "Pb",
}


def is_metal(z: np.ndarray) -> np.ndarray:
    return np.array([int(x) not in NONMETAL_Z for x in np.asarray(z)], dtype=bool)


def allowed_set_of_cls(c: int) -> tuple[int, ...]:
    if c == METAL_M2:
        return M2
    if c == METAL_M3:
        return M3
    if c in (TERM_H, TERM_X):
        return TERM
    return ()


def allowed_mask_table() -> np.ndarray:
    """(N_CLS, VOCAB) bool: which element indices a site of each class may take (pinned classes: none)."""
    t = np.zeros((N_CLS, VOCAB), dtype=bool)
    for c in MUTABLE_CLS:
        t[c, list(allowed_set_of_cls(c))] = True
    return t


def classify_atoms(atoms, mult: float = 1.15):
    """Return (cls (N,), parent (N,) int, pvec (N,3)) for an ase.Atoms; parent = bonded atom of terminal sites else -1.

    ``pvec`` is the minimum-image vector from the atom to its parent (zeros when no parent).
    """
    from ase.neighborlist import natural_cutoffs, neighbor_list

    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    n = len(z)
    i, j, D = neighbor_list("ijD", atoms, natural_cutoffs(atoms, mult=mult))
    nb: list[list[int]] = [[] for _ in range(n)]
    vec: list[list[np.ndarray]] = [[] for _ in range(n)]
    for a, b, d in zip(i, j, D):
        if a != b:
            nb[int(a)].append(int(b))
            vec[int(a)].append(d)
    cls = np.zeros(n, dtype=np.int64)
    parent = np.full(n, -1, dtype=np.int64)
    pvec = np.zeros((n, 3), dtype=np.float64)
    m2, m3 = set(M2), set(M3)
    for k in range(n):
        zk = int(z[k])
        if zk not in NONMETAL_Z:
            cls[k] = METAL_M2 if zk in m2 else METAL_M3 if zk in m3 else METAL_OTH
        elif zk in TERM and len(nb[k]) == 1:
            p = nb[k][0]
            parent[k] = p
            pvec[k] = vec[k][0]
            if int(z[p]) == 6:
                cls[k] = TERM_H if zk == 1 else TERM_X
            else:
                cls[k] = TERM_HET
        else:
            cls[k] = PIN
    return cls, parent, pvec


# --------------------------------------------------------------------------------------------------------------------
# Continuous atom-type codebook A in R^{d_A}
# --------------------------------------------------------------------------------------------------------------------

# Pauling electronegativities (0 -> filled with the column median); only used to give chemically smooth codes.
_EN = {
    1: 2.20, 3: .98, 4: 1.57, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98, 11: .93, 12: 1.31, 13: 1.61, 14: 1.90,
    15: 2.19, 16: 2.58, 17: 3.16, 19: .82, 20: 1.00, 21: 1.36, 22: 1.54, 23: 1.63, 24: 1.66, 25: 1.55, 26: 1.83,
    27: 1.88, 28: 1.91, 29: 1.90, 30: 1.65, 31: 1.81, 32: 2.01, 33: 2.18, 34: 2.55, 35: 2.96, 37: .82, 38: .95,
    39: 1.22, 40: 1.33, 41: 1.6, 42: 2.16, 44: 2.2, 45: 2.28, 46: 2.20, 47: 1.93, 48: 1.69, 49: 1.78, 50: 1.96,
    51: 2.05, 52: 2.1, 53: 2.66, 55: .79, 56: .89, 57: 1.10, 72: 1.3, 82: 2.33, 83: 2.02,
}


def _period_group(z: int) -> tuple[int, int]:
    bounds = [2, 10, 18, 36, 54, 86, 118]
    p, lo = 1, 0
    for k, b in enumerate(bounds):
        if z <= b:
            p, lo = k + 1, ([0] + bounds)[k]
            break
    off = z - lo
    if p == 1:
        g = 1 if z == 1 else 18
    elif p in (2, 3):
        g = off if off <= 2 else off + 10
    else:
        g = off
        if p in (6, 7) and off > 2:  # lanthanide/actinide block is crude; fine for codes
            g = min(off, 18)
    return p, int(g)


def build_codebook(d_a: int = 16, seed: int = 0) -> np.ndarray:
    """Fixed (VOCAB, d_a) prototypes: 8 standardised physical descriptors + (d_a-8) fixed random columns.

    Chemically similar elements (same group / similar radius, e.g. Zn/Cd, H/F) are close in descriptor space, yet the
    random columns guarantee every pair of elements is separated, so nearest-prototype decoding is well defined.
    """
    from ase.data import atomic_masses, covalent_radii

    assert d_a >= 9, "d_a must be >= 9 (8 descriptors + at least 1 random column)"
    rows = []
    for z in range(VOCAB):
        p, g = _period_group(max(z, 1))
        rows.append(
            [
                p,
                g,
                covalent_radii[z] if z < len(covalent_radii) else 1.5,
                np.log(max(float(atomic_masses[z]), 1.0)) if z < len(atomic_masses) else 4.0,
                _EN.get(z, np.nan),
                float(z not in NONMETAL_Z and z > 0),
                float(z in TERM),
                float(z in (6, 7, 8)),
            ]
        )
    d = np.asarray(rows, dtype=np.float64)
    col_med = np.nanmedian(d, axis=0)
    d = np.where(np.isnan(d), col_med[None], d)
    mu, sd = d[1:].mean(0), d[1:].std(0) + 1e-9
    d = (d - mu) / sd
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.6, size=(VOCAB, d_a - d.shape[1]))
    c = np.concatenate([d, r], axis=1)
    c[0] = 0.0  # padding
    return c.astype(np.float32)


def min_prototype_gap(code: np.ndarray, zs: tuple[int, ...]) -> float:
    c = code[list(zs)]
    dd = np.linalg.norm(c[:, None] - c[None], axis=-1)
    dd[np.diag_indices_from(dd)] = np.inf
    return float(dd.min())
