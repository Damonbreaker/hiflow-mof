"""Coarse-grain a periodic MOF cell into super-nodes (SBUs) without MOFid.

Ablation 19's building-block tags came from MOFid and failed on every crystal
(``mofid_ok_fraction = 0.0``), so the tags fell back to element sets. This module needs
only a covalent-radius bond graph on the periodic cell:

* organic atoms (non-metals) are connected through non-metal--non-metal bonds; every
  connected component that contains carbon is one **linker** super-node;
* metal atoms are connected through metal--metal bonds and through the carbon-free
  non-metal components they bond to (oxo, hydroxo, aqua, halide); each connected
  group with at least one metal is one **metal cluster** super-node;
* carbon-free components that touch no metal are **guest** super-nodes.

Each super-node keeps its atoms (element, position relative to the node centroid), the
wrapped Cartesian centroid, and the exact centroid-to-centroid vector of every bonded
neighbour image, so the coarse graph is periodic and carries the net topology.
"""
from __future__ import annotations

import numpy as np
from ase import Atoms
from ase.neighborlist import natural_cutoffs, neighbor_list

KIND_METAL, KIND_LINKER, KIND_GUEST = 0, 1, 2

# H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, Ge, As, Se, Br, Kr, Te, I, Xe, At, Rn
NONMETAL_Z = frozenset(
    {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54, 85, 86}
)


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def decompose(
    numbers: np.ndarray,
    frac: np.ndarray,
    cell: np.ndarray,
    mult: float = 1.15,
) -> dict:
    """Return the coarse-grained record of one periodic crystal."""
    numbers = np.asarray(numbers, dtype=np.int64)
    n = len(numbers)
    atoms = Atoms(numbers=numbers, scaled_positions=np.asarray(frac), cell=np.asarray(cell), pbc=True)
    i, j, S, D = neighbor_list("ijSD", atoms, natural_cutoffs(atoms, mult=mult))
    is_metal = np.array([int(z) not in NONMETAL_Z for z in numbers])

    # 1. organic components over non-metal -- non-metal bonds
    uf_org = _UF(n)
    for a, b in zip(i, j):
        if not is_metal[a] and not is_metal[b]:
            uf_org.union(int(a), int(b))
    org_root = np.array([uf_org.find(k) if not is_metal[k] else -1 for k in range(n)])
    has_c = {}
    for k in range(n):
        if org_root[k] >= 0:
            has_c[org_root[k]] = has_c.get(org_root[k], False) or numbers[k] == 6

    # 2. metal clusters: metals + carbon-free non-metal components touching them
    uf_met = _UF(2 * n)  # node n + root id is the carbon-free component
    for a, b in zip(i, j):
        a, b = int(a), int(b)
        if is_metal[a] and is_metal[b]:
            uf_met.union(a, b)
        elif is_metal[a] != is_metal[b]:
            m, x = (a, b) if is_metal[a] else (b, a)
            if not has_c.get(org_root[x], False):
                uf_met.union(m, n + int(org_root[x]))

    label = np.full(n, -1, dtype=np.int64)
    key_of: dict[tuple, int] = {}
    kinds: list[int] = []
    metal_roots = {uf_met.find(k) for k in range(n) if is_metal[k]}
    for k in range(n):
        if is_metal[k]:
            key = ("m", uf_met.find(k))
            kind = KIND_METAL
        elif has_c.get(org_root[k], False):
            key = ("l", int(org_root[k]))
            kind = KIND_LINKER
        else:
            root = uf_met.find(n + int(org_root[k]))
            if root in metal_roots:
                key, kind = ("m", root), KIND_METAL
            else:
                key, kind = ("g", int(org_root[k])), KIND_GUEST
        if key not in key_of:
            key_of[key] = len(kinds)
            kinds.append(kind)
        label[k] = key_of[key]
    m = len(kinds)

    # 3. unwrap each super-node through its internal bonds
    pos = atoms.positions
    unwrapped = pos.copy()
    seen = np.zeros(n, dtype=bool)
    adj: list[list[tuple[int, np.ndarray]]] = [[] for _ in range(n)]
    for a, b, d in zip(i, j, D):
        if label[a] == label[b]:
            adj[int(a)].append((int(b), d))
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            u = stack.pop()
            for v, d in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    unwrapped[v] = unwrapped[u] + d
                    stack.append(v)
    cent = np.zeros((m, 3))
    for s in range(m):
        cent[s] = unwrapped[label == s].mean(0)
    rel = unwrapped - cent[label]

    # 4. bonded super-node pairs with the exact centroid-to-centroid vector
    bonds: dict[tuple, float] = {}
    for a, b, d in zip(i, j, D):
        a, b = int(a), int(b)
        if label[a] == label[b]:
            continue
        vec = rel[a] + d - rel[b]
        key = (int(label[a]), int(label[b]), *np.round(vec, 1).tolist())
        bonds[key] = bonds.get(key, 0.0) + 1.0
    if bonds:
        src = np.array([k[0] for k in bonds], dtype=np.int32)
        dst = np.array([k[1] for k in bonds], dtype=np.int32)
        vec = np.array([k[2:] for k in bonds], dtype=np.float32)
        cnt = np.array(list(bonds.values()), dtype=np.float32)
    else:
        src = dst = np.zeros(0, dtype=np.int32)
        vec = np.zeros((0, 3), dtype=np.float32)
        cnt = np.zeros(0, dtype=np.float32)

    inv = np.linalg.inv(np.asarray(cell, dtype=np.float64))
    cent_wrapped = ((cent @ inv) % 1.0) @ np.asarray(cell, dtype=np.float64)
    return {
        "Z": numbers.astype(np.int16),
        "sbu": label.astype(np.int32),
        "rel": rel.astype(np.float32),
        "cent": cent_wrapped.astype(np.float32),
        "kind": np.asarray(kinds, dtype=np.int8),
        "cell": np.asarray(cell, dtype=np.float32),
        "b_src": src,
        "b_dst": dst,
        "b_vec": vec,
        "b_cnt": cnt,
    }


def summarize(rec: dict) -> dict:
    kind = rec["kind"]
    sizes = np.bincount(rec["sbu"], minlength=len(kind))
    return {
        "n_atoms": int(len(rec["Z"])),
        "n_sbu": int(len(kind)),
        "n_metal": int((kind == KIND_METAL).sum()),
        "n_linker": int((kind == KIND_LINKER).sum()),
        "n_guest": int((kind == KIND_GUEST).sum()),
        "max_sbu_atoms": int(sizes.max()) if len(sizes) else 0,
        "n_bonded_edges": int(len(rec["b_src"])),
    }
