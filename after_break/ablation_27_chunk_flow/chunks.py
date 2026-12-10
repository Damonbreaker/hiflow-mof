"""SBU chunk extract / stitch for hierarchical CrystalFlow-style refinement.

Coarse level: SBU graph (metal / linker / guest) from Ablation-21 ``sbu.decompose``.
Fine level: each non-guest SBU is a small crystal-like chunk with local relative
Cartesian coordinates ``rel`` (already unwrapped in ``sbu.decompose``).

Stitch keeps the neighbour lattice and SBU centroids; only ``rel`` is refined
by the local flow (interfaces stay consistent via fixed centroids + optional halo).
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "after_break" / "ablation_21_cg_gnn"))
from sbu import KIND_GUEST, KIND_LINKER, KIND_METAL, decompose  # noqa: E402


KIND_NAME = {KIND_METAL: "metal", KIND_LINKER: "linker", KIND_GUEST: "guest"}


@dataclass
class Chunk:
    """One SBU as a CrystalFlow-sized local structure."""

    atom_types: np.ndarray  # (n,) int
    rel: np.ndarray  # (n, 3) local Cartesian relative to centroid
    kind: int
    sbu_index: int
    atom_indices: np.ndarray  # indices into the parent cell
    centroid: np.ndarray  # (3,) Cartesian wrapped centroid
    material_id: str = ""
    mof_name: str = ""
    y: float = float("nan")
    natoms_cell: int = 0

    @property
    def n(self) -> int:
        return int(self.atom_types.shape[0])


@dataclass
class CellRecord:
    """Full cell + decomposition, enough to stitch refined chunks."""

    atom_types: np.ndarray
    frac: np.ndarray
    cell: np.ndarray
    sbu: np.ndarray
    rel: np.ndarray
    cent: np.ndarray
    kind: np.ndarray
    material_id: str = ""
    mof_name: str = ""
    y: float = float("nan")


def cell_from_cif(cif: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from ase.io import read

    atoms = read(io.StringIO(cif), format="cif")
    return (
        np.asarray(atoms.get_atomic_numbers(), dtype=np.int64),
        np.asarray(atoms.get_scaled_positions(), dtype=np.float64),
        np.asarray(atoms.cell.array, dtype=np.float64),
    )


def cell_from_graph_arrays(graph_arrays) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CrystalFlow cache row: frac, types, lengths, angles, ..."""
    from diffcsp.common.data_utils import lattice_params_to_matrix

    frac, atom_types, length, angle, *_rest = graph_arrays
    a, b, c = [float(x) for x in length]
    alpha, beta, gamma = [float(x) for x in angle]
    cell = np.asarray(lattice_params_to_matrix(a, b, c, alpha, beta, gamma), dtype=np.float64)
    return (
        np.asarray(atom_types, dtype=np.int64),
        np.asarray(frac, dtype=np.float64),
        cell,
    )


def build_cell_record(
    atom_types: np.ndarray,
    frac: np.ndarray,
    cell: np.ndarray,
    *,
    material_id: str = "",
    mof_name: str = "",
    y: float = float("nan"),
) -> CellRecord:
    rec = decompose(atom_types, frac, cell)
    return CellRecord(
        atom_types=np.asarray(rec["Z"], dtype=np.int64),
        frac=np.asarray(frac, dtype=np.float64) % 1.0,
        cell=np.asarray(rec["cell"], dtype=np.float64),
        sbu=np.asarray(rec["sbu"], dtype=np.int64),
        rel=np.asarray(rec["rel"], dtype=np.float64),
        cent=np.asarray(rec["cent"], dtype=np.float64),
        kind=np.asarray(rec["kind"], dtype=np.int64),
        material_id=str(material_id),
        mof_name=str(mof_name),
        y=float(y),
    )


def extract_chunks(
    cell: CellRecord,
    *,
    drop_guest: bool = True,
    n_min: int = 1,
    n_max: int = 40,
) -> list[Chunk]:
    """Split a cell into SBU chunks suitable for local flow training/inference.

    ``n_min`` defaults to 1 so isolated metal nodes (common in ODAC) are kept;
    single-atom chunks are identity-ish under the local flow but still stitch.
    """
    out: list[Chunk] = []
    for s in range(len(cell.kind)):
        k = int(cell.kind[s])
        if drop_guest and k == KIND_GUEST:
            continue
        idx = np.where(cell.sbu == s)[0]
        n = int(idx.size)
        # Metals of size 1 are allowed even if n_min > 1 (isolated metal sites).
        lo = 1 if k == KIND_METAL else n_min
        if n < lo or n > n_max:
            continue
        out.append(
            Chunk(
                atom_types=cell.atom_types[idx].copy(),
                rel=cell.rel[idx].copy(),
                kind=k,
                sbu_index=s,
                atom_indices=idx.copy(),
                centroid=cell.cent[s].copy(),
                material_id=cell.material_id,
                mof_name=cell.mof_name,
                y=cell.y,
                natoms_cell=int(cell.atom_types.shape[0]),
            )
        )
    return out


def stitch_chunks(
    cell: CellRecord,
    refined: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply refined ``rel`` for selected SBU indices; return (types, frac, cell).

    ``refined[sbu_index] = (n_s, 3)`` relative Cartesians in the same order as
    ``extract_chunks`` / ``atom_indices`` for that SBU.
    """
    rel = cell.rel.copy()
    for s, new_rel in refined.items():
        idx = np.where(cell.sbu == int(s))[0]
        new_rel = np.asarray(new_rel, dtype=np.float64)
        if new_rel.shape != (idx.size, 3):
            raise ValueError(
                f"SBU {s}: refined rel shape {new_rel.shape} != {(idx.size, 3)}"
            )
        rel[idx] = new_rel
    # Reconstruct unwrapped Cartesians from centroid + rel, then wrap to frac.
    cart = cell.cent[cell.sbu] + rel
    inv = np.linalg.inv(cell.cell)
    frac = (cart @ inv) % 1.0
    return cell.atom_types.copy(), frac, cell.cell.copy()


def chunk_to_dict(ch: Chunk) -> dict[str, Any]:
    return {
        "atom_types": ch.atom_types.astype(np.int16),
        "rel": ch.rel.astype(np.float32),
        "kind": int(ch.kind),
        "sbu_index": int(ch.sbu_index),
        "atom_indices": ch.atom_indices.astype(np.int32),
        "centroid": ch.centroid.astype(np.float32),
        "material_id": ch.material_id,
        "mof_name": ch.mof_name,
        "y": float(ch.y),
        "natoms_cell": int(ch.natoms_cell),
        "n": int(ch.n),
    }


def dict_to_chunk(d: dict[str, Any]) -> Chunk:
    return Chunk(
        atom_types=np.asarray(d["atom_types"], dtype=np.int64),
        rel=np.asarray(d["rel"], dtype=np.float64),
        kind=int(d["kind"]),
        sbu_index=int(d["sbu_index"]),
        atom_indices=np.asarray(d["atom_indices"], dtype=np.int64),
        centroid=np.asarray(d["centroid"], dtype=np.float64),
        material_id=str(d.get("material_id", "")),
        mof_name=str(d.get("mof_name", "")),
        y=float(d.get("y", float("nan"))),
        natoms_cell=int(d.get("natoms_cell", 0)),
    )
