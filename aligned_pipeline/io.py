"""Crystal output helpers."""

from __future__ import annotations

from pathlib import Path

from ase import Atoms
from ase.io import write


def write_cif(path: str | Path, atom_types, frac_coords, lattice) -> None:
    """Write one generated periodic crystal to CIF."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atoms = Atoms(
        numbers=atom_types,
        scaled_positions=frac_coords % 1.0,
        cell=lattice,
        pbc=True,
    )
    write(path, atoms, format="cif")
