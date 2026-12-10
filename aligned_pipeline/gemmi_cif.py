"""Shared GEMMI CIF parsing and Niggli reduction for both model stages."""

from __future__ import annotations

import re
from typing import Any

import gemmi
import numpy as np


def preprocess_cif(text: str) -> str:
    """Quote unquoted CIF scalar values containing spaces."""
    lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        match = re.match(r"^(_[^\s]+)([\t ]+)(.+)$", stripped)
        if not match:
            lines.append(line)
            continue
        tag, separator, value = match.group(1), match.group(2), match.group(3).strip()
        if value.startswith(("'", '"', ";")) or " " not in value:
            lines.append(line)
            continue
        indent = line[: len(line) - len(stripped)]
        lines.append(f"{indent}{tag}{separator}'{value}'")
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def site_fractional(site: Any) -> tuple[float, float, float]:
    position = getattr(site, "fract", None)
    if position is None:
        position = getattr(site, "frac", None)
    if position is None:
        raise AttributeError("GEMMI site has neither .fract nor .frac")
    return float(position.x), float(position.y), float(position.z)


def _centring(structure: gemmi.SmallStructure) -> str:
    spacegroup = getattr(structure, "spacegroup", None)
    if spacegroup is not None:
        try:
            return spacegroup.centring_type()
        except Exception:
            pass
    hm = (structure.spacegroup_hm or "").strip()
    if hm:
        for constructor in (
            lambda: gemmi.find_spacegroup_by_name(hm),
            lambda: gemmi.SpaceGroup(hm),
        ):
            try:
                spacegroup = constructor()
                if spacegroup is not None:
                    return spacegroup.centring_type()
            except Exception:
                continue
    return "P"


def _copy_metadata(source, destination) -> None:
    destination.name = source.name
    destination.spacegroup_hm = source.spacegroup_hm
    try:
        destination.spacegroup_number = source.spacegroup_number
    except Exception:
        pass


def _copy_site(site) -> gemmi.SmallStructure.Site:
    copied = gemmi.SmallStructure.Site()
    copied.label = site.label
    copied.type_symbol = site.type_symbol
    copied.element = site.element
    copied.occ = site.occ
    copied.fract = gemmi.Fractional(*site_fractional(site))
    return copied


def _niggli_reduce(structure: gemmi.SmallStructure) -> gemmi.SmallStructure:
    original_cell = structure.cell
    gruber = gemmi.GruberVector(
        original_cell, _centring(structure), track_change_of_basis=True
    )
    gruber.niggli_reduce()
    reduced_cell = gruber.get_cell()

    reduced = gemmi.SmallStructure()
    _copy_metadata(structure, reduced)
    reduced.cell = reduced_cell
    for site in structure.sites:
        copied = _copy_site(site)
        cartesian = original_cell.orthogonalize(
            gemmi.Fractional(*site_fractional(site))
        )
        copied.fract = reduced_cell.fractionalize(cartesian)
        reduced.add_site(copied)
    return reduced


def _canonicalize(structure: gemmi.SmallStructure) -> gemmi.SmallStructure:
    cell = structure.cell
    canonical = gemmi.SmallStructure()
    _copy_metadata(structure, canonical)
    canonical.cell = gemmi.UnitCell(
        cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma
    )
    for site in structure.sites:
        canonical.add_site(_copy_site(site))
    return canonical


def build_small_structure(
    crystal_str: str,
    *,
    niggli: bool = True,
    primitive: bool = False,
) -> gemmi.SmallStructure:
    """Parse one CIF and optionally apply GEMMI Niggli reduction."""
    if primitive:
        raise NotImplementedError(
            "primitive=True is not implemented for the GEMMI path; "
            "the Perov-5 experiments use primitive=false"
        )
    document = gemmi.cif.read_string(preprocess_cif(crystal_str))
    if len(document) == 0:
        raise ValueError("No data blocks in CIF string")
    try:
        block = document.sole_block()
    except Exception:
        block = document[0]
    structure = gemmi.make_small_structure_from_block(block)
    if len(structure.sites) == 0:
        raise ValueError("GEMMI read zero sites from CIF string")
    if niggli:
        structure = _niggli_reduce(structure)
    return _canonicalize(structure)


def structure_arrays(structure: gemmi.SmallStructure):
    """Return fractional coordinates, atomic numbers, lengths, and angles."""
    cell = structure.cell
    frac_coords = np.asarray(
        [site_fractional(site) for site in structure.sites], dtype=float
    )
    atom_types = np.asarray(
        [int(site.element.atomic_number) for site in structure.sites],
        dtype=int,
    )
    lengths = np.asarray([cell.a, cell.b, cell.c], dtype=float)
    angles = np.asarray([cell.alpha, cell.beta, cell.gamma], dtype=float)
    return frac_coords, atom_types, lengths, angles
