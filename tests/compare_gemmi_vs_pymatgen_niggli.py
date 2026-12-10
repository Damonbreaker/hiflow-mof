#!/usr/bin/env python3
"""
Independent comparison: original CDVAE (pymatgen) vs our GEMMI path.

Does NOT import cdvae.common.data_utils — both pipelines are inlined here.

Default: first 5 rows of data/perov_5/train.csv

Usage (from repo root, with cdvae_org env active on Pragya):
  python scripts/compare_gemmi_vs_pymatgen_niggli.py
  python scripts/compare_gemmi_vs_pymatgen_niggli.py --n 5 --csv data/perov_5/train.csv
  python scripts/compare_gemmi_vs_pymatgen_niggli.py --random --seed 0
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

try:
    import gemmi
    from ase import Atoms
    from ase.geometry import cellpar_to_cell
    from pymatgen.core.lattice import Lattice
    from pymatgen.core.structure import Structure
except ImportError as e:
    print(
        "Missing dependency:", e,
        "\nActivate the cdvae_org env (gemmi + pymatgen + ase + pandas + numpy).",
        file=sys.stderr,
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = REPO_ROOT / "data" / "perov_5" / "train.csv"

# ---------------------------------------------------------------------------
# ORIGINAL CDVAE path (pymatgen) — mirrors upstream build_crystal
# ---------------------------------------------------------------------------


def build_crystal_pymatgen(crystal_str: str, niggli: bool = True, primitive: bool = False):
    """Exact original CDVAE build_crystal."""
    crystal = Structure.from_str(crystal_str, fmt="cif")
    if primitive:
        crystal = crystal.get_primitive_structure()
    if niggli:
        crystal = crystal.get_reduced_structure()
    return Structure(
        lattice=Lattice.from_parameters(*crystal.lattice.parameters),
        species=crystal.species,
        coords=crystal.frac_coords,
        coords_are_cartesian=False,
    )


def pymatgen_to_arrays(structure: Structure):
    lengths = np.array(structure.lattice.abc, dtype=float)
    angles = np.array(structure.lattice.angles, dtype=float)
    frac = np.asarray(structure.frac_coords, dtype=float)
    Z = np.asarray(structure.atomic_numbers, dtype=int)
    return lengths, angles, frac, Z


def pymatgen_to_ase(structure: Structure) -> Atoms:
    lengths, angles, frac, Z = pymatgen_to_arrays(structure)
    cell = cellpar_to_cell(
        [float(lengths[0]), float(lengths[1]), float(lengths[2]),
         float(angles[0]), float(angles[1]), float(angles[2])]
    )
    return Atoms(
        numbers=Z,
        scaled_positions=frac,
        cell=cell,
        pbc=True,
    )


# ---------------------------------------------------------------------------
# OUR path (GEMMI) — mirrors Blocks 2–5 helpers
# ---------------------------------------------------------------------------


def preprocess_cif_for_gemmi(text: str) -> str:
    new_lines = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith("_") or stripped.startswith("loop_"):
            new_lines.append(line)
            continue
        match = re.match(r"^(_[^\s]+)([\t ]+)(.+)$", stripped)
        if not match:
            new_lines.append(line)
            continue
        tag, sep, value = match.group(1), match.group(2), match.group(3).strip()
        if value.startswith(("'", '"', ";")) or " " not in value:
            new_lines.append(line)
            continue
        indent = line[: len(line) - len(stripped)]
        new_lines.append(f"{indent}{tag}{sep}'{value}'")
    suffix = "\n" if text.endswith("\n") else ""
    return "\n".join(new_lines) + suffix


def _site_frac(site: Any) -> Tuple[float, float, float]:
    fract = getattr(site, "fract", None)
    if fract is not None:
        return (float(fract.x), float(fract.y), float(fract.z))
    frac = getattr(site, "frac", None)
    if frac is not None:
        return (float(frac.x), float(frac.y), float(frac.z))
    raise AttributeError("gemmi site has neither .fract nor .frac")


def _lattice_centring(structure: gemmi.SmallStructure) -> str:
    """
    Centring type for GruberVector (gemmi 0.7.x).

    SmallStructure in 0.7.x has no set_spacegroup(); use spacegroup property
    or HM name, else fall back to primitive 'P'.
    """
    sg = getattr(structure, "spacegroup", None)
    if sg is not None:
        try:
            return sg.centring_type()
        except Exception:
            pass

    hm = (structure.spacegroup_hm or "").strip()
    if hm:
        for finder in (
            lambda: gemmi.find_spacegroup_by_name(hm),
            lambda: gemmi.SpaceGroup(hm),
        ):
            try:
                sg = finder()
                if sg is not None:
                    return sg.centring_type()
            except Exception:
                continue
    return "P"


def _copy_site(site: gemmi.SmallStructure.Site) -> gemmi.SmallStructure.Site:
    ns = gemmi.SmallStructure.Site()
    ns.label = site.label
    ns.type_symbol = site.type_symbol
    ns.element = site.element
    ns.occ = site.occ
    x, y, z = _site_frac(site)
    ns.fract = gemmi.Fractional(x, y, z)
    return ns


def _copy_meta(src: gemmi.SmallStructure, dst: gemmi.SmallStructure) -> None:
    """Copy name / spacegroup tags without set_spacegroup (API-safe for 0.7.x)."""
    dst.name = src.name
    dst.spacegroup_hm = src.spacegroup_hm
    try:
        dst.spacegroup_number = src.spacegroup_number
    except Exception:
        pass


def _gemmi_niggli(structure: gemmi.SmallStructure) -> gemmi.SmallStructure:
    orig_cell = structure.cell
    centring = _lattice_centring(structure)

    # gemmi 0.7: GruberVector(cell, centring_str) — no SpaceGroup / set_spacegroup needed
    gv = gemmi.GruberVector(orig_cell, centring, track_change_of_basis=True)
    gv.niggli_reduce()
    reduced_cell = gv.get_cell()

    out = gemmi.SmallStructure()
    _copy_meta(structure, out)
    out.cell = reduced_cell

    for site in structure.sites:
        ns = _copy_site(site)
        x, y, z = _site_frac(site)
        xyz = orig_cell.orthogonalize(gemmi.Fractional(x, y, z))
        ns.fract = reduced_cell.fractionalize(xyz)
        out.add_site(ns)
    return out


def _canonical_gemmi(structure: gemmi.SmallStructure) -> gemmi.SmallStructure:
    cell = structure.cell
    out = gemmi.SmallStructure()
    _copy_meta(structure, out)
    out.cell = gemmi.UnitCell(
        cell.a, cell.b, cell.c, cell.alpha, cell.beta, cell.gamma
    )
    for site in structure.sites:
        out.add_site(_copy_site(site))
    return out


def build_crystal_gemmi(crystal_str: str, niggli: bool = True, primitive: bool = False):
    """Our GEMMI build_crystal (primitive not implemented; configs use false)."""
    if primitive:
        raise NotImplementedError("GEMMI primitive=True not implemented in this compare script")

    cif_text = preprocess_cif_for_gemmi(crystal_str)
    doc = gemmi.cif.read_string(cif_text)
    if len(doc) == 0:
        raise ValueError("No data blocks in CIF string")
    try:
        block = doc.sole_block()
    except Exception:
        block = doc[0]

    structure = gemmi.make_small_structure_from_block(block)
    if len(structure.sites) == 0:
        raise ValueError("GEMMI read 0 sites from CIF string")

    if niggli:
        structure = _gemmi_niggli(structure)
    return _canonical_gemmi(structure)


def gemmi_to_arrays(structure: gemmi.SmallStructure):
    cell = structure.cell
    lengths = np.array([cell.a, cell.b, cell.c], dtype=float)
    angles = np.array([cell.alpha, cell.beta, cell.gamma], dtype=float)
    frac, Z = [], []
    for s in structure.sites:
        x, y, z = _site_frac(s)
        frac.append([x, y, z])
        Z.append(int(s.element.atomic_number))
    return lengths, angles, np.asarray(frac, dtype=float), np.asarray(Z, dtype=int)


def gemmi_to_ase(structure: gemmi.SmallStructure) -> Atoms:
    lengths, angles, frac, Z = gemmi_to_arrays(structure)
    cell = cellpar_to_cell(
        [float(lengths[0]), float(lengths[1]), float(lengths[2]),
         float(angles[0]), float(angles[1]), float(angles[2])]
    )
    return Atoms(
        numbers=Z,
        scaled_positions=frac,
        cell=cell,
        pbc=True,
    )


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------


def wrap01(frac: np.ndarray) -> np.ndarray:
    return np.mod(frac, 1.0)


def sort_sites(frac: np.ndarray, Z: np.ndarray):
    f = wrap01(frac)
    order = np.lexsort((f[:, 2], f[:, 1], f[:, 0], Z))
    return f[order], Z[order]


def pbc_frac_dist(f1: np.ndarray, f2: np.ndarray) -> np.ndarray:
    d = np.abs(f1 - f2)
    return np.minimum(d, 1.0 - d)


def compare_one(
    cif: str,
    material_id: str = "",
    niggli: bool = True,
    primitive: bool = False,
    atol_cell: float = 1e-4,
    atol_frac: float = 1e-4,
    atol_cart: float = 1e-3,
) -> Dict[str, Any]:
    g = build_crystal_gemmi(cif, niggli=niggli, primitive=primitive)
    p = build_crystal_pymatgen(cif, niggli=niggli, primitive=primitive)

    gl, ga, gf, gZ = gemmi_to_arrays(g)
    pl, pa, pf, pZ = pymatgen_to_arrays(p)

    gf_s, gZ_s = sort_sites(gf, gZ)
    pf_s, pZ_s = sort_sites(pf, pZ)

    cell_ok = (
        np.allclose(gl, pl, atol=atol_cell, rtol=0.0)
        and np.allclose(ga, pa, atol=atol_cell, rtol=0.0)
    )
    comp_ok = np.array_equal(gZ_s, pZ_s) and (len(gZ_s) == len(pZ_s))

    if comp_ok:
        dF = pbc_frac_dist(gf_s, pf_s)
        dF_max = float(np.max(dF))
        frac_ok = dF_max < atol_frac
    else:
        dF_max = float("nan")
        frac_ok = False

    # Cartesian check: wrap fracs to [0,1) first so 0 vs 1 (same PBC image)
    # do not spuriously differ by one lattice vector (~cell length).
    atoms_g = gemmi_to_ase(g)
    atoms_p = pymatgen_to_ase(p)

    if comp_ok:
        cell_g = cellpar_to_cell(
            [float(gl[0]), float(gl[1]), float(gl[2]),
             float(ga[0]), float(ga[1]), float(ga[2])]
        )
        cell_p = cellpar_to_cell(
            [float(pl[0]), float(pl[1]), float(pl[2]),
             float(pa[0]), float(pa[1]), float(pa[2])]
        )
        cart_g_s = gf_s @ cell_g
        cart_p_s = pf_s @ cell_p
        dC_max = float(np.max(np.linalg.norm(cart_g_s - cart_p_s, axis=1)))
        cart_ok = dC_max < atol_cart
    else:
        dC_max = float("nan")
        cart_ok = False

    return {
        "material_id": material_id,
        "n_gemmi": int(len(gZ)),
        "n_pmg": int(len(pZ)),
        "cell_ok": bool(cell_ok),
        "comp_ok": bool(comp_ok),
        "frac_ok": bool(frac_ok),
        "cart_ok": bool(cart_ok),
        "dL_max": float(np.max(np.abs(gl - pl))),
        "dA_max": float(np.max(np.abs(ga - pa))),
        "dF_max": dF_max,
        "dC_max": dC_max,
        "L_gemmi": gl,
        "L_pmg": pl,
        "A_gemmi": ga,
        "A_pmg": pa,
        "symbols_gemmi": atoms_g.get_chemical_symbols(),
        "symbols_pmg": atoms_p.get_chemical_symbols(),
    }


def print_detail(row_idx: int, r: Dict[str, Any]) -> None:
    print(f"\n--- detail row {row_idx} ({r['material_id']}) ---")
    print(f"  N atoms: gemmi={r['n_gemmi']}  pymatgen={r['n_pmg']}")
    print(f"  lengths gemmi: {np.array2string(r['L_gemmi'], precision=6)}")
    print(f"  lengths pmg:   {np.array2string(r['L_pmg'], precision=6)}")
    print(f"  angles  gemmi: {np.array2string(r['A_gemmi'], precision=6)}")
    print(f"  angles  pmg:   {np.array2string(r['A_pmg'], precision=6)}")
    print(f"  dL_max={r['dL_max']:.3e}  dA_max={r['dA_max']:.3e}  "
          f"dF_max={r['dF_max']:.3e}  dC_max={r['dC_max']:.3e}")
    print(f"  flags: cell={r['cell_ok']} comp={r['comp_ok']} "
          f"frac={r['frac_ok']} cart={r['cart_ok']}")


def main():
    parser = argparse.ArgumentParser(
        description="Compare GEMMI vs pymatgen CDVAE crystal preprocessing (independent)."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help=f"CSV with cif column (default: {DEFAULT_CSV})",
    )
    parser.add_argument("--n", type=int, default=5, help="Number of structures (default: 5)")
    parser.add_argument(
        "--random",
        action="store_true",
        help="Sample n random rows instead of the first n",
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed when --random")
    parser.add_argument("--atol-cell", type=float, default=1e-4)
    parser.add_argument("--atol-frac", type=float, default=1e-4)
    parser.add_argument("--atol-cart", type=float, default=1e-3)
    parser.add_argument("--no-niggli", action="store_true", help="Disable niggli on both paths")
    args = parser.parse_args()

    csv_path = args.csv
    if not csv_path.is_file():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(csv_path)
    if "cif" not in df.columns:
        print("CSV must have a 'cif' column", file=sys.stderr)
        sys.exit(1)

    n = min(args.n, len(df))
    if args.random:
        rng = np.random.default_rng(args.seed)
        indices = rng.choice(len(df), size=n, replace=False)
    else:
        indices = np.arange(n)

    niggli = not args.no_niggli
    print("=" * 60)
    print("GEMMI (ours) vs pymatgen (original CDVAE)")
    print("=" * 60)
    print(f"csv:     {csv_path}")
    print(f"n:       {n}  ({'random' if args.random else 'first rows'})")
    print(f"niggli:  {niggli}   primitive: False")
    print(f"atol:    cell={args.atol_cell}  frac={args.atol_frac}  cart={args.atol_cart}")
    print()

    rows = []
    for i in indices:
        row = df.iloc[int(i)]
        mid = str(row.get("material_id", i))
        try:
            r = compare_one(
                row["cif"],
                material_id=mid,
                niggli=niggli,
                primitive=False,
                atol_cell=args.atol_cell,
                atol_frac=args.atol_frac,
                atol_cart=args.atol_cart,
            )
            r["row"] = int(i)
            r["error"] = ""
        except Exception as exc:
            r = {
                "row": int(i),
                "material_id": mid,
                "cell_ok": False,
                "comp_ok": False,
                "frac_ok": False,
                "cart_ok": False,
                "dL_max": np.nan,
                "dA_max": np.nan,
                "dF_max": np.nan,
                "dC_max": np.nan,
                "n_gemmi": -1,
                "n_pmg": -1,
                "error": str(exc),
                "L_gemmi": None,
                "L_pmg": None,
                "A_gemmi": None,
                "A_pmg": None,
            }
            print(f"ERROR row {i} ({mid}): {exc}")
        rows.append(r)
        status = "OK" if (
            r.get("cell_ok") and r.get("frac_ok") and r.get("cart_ok") and not r.get("error")
        ) else "DIFF"
        print(
            f"[{status}] row={r['row']:5d}  id={r['material_id']:20s}  "
            f"cell={r['cell_ok']} frac={r['frac_ok']} cart={r['cart_ok']}  "
            f"dL={r['dL_max']:.2e} dA={r['dA_max']:.2e} dF={r['dF_max']:.2e} dC={r['dC_max']:.2e}"
        )

    out = pd.DataFrame(rows)
    ok_mask = out["cell_ok"] & out["frac_ok"] & out["cart_ok"] & (out["error"] == "")
    print()
    print("--- summary ---")
    print(f"pass (cell+frac+cart): {int(ok_mask.sum())}/{len(out)}")
    print(f"cell_ok mean: {out['cell_ok'].mean():.3f}")
    print(f"frac_ok mean: {out['frac_ok'].mean():.3f}")
    print(f"cart_ok mean: {out['cart_ok'].mean():.3f}")
    print(f"comp_ok mean: {out['comp_ok'].mean():.3f}")
    if out["dL_max"].notna().any():
        print(
            f"max |dL|={out['dL_max'].max():.3e}  "
            f"max |dA|={out['dA_max'].max():.3e}  "
            f"max |dF|={out['dF_max'].max():.3e}  "
            f"max |dC|={out['dC_max'].max():.3e}"
        )

    bad = out[~ok_mask]
    if len(bad):
        first = bad.iloc[0]
        if first.get("L_gemmi") is not None:
            print_detail(int(first["row"]), first.to_dict())
    else:
        print("\nAll compared rows match within tolerances.")

    # exit code for CI / PBS
    sys.exit(0 if ok_mask.all() else 1)


if __name__ == "__main__":
    main()
