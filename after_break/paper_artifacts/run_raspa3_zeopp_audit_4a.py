#!/usr/bin/env python3
"""Sprint 4A — first-principles physics audit: Zeo++ pore geometry + RASPA3 GCMC.

Part 1 (``sprint4a_zeopp_audit.json``)
    Zeo++ ``network -ha -res -sa 1.86 1.86 2000 -vol 1.20 1.20 2000 -volpo 1.65 1.65 2000``
    plus geometric / overlap validity (ASE neighbour lists; pymatgen ``is_valid`` when
    importable) on the 524 strictly novel Flagship CIFs (one representative PORMake CIF
    per strict recipe, as in sprint 2) and the same 500 ARC-MOF reference CIFs
    (``default_rng(0)`` draw from the ARC zip).

Part 2 (``sprint4a_raspa3_gcmc.json``)
    Stratified n=36 strictly novel Flagship MOFs (12 each with y* < 0.7, 0.7 <= y* < 1.8,
    y* >= 1.8 mmol/g; drawn among Part-1 geometry-valid, CO2-accessible structures).
    RASPA3 GCMC, TraPPE CO2 / N2, framework LJ DREIDING (H B C N O F P S Cl Br I) else UFF,
    Lorentz-Berthelot, 12 A shifted cut-off, Ewald, rigid framework.  State points
    (ARC-MOF post-combustion VSA):
        ads_mix : 298 K, 1.0 bar total, CO2:N2 = 15:85  (CO2 partial pressure 0.15 bar)
        ads_co2 : 298 K, pure CO2 at 0.15 bar           (single-component reference)
        des     : 363 K, 0.1 bar total (15:85 mixture, or pure CO2 with --desorption-gas co2)
    GCMC working capacity = N_CO2(ads_mix) - N_CO2(des) [mmol/g], compared against the query
    target y* and the fold-disjoint OOF {3,4} prediction (bridge ``pre_y_hat``).
    Framework charges (offline): RASPA3 built-in charge equilibration (EQeq family) ->
    ``eqeq`` binary if on PATH -> electronegativity equalisation (EEM, chi=(IP+EA)/2,
    J=IP-EA from pymatgen element data) -> uncharged framework; the method used is recorded.

Read-only w.r.t. Flagship checkpoints and assemble_bridge_* folders.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
BRIDGE_DEFAULT = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
ARC_CACHE_DEFAULT = HERE / "icml_baselines" / "_arc_cif_cache"
sys.path.insert(0, str(HERE))

from run_icml_baselines import canon_str, split_recipe  # noqa: E402

ZEO_ARGS = ["-ha", "-res", "{s}.res", "-sa", "1.86", "1.86", "2000", "{s}.sa",
            "-vol", "1.20", "1.20", "2000", "{s}.vol", "-volpo", "1.65", "1.65", "2000", "{s}.volpo"]
CO2_KINETIC_DIAMETER = 3.3
STRATA = [("low", 0.0, 0.7), ("mid", 0.7, 1.8), ("high", 1.8, math.inf)]
KCAL_TO_K = 503.2195
SIXTH_ROOT_2 = 2.0 ** (1.0 / 6.0)

# (x_i or R0 [A], D [kcal/mol]); sigma = x / 2^(1/6), epsilon/k_B = D * 503.22 K.
DREIDING = {
    "H": (3.195, 0.0152), "B": (4.020, 0.0950), "C": (3.8983, 0.0951), "N": (3.6621, 0.0774),
    "O": (3.4046, 0.0957), "F": (3.4720, 0.0725), "P": (4.2950, 0.3200), "S": (4.0300, 0.3440),
    "Cl": (3.9503, 0.2833), "Br": (3.9500, 0.3200), "I": (4.1500, 0.5000),
}
UFF = {
    "H": (2.886, 0.044), "He": (2.362, 0.056), "Li": (2.451, 0.025), "Be": (2.745, 0.085),
    "B": (4.083, 0.180), "C": (3.851, 0.105), "N": (3.660, 0.069), "O": (3.500, 0.060),
    "F": (3.364, 0.050), "Na": (2.983, 0.030), "Mg": (3.021, 0.111), "Al": (4.499, 0.505),
    "Si": (4.295, 0.402), "P": (4.147, 0.305), "S": (4.035, 0.274), "Cl": (3.947, 0.227),
    "K": (3.812, 0.035), "Ca": (3.399, 0.238), "Sc": (3.295, 0.019), "Ti": (3.175, 0.017),
    "V": (3.144, 0.016), "Cr": (3.023, 0.015), "Mn": (2.961, 0.013), "Fe": (2.912, 0.013),
    "Co": (2.872, 0.014), "Ni": (2.834, 0.015), "Cu": (3.495, 0.005), "Zn": (2.763, 0.124),
    "Ga": (4.383, 0.415), "Ge": (4.280, 0.379), "As": (4.230, 0.309), "Se": (4.205, 0.291),
    "Br": (4.189, 0.251), "Rb": (4.114, 0.040), "Sr": (3.641, 0.235), "Y": (3.345, 0.072),
    "Zr": (3.124, 0.069), "Nb": (3.165, 0.059), "Mo": (3.052, 0.056), "Ru": (2.963, 0.056),
    "Rh": (2.929, 0.053), "Pd": (2.899, 0.048), "Ag": (3.148, 0.036), "Cd": (2.848, 0.228),
    "In": (4.463, 0.599), "Sn": (4.392, 0.567), "Sb": (4.420, 0.449), "Te": (4.470, 0.398),
    "I": (4.500, 0.339), "Cs": (4.517, 0.045), "Ba": (3.703, 0.364), "La": (3.522, 0.017),
    "Ce": (3.556, 0.013), "Pr": (3.606, 0.010), "Nd": (3.575, 0.010), "Sm": (3.520, 0.008),
    "Eu": (3.493, 0.008), "Gd": (3.368, 0.009), "Tb": (3.451, 0.007), "Dy": (3.428, 0.007),
    "Ho": (3.409, 0.007), "Er": (3.391, 0.007), "Tm": (3.374, 0.006), "Yb": (3.355, 0.228),
    "Lu": (3.640, 0.041), "Hf": (3.141, 0.072), "Ta": (3.170, 0.081), "W": (3.069, 0.067),
    "Re": (2.954, 0.066), "Os": (3.120, 0.037), "Ir": (2.840, 0.073), "Pt": (2.754, 0.080),
    "Au": (3.293, 0.039), "Hg": (2.705, 0.385), "Tl": (4.347, 0.680), "Pb": (4.297, 0.663),
    "Bi": (4.370, 0.518), "U": (3.395, 0.022),
}
# TraPPE (Potoff & Siepmann, AIChE J. 2001): epsilon/k_B [K], sigma [A], charge [e].
ADSORBATE_ATOMS = [
    ("C_co2", "C", 12.0107, 0.70, "lennard-jones", [27.0, 2.80]),
    ("O_co2", "O", 15.9994, -0.35, "lennard-jones", [79.0, 3.05]),
    ("N_n2", "N", 14.0067, -0.482, "lennard-jones", [36.0, 3.31]),
    ("N_com", "N", 0.0, 0.964, "none", [0.0, 1.0]),
]
CO2_JSON = {"CriticalTemperature": 304.1282, "CriticalPressure": 7377300.0, "AcentricFactor": 0.22394,
            "pseudoAtoms": [["O_co2", [0.0, 0.0, 1.16]], ["C_co2", [0.0, 0.0, 0.0]], ["O_co2", [0.0, 0.0, -1.16]]]}
N2_JSON = {"CriticalTemperature": 126.192, "CriticalPressure": 3395800.0, "AcentricFactor": 0.0372,
           "pseudoAtoms": [["N_n2", [0.0, 0.0, 0.55]], ["N_com", [0.0, 0.0, 0.0]], ["N_n2", [0.0, 0.0, -0.55]]]}


# ---------------------------------------------------------------------------
# Inputs (identical selection to generate_sprint2_diagnostics.py)
# ---------------------------------------------------------------------------


def load_flagship_representatives(bridge: Path) -> pd.DataFrame:
    e2e = pd.read_csv(bridge / "e2e_eval.csv")
    nov = pd.read_csv(bridge / "full_arc_novelty_recipes.csv")
    strict = set(nov.loc[nov["in_full_arc_strict"] == False, "recipe_canonical"].astype(str))  # noqa: E712
    rows = []
    for _, r in e2e.iterrows():
        sp = split_recipe(str(r.get("pred_mofid", "")))
        if not sp:
            continue
        ck = canon_str(*sp)
        if ck in strict:
            rows.append({"query_id": str(r["query_id"]), "y_star": float(r["y_star"]),
                         "oof_y_hat": float(r["pre_y_hat"]), "recipe_canonical": ck})
    df = pd.DataFrame(rows).drop_duplicates("recipe_canonical").reset_index(drop=True)
    df["cif"] = [str(bridge / "pormake_cifs" / f"{q}.cif") for q in df["query_id"]]
    df = df[[Path(c).is_file() for c in df["cif"]]].reset_index(drop=True)
    df["group"] = "flagship_strict_novel"
    df["struct_id"] = df["query_id"]
    return df


def load_arc_references(n: int, arc_zip: Path | None, cache_dir: Path) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if arc_zip is not None and arc_zip.is_file():
        with zipfile.ZipFile(arc_zip) as zf:
            names = [nm for nm in zf.namelist() if nm.lower().endswith(".cif")]
            pick = np.random.default_rng(0).choice(names, size=min(n, len(names)), replace=False)
            for i, name in enumerate(pick):
                dst = cache_dir / f"arc_{i:04d}.cif"
                if not dst.is_file():
                    dst.write_bytes(zf.read(name))
                paths.append(dst)
    else:
        paths = sorted(cache_dir.glob("arc_*.cif"))[:n]
    return pd.DataFrame({"struct_id": [p.stem for p in paths], "cif": [str(p) for p in paths],
                         "group": "arc_reference"})


# ---------------------------------------------------------------------------
# Structure I/O and geometric validity
# ---------------------------------------------------------------------------


def read_atoms(cif: str):
    from ase.io import read

    return read(cif)


def write_p1_cif(atoms, path: Path, name: str, charges: np.ndarray | None = None) -> None:
    a, b, c, al, be, ga = atoms.cell.cellpar()
    frac = atoms.get_scaled_positions(wrap=True)
    sym = atoms.get_chemical_symbols()
    lines = [f"data_{name}", f"_cell_length_a {a:.6f}", f"_cell_length_b {b:.6f}", f"_cell_length_c {c:.6f}",
             f"_cell_angle_alpha {al:.6f}", f"_cell_angle_beta {be:.6f}", f"_cell_angle_gamma {ga:.6f}",
             "_symmetry_space_group_name_H-M 'P 1'", "_symmetry_Int_Tables_number 1", "loop_",
             "_symmetry_equiv_pos_as_xyz", " 'x,y,z'", "loop_", "_atom_site_label", "_atom_site_type_symbol",
             "_atom_site_fract_x", "_atom_site_fract_y", "_atom_site_fract_z"]
    if charges is not None:
        lines.append("_atom_site_charge")
    for k, (s, f) in enumerate(zip(sym, frac)):
        row = f"{s} {s} {f[0]:.6f} {f[1]:.6f} {f[2]:.6f}"
        if charges is not None:
            row += f" {charges[k]:.6f}"
        lines.append(row)
    path.write_text("\n".join(lines) + "\n")


def geometry_checks(atoms, cif: str) -> dict[str, Any]:
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list

    out: dict[str, Any] = {"n_atoms": int(len(atoms))}
    vol = float(atoms.get_volume())
    out["density_g_cm3"] = float(atoms.get_masses().sum() / vol * 1.66053907) if vol > 0 else float("nan")
    i, j, d = neighbor_list("ijd", atoms, 3.0)
    Z = atoms.numbers
    rsum = covalent_radii[Z[i]] + covalent_radii[Z[j]]
    bonded = d < 1.25 * rsum
    deg = np.bincount(i[bonded], minlength=len(atoms))
    is_h = Z == 1
    out["min_interatomic_A"] = float(d.min()) if d.size else float("inf")
    out["n_overlap_pairs"] = int((d < 0.6 * rsum).sum() // 2)
    out["n_isolated_atoms"] = int((deg == 0).sum())
    out["n_overbonded_H"] = int((deg[is_h] > 1).sum())
    out["geom_valid"] = bool(out["n_overlap_pairs"] == 0 and out["n_isolated_atoms"] == 0
                             and out["min_interatomic_A"] >= 0.75)
    try:
        from pymatgen.core import Structure

        s = Structure.from_file(cif)
        out["pymatgen_is_valid_0p5"] = bool(s.is_valid(tol=0.5))
        out["pymatgen_parsed"] = True
    except ImportError:
        out["pymatgen_parsed"] = None
    except Exception as e:
        out["pymatgen_parsed"] = False
        out["pymatgen_error"] = f"{type(e).__name__}: {e}"[:200]
    return out


# ---------------------------------------------------------------------------
# Part 1 — Zeo++
# ---------------------------------------------------------------------------


def _parse_zeo_kv(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    if not path.is_file():
        return out
    for line in path.read_text(errors="replace").splitlines():
        toks = line.split()
        for k, t in enumerate(toks[:-1]):
            if t.endswith(":"):
                try:
                    out.setdefault(t[:-1], float(toks[k + 1]))
                except ValueError:
                    pass
    return out


def _run_network(cif: Path, stem: str, wd: Path, timeout: int) -> tuple[int, str]:
    cmd = ["network"] + [a.format(s=stem) for a in ZEO_ARGS] + [cif.name]
    try:
        p = subprocess.run(cmd, cwd=wd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stderr or p.stdout)[-400:]
    except subprocess.TimeoutExpired:
        return -9, "timeout"


def zeo_one(rec: dict, timeout: int) -> dict[str, Any]:
    out = dict(rec)
    t0 = time.time()
    try:
        atoms = read_atoms(rec["cif"])
        out.update(geometry_checks(atoms, rec["cif"]))
    except Exception as e:
        out.update({"parse_ok": False, "error": f"{type(e).__name__}: {e}"[:300], "zeo_ok": False})
        return out
    out["parse_ok"] = True
    with tempfile.TemporaryDirectory(prefix="zeo_") as td:
        wd = Path(td)
        stem = "s"
        src = wd / f"{stem}.cif"
        shutil.copy(rec["cif"], src)
        rc, msg = _run_network(src, stem, wd, timeout)
        mode = "original"
        if rc != 0 or not (wd / f"{stem}.res").is_file():
            write_p1_cif(atoms, src, stem)
            rc, msg = _run_network(src, stem, wd, timeout)
            mode = "p1_rewrite"
        res = (wd / f"{stem}.res").read_text().split() if (wd / f"{stem}.res").is_file() else []
        if rc == 0 and len(res) >= 4:
            out.update({"Di_A": float(res[1]), "Df_A": float(res[2]), "Dif_A": float(res[3])})
            sa, vol, volpo = (_parse_zeo_kv(wd / f"{stem}.{x}") for x in ("sa", "vol", "volpo"))
            out.update({
                "ASA_m2_g": sa.get("ASA_m^2/g"), "ASA_m2_cm3": sa.get("ASA_m^2/cm^3"),
                "NASA_m2_g": sa.get("NASA_m^2/g"), "n_channels_sa": sa.get("Number_of_channels"),
                "AV_fraction": vol.get("AV_Volume_fraction"), "AV_cm3_g": vol.get("AV_cm^3/g"),
                "POAV_fraction": volpo.get("POAV_Volume_fraction"), "POAV_cm3_g": volpo.get("POAV_cm^3/g"),
                "PONAV_fraction": volpo.get("PONAV_Volume_fraction"),
                "zeo_density_g_cm3": sa.get("Density") or vol.get("Density"),
            })
            out["zeo_ok"] = True
        else:
            out["zeo_ok"] = False
            out["zeo_error"] = msg
        out["zeo_input"] = mode
    df = out.get("Df_A")
    out["co2_accessible"] = bool(out.get("zeo_ok") and df is not None and df >= CO2_KINETIC_DIAMETER
                                 and (out.get("POAV_fraction") or 0.0) > 0.0)
    out["sec"] = time.time() - t0
    return out


def _qstats(v: list[float]) -> dict[str, float]:
    a = np.array([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "q25": float(np.quantile(a, 0.25)), "q75": float(np.quantile(a, 0.75))}


def summarize_zeo(records: list[dict]) -> dict[str, Any]:
    from scipy.stats import mannwhitneyu

    df = pd.DataFrame(records)
    metrics = ["Di_A", "Df_A", "Dif_A", "ASA_m2_g", "AV_fraction", "POAV_fraction", "POAV_cm3_g",
               "density_g_cm3", "min_interatomic_A"]
    out: dict[str, Any] = {}
    for g, sub in df.groupby("group"):
        n = len(sub)
        blk = {
            "n": n,
            "parse_ok_pct": 100.0 * sub["parse_ok"].fillna(False).astype(bool).mean(),
            "zeo_ok_pct": 100.0 * sub["zeo_ok"].fillna(False).astype(bool).mean(),
            "geom_valid_pct": 100.0 * sub.get("geom_valid", pd.Series(False, index=sub.index)).fillna(False).astype(bool).mean(),
            "co2_accessible_pct": 100.0 * sub["co2_accessible"].fillna(False).astype(bool).mean(),
        }
        if "pymatgen_is_valid_0p5" in sub:
            pv = sub["pymatgen_is_valid_0p5"].dropna()
            blk["pymatgen_is_valid_pct"] = 100.0 * pv.astype(bool).mean() if len(pv) else None
        for m in metrics:
            if m in sub:
                blk[m] = _qstats(pd.to_numeric(sub[m], errors="coerce").tolist())
        out[g] = blk
    groups = sorted(df["group"].unique())
    if len(groups) == 2:
        a, b = (df[df["group"] == g] for g in groups)
        tests = {}
        for m in metrics:
            if m in df:
                x = pd.to_numeric(a[m], errors="coerce").dropna()
                y = pd.to_numeric(b[m], errors="coerce").dropna()
                if len(x) > 3 and len(y) > 3:
                    u, p = mannwhitneyu(x, y, alternative="two-sided")
                    tests[m] = {"U": float(u), "p": float(p), "groups": groups}
        out["mann_whitney"] = tests
    return out


# ---------------------------------------------------------------------------
# Part 2 — RASPA3 GCMC
# ---------------------------------------------------------------------------


def lj_params(el: str) -> tuple[list[float], str]:
    if el in DREIDING:
        x, d = DREIDING[el]
        src = "DREIDING (Mayo et al. 1990)"
    elif el in UFF:
        x, d = UFF[el]
        src = "UFF (Rappe et al. 1992)"
    else:
        raise KeyError(f"no LJ parameters for element {el}")
    return [round(d * KCAL_TO_K, 4), round(x / SIXTH_ROOT_2, 5)], src


def force_field_json(elements: list[str], cutoff: float) -> dict:
    from ase.data import atomic_masses, atomic_numbers

    pa, si = [], []
    for el in elements:
        pa.append({"name": el, "framework": True, "print_to_output": True, "element": el, "print_as": el,
                   "mass": float(atomic_masses[atomic_numbers[el]]), "charge": 0.0})
        p, src = lj_params(el)
        si.append({"name": el, "type": "lennard-jones", "parameters": p, "source": src})
    for name, el, mass, q, typ, par in ADSORBATE_ATOMS:
        pa.append({"name": name, "framework": False, "print_to_output": name != "N_com", "element": el,
                   "print_as": el if name != "N_com" else "-", "mass": mass, "charge": q})
        si.append({"name": name, "type": typ, "parameters": par, "source": "TraPPE (Potoff & Siepmann 2001)"})
    return {"MixingRule": "Lorentz-Berthelot", "TruncationMethod": "shifted", "TailCorrections": False,
            "CutOffVDW": cutoff, "PseudoAtoms": pa, "SelfInteractions": si}


def unit_cells_for_cutoff(atoms, cutoff: float) -> list[int]:
    cell = np.array(atoms.cell)
    vol = abs(np.linalg.det(cell))
    widths = [vol / np.linalg.norm(np.cross(cell[(k + 1) % 3], cell[(k + 2) % 3])) for k in range(3)]
    return [max(1, int(math.ceil(2.0 * cutoff / w))) for w in widths]


def state_points(desorption_gas: str) -> dict[str, dict]:
    mix = [("CO2", 0.15), ("N2", 0.85)]
    return {
        "ads_mix": {"T": 298.0, "P_Pa": 1.0e5, "components": mix},
        "ads_co2": {"T": 298.0, "P_Pa": 0.15e5, "components": [("CO2", 1.0)]},
        "des": {"T": 363.0, "P_Pa": 0.1e5, "components": mix if desorption_gas == "mixture" else [("CO2", 1.0)]},
    }


def simulation_json(name: str, ncells: list[int], st: dict, charge_mode: str, cycles: tuple[int, int, int]) -> dict:
    n_init, n_prod, every = cycles
    comps = st["components"]
    multi = len(comps) > 1
    clist = []
    for k, (nm, frac) in enumerate(comps):
        c = {"Name": nm, "TranslationProbability": 0.5, "ReinsertionProbability": 0.5, "SwapProbability": 1.0,
             "CreateNumberOfMolecules": 0}
        if nm == "CO2" or nm == "N2":
            c["RotationProbability"] = 0.5
        if multi:
            c["MolFraction"] = frac
            c["IdentityChangeProbability"] = 1.0
            c["IdentityChanges"] = [j for j in range(len(comps)) if j != k]
        clist.append(c)
    system = {"Type": "Framework", "Name": name, "NumberOfUnitCells": ncells,
              "ExternalTemperature": st["T"], "ExternalPressure": st["P_Pa"]}
    if charge_mode == "none":
        system["ChargeMethod"] = "None"
    else:
        system["ChargeMethod"] = "Ewald"
        system["UseChargesFrom"] = "ChargeEquilibration" if charge_mode == "raspa_qeq" else "CIF_File"
    return {"SimulationType": "MonteCarlo", "NumberOfProductionCycles": n_prod,
            "NumberOfInitializationCycles": n_init, "PrintEvery": every,
            "Systems": [system], "Components": clist}


_LOAD_RE = re.compile(r"Abs\. loading average\s+([-+0-9.eE]+)\s+\+/-\s+([-+0-9.eE]+)\s+\[mol/kg-framework\]")
_COMP_RE = re.compile(r"Component\s+(\d+)\s*[\[(]([^\])]+)[\])]")


def parse_raspa_loadings(wd: Path, comp_names: list[str]) -> dict[str, tuple[float, float]]:
    """Absolute loadings [mol/kg] per component from RASPA3 output/output_*.txt."""
    out: dict[str, tuple[float, float]] = {}
    files = sorted((wd / "output").glob("output_*.txt"))
    for f in files:
        cur = None
        unlabeled: list[tuple[float, float]] = []
        for line in f.read_text(errors="replace").splitlines():
            m = _COMP_RE.search(line)
            if m:
                cur = m.group(2).strip()
                continue
            m = _LOAD_RE.search(line)
            if m:
                val = (float(m.group(1)), float(m.group(2)))
                if cur in comp_names:
                    out.setdefault(cur, val)
                else:
                    unlabeled.append(val)
        if not out and unlabeled:
            for nm, val in zip(comp_names, unlabeled):
                out[nm] = val
        if out:
            break
    return out


def _raspa_dir() -> str | None:
    exe = shutil.which("raspa3")
    if not exe:
        return None
    share = Path(exe).resolve().parent.parent / "share" / "raspa3"
    return str(share) if share.is_dir() else None


def _eqeq_charges(cif: Path, n_atoms: int, timeout: int) -> np.ndarray | None:
    exe = shutil.which("eqeq") or shutil.which("EQeq")
    if not exe:
        return None
    try:
        subprocess.run([exe, cif.name], cwd=cif.parent, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None
    for out in sorted(cif.parent.glob(f"{cif.name}*EQeq*.cif")) + sorted(cif.parent.glob(f"{cif.stem}*EQeq*.cif")):
        q = _cif_charges(out)
        if q is not None and len(q) == n_atoms:
            return q
    return None


def _cif_charges(path: Path) -> np.ndarray | None:
    lines = path.read_text(errors="replace").splitlines()
    for k, ln in enumerate(lines):
        if ln.strip() == "loop_":
            hdr = []
            j = k + 1
            while j < len(lines) and lines[j].strip().startswith("_"):
                hdr.append(lines[j].strip())
                j += 1
            if "_atom_site_charge" in hdr:
                ci = hdr.index("_atom_site_charge")
                q = []
                while j < len(lines) and lines[j].strip() and not lines[j].strip().startswith(("_", "loop_")):
                    toks = lines[j].split()
                    if len(toks) == len(hdr):
                        q.append(float(toks[ci]))
                    j += 1
                return np.array(q, dtype=float)
    return None


def eem_charges(atoms, max_atoms: int = 6000) -> np.ndarray | None:
    """Electronegativity equalisation with minimum-image shielded Coulomb (fallback only)."""
    try:
        from pymatgen.core import Element
    except ImportError:
        return None
    n = len(atoms)
    if n > max_atoms:
        return None
    chi, J = np.zeros(n), np.zeros(n)
    for k, s in enumerate(atoms.get_chemical_symbols()):
        e = Element(s)
        ip = float(e.ionization_energies[0]) if e.ionization_energies else None
        ea = float(e.electron_affinity) if e.electron_affinity is not None else 0.0
        if ip is None:
            return None
        chi[k], J[k] = 0.5 * (ip + ea), max(ip - ea, 1.0)
    frac = atoms.get_scaled_positions(wrap=True)
    df = frac[:, None, :] - frac[None, :, :]
    df -= np.round(df)
    r = np.linalg.norm(df @ np.array(atoms.cell), axis=-1)
    k_e = 14.3996
    shield = 0.5 * k_e * (1.0 / J[:, None] + 1.0 / J[None, :])
    A = k_e / np.sqrt(r ** 2 + shield ** 2)
    np.fill_diagonal(A, J)
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[:n, n], M[n, :n] = A, -1.0, 1.0
    rhs = np.concatenate([-chi, [0.0]])
    try:
        q = np.linalg.solve(M, rhs)[:n]
    except np.linalg.LinAlgError:
        return None
    return np.clip(q, -3.0, 3.0) if np.all(np.isfinite(q)) else None


def gcmc_task(task: dict) -> dict[str, Any]:
    """One (MOF, state point) GCMC run; walks the charge fallback chain until RASPA3 succeeds."""
    t0 = time.time()
    out = {k: task[k] for k in ("struct_id", "state", "stratum", "y_star", "oof_y_hat", "recipe_canonical")}
    wd = Path(task["work_dir"]) / f"{task['struct_id']}__{task['state']}"
    if wd.exists():
        shutil.rmtree(wd)
    wd.mkdir(parents=True)
    try:
        atoms = read_atoms(task["cif"])
    except Exception as e:
        out.update({"ok": False, "error": f"read: {type(e).__name__}: {e}"[:300]})
        return out
    elements = sorted(set(atoms.get_chemical_symbols()))
    try:
        ff = force_field_json(elements, task["cutoff"])
    except KeyError as e:
        out.update({"ok": False, "error": str(e)})
        return out
    (wd / "force_field.json").write_text(json.dumps(ff, indent=1))
    (wd / "CO2.json").write_text(json.dumps(CO2_JSON, indent=1))
    (wd / "N2.json").write_text(json.dumps(N2_JSON, indent=1))
    ncells = unit_cells_for_cutoff(atoms, task["cutoff"])
    name = "framework"
    st = task["state_def"]
    comp_names = [c for c, _ in st["components"]]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    rd = _raspa_dir()
    if rd:
        env["RASPA_DIR"] = rd
    attempts = []
    for mode in task["charge_chain"]:
        charges = None
        if mode == "eqeq":
            write_p1_cif(atoms, wd / f"{name}.cif", name)
            charges = _eqeq_charges(wd / f"{name}.cif", len(atoms), 600)
            if charges is None:
                attempts.append({"mode": mode, "skip": "eqeq unavailable/failed"})
                continue
        elif mode == "eem":
            charges = eem_charges(atoms)
            if charges is None:
                attempts.append({"mode": mode, "skip": "eem unavailable/failed"})
                continue
        write_p1_cif(atoms, wd / f"{name}.cif", name, charges)
        sim = simulation_json(name, ncells, st, mode if mode in ("raspa_qeq", "none") else "cif", task["cycles"])
        (wd / "simulation.json").write_text(json.dumps(sim, indent=1))
        shutil.rmtree(wd / "output", ignore_errors=True)
        remaining = max(60, int(task["deadline"] - time.time()))
        try:
            p = subprocess.run(["raspa3"], cwd=wd, env=env, capture_output=True, text=True,
                               timeout=min(task["timeout"], remaining))
            rc, tail = p.returncode, (p.stderr or p.stdout)[-600:]
        except subprocess.TimeoutExpired:
            rc, tail = -9, "timeout"
        loads = parse_raspa_loadings(wd, comp_names) if rc == 0 else {}
        attempts.append({"mode": mode, "rc": rc, "parsed": sorted(loads), "tail": tail if not loads else ""})
        if loads and all(c in loads for c in comp_names):
            out.update({"ok": True, "charge_mode": mode, "n_unit_cells": ncells, "n_atoms": len(atoms),
                        "T_K": st["T"], "P_Pa": st["P_Pa"],
                        "loadings_mol_kg": {c: loads[c][0] for c in comp_names},
                        "loadings_err_mol_kg": {c: loads[c][1] for c in comp_names}})
            if charges is not None:
                out["charge_abs_mean"] = float(np.abs(charges).mean())
            break
        if rc == -9:
            break
    else:
        out["ok"] = False
    out.setdefault("ok", False)
    out["attempts"] = attempts
    out["sec"] = time.time() - t0
    if task.get("keep_files") is False and out["ok"]:
        for f in wd.glob("output/*"):
            if f.suffix not in (".txt", ".json"):
                f.unlink(missing_ok=True)
    return out


def pick_strata(rep: pd.DataFrame, zeo: dict[str, dict] | None, per_stratum: int, seed: int) -> pd.DataFrame:
    df = rep.copy()
    df["eligible"] = True
    if zeo:
        df["eligible"] = [bool(zeo.get(s, {}).get("geom_valid") and zeo.get(s, {}).get("co2_accessible"))
                          for s in df["struct_id"]]
    rng = np.random.default_rng(seed)
    picks = []
    for lab, lo, hi in STRATA:
        pool = df[(df["y_star"] >= lo) & (df["y_star"] < hi) & df["eligible"]]
        if len(pool) < per_stratum:
            pool = df[(df["y_star"] >= lo) & (df["y_star"] < hi)]
        idx = rng.choice(len(pool), size=min(per_stratum, len(pool)), replace=False)
        sub = pool.iloc[np.sort(idx)].copy()
        sub["stratum"] = lab
        picks.append(sub)
    return pd.concat(picks, ignore_index=True)


def _corr(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    from scipy.stats import pearsonr, spearmanr

    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return {"n": int(len(x))}
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return {"n": int(len(x)), "pearson_r": float(pr), "pearson_p": float(pp), "spearman_rho": float(sr),
            "spearman_p": float(sp), "mae": float(np.mean(np.abs(x - y))), "bias": float(np.mean(x - y))}


def summarize_gcmc(task_rows: list[dict], desorption_gas: str) -> dict[str, Any]:
    by = {}
    for r in task_rows:
        by.setdefault(r["struct_id"], {})[r["state"]] = r
    mofs = []
    for sid, st in by.items():
        base = next(iter(st.values()))
        rec = {k: base[k] for k in ("struct_id", "stratum", "y_star", "oof_y_hat", "recipe_canonical")}
        ads, des, pure = st.get("ads_mix", {}), st.get("des", {}), st.get("ads_co2", {})
        if ads.get("ok") and des.get("ok"):
            n_ads = ads["loadings_mol_kg"]["CO2"]
            n_des = des["loadings_mol_kg"]["CO2"]
            rec.update({"N_ads_CO2": n_ads, "N_des_CO2": n_des, "wc_gcmc": n_ads - n_des,
                        "wc_gcmc_err": math.hypot(ads["loadings_err_mol_kg"]["CO2"], des["loadings_err_mol_kg"]["CO2"])})
            n2 = ads["loadings_mol_kg"].get("N2")
            if n2 and n2 > 0:
                rec["selectivity_CO2_N2"] = (n_ads / n2) / (0.15 / 0.85)
        if pure.get("ok") and des.get("ok"):
            rec["wc_gcmc_pure_ads"] = pure["loadings_mol_kg"]["CO2"] - des["loadings_mol_kg"]["CO2"]
        rec["charge_modes"] = sorted({v.get("charge_mode") for v in st.values() if v.get("ok")})
        rec["states_ok"] = sorted(k for k, v in st.items() if v.get("ok"))
        mofs.append(rec)
    df = pd.DataFrame(mofs)
    out: dict[str, Any] = {"n_mofs": len(df), "per_mof": mofs, "desorption_gas": desorption_gas}
    if "wc_gcmc" in df:
        ok = df.dropna(subset=["wc_gcmc"])
        wc, ys, yh = (ok[c].to_numpy(float) for c in ("wc_gcmc", "y_star", "oof_y_hat"))
        out["n_with_wc"] = int(len(ok))
        out["wc_vs_y_star"] = _corr(wc, ys)
        out["wc_vs_oof_y_hat"] = _corr(wc, yh)
        out["oof_y_hat_vs_y_star"] = _corr(yh, ys)
        out["per_stratum"] = {
            lab: {"n": int(len(g)), "wc_gcmc_mean": float(g["wc_gcmc"].mean()), "wc_gcmc_median": float(g["wc_gcmc"].median()),
                  "y_star_mean": float(g["y_star"].mean()), "oof_y_hat_mean": float(g["oof_y_hat"].mean()),
                  "wc_positive_pct": 100.0 * float((g["wc_gcmc"] > 0).mean())}
            for lab, g in ok.groupby("stratum")
        }
        order = {lab: k for k, (lab, _, _) in enumerate(STRATA)}
        means = [out["per_stratum"][s]["wc_gcmc_mean"] for s in sorted(out["per_stratum"], key=order.get)]
        out["stratum_means_monotone"] = bool(all(a < b for a, b in zip(means, means[1:])))
    return out


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def run_pool(fn, items: list, workers: int, sink: Path, deadline: float, label: str) -> list[dict]:
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as ex, open(sink, "a") as fh:
        pending = {ex.submit(fn, it): it for it in items}
        n_done = 0
        while pending:
            left = deadline - time.time()
            if left <= 0:
                print(f"[{label}] deadline reached; {len(pending)} unfinished", flush=True)
                for f in pending:
                    f.cancel()
                break
            done, _ = wait(pending, timeout=min(left, 300), return_when=FIRST_COMPLETED)
            for f in done:
                pending.pop(f)
                try:
                    r = f.result()
                except Exception as e:
                    r = {"ok": False, "error": f"worker: {type(e).__name__}: {e}"[:300]}
                rows.append(r)
                fh.write(json.dumps(r, default=float) + "\n")
                fh.flush()
                n_done += 1
                if n_done % 25 == 0 or not pending:
                    print(f"[{label}] {n_done}/{len(items)}", flush=True)
        ex.shutdown(wait=False, cancel_futures=True)
    return rows


def _zeo_task(args: tuple[dict, int]) -> dict:
    return zeo_one(*args)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["1", "2", "all"], default="all")
    ap.add_argument("--bridge-dir", type=Path, default=BRIDGE_DEFAULT)
    ap.add_argument("--arc-zip", type=Path, default=Path(os.environ["ABL30_ARC_ZIP"]) if os.environ.get("ABL30_ARC_ZIP") else None)
    ap.add_argument("--arc-cache", type=Path, default=ARC_CACHE_DEFAULT)
    ap.add_argument("--n-arc", type=int, default=500)
    ap.add_argument("--work-dir", type=Path, default=HERE / "sprint4a_physics")
    ap.add_argument("--zeo-json", type=Path, default=HERE / "sprint4a_zeopp_audit.json")
    ap.add_argument("--gcmc-json", type=Path, default=HERE / "sprint4a_raspa3_gcmc.json")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("NCPUS", "32")))
    ap.add_argument("--zeo-timeout", type=int, default=1800)
    ap.add_argument("--per-stratum", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cutoff", type=float, default=12.0)
    ap.add_argument("--init-cycles", type=int, default=5000)
    ap.add_argument("--prod-cycles", type=int, default=10000)
    ap.add_argument("--print-every", type=int, default=1000)
    ap.add_argument("--desorption-gas", choices=["mixture", "co2"], default="mixture")
    ap.add_argument("--charge-chain", default="raspa_qeq,eqeq,eem,none")
    ap.add_argument("--task-timeout-hours", type=float, default=12.0)
    ap.add_argument("--deadline-hours", type=float, default=23.25, help="stop launching/waiting after this wall time")
    ap.add_argument("--smoke", action="store_true", help="2 Flagship + 2 ARC for Zeo++, 1 MOF x 3 states at 200/200 cycles")
    ap.add_argument("--fresh", action="store_true", help="ignore resumable task logs")
    args = ap.parse_args(argv)

    t_start = time.time()
    deadline = t_start + 3600.0 * args.deadline_hours
    args.work_dir.mkdir(parents=True, exist_ok=True)
    for tool in ("network", "raspa3"):
        print(f"[env] {tool} -> {shutil.which(tool)}", flush=True)

    rep = load_flagship_representatives(args.bridge_dir)
    arc = load_arc_references(args.n_arc, args.arc_zip, args.arc_cache)
    if args.smoke:
        rep, arc = rep.head(2).copy() if args.part != "2" else rep, arc.head(2).copy()
        args.per_stratum, args.init_cycles, args.prod_cycles, args.print_every = 1, 200, 200, 100
    print(f"[data] flagship strict-novel representatives={len(rep)} arc refs={len(arc)}", flush=True)

    zeo_by_id: dict[str, dict] = {}
    zeo_log = args.work_dir / ("zeo_records_smoke.jsonl" if args.smoke else "zeo_records.jsonl")
    if args.part in ("1", "all"):
        if shutil.which("network") is None:
            raise SystemExit("FATAL: Zeo++ 'network' not on PATH")
        prev = {} if args.fresh else {(r["group"], r["struct_id"]): r for r in _load_jsonl(zeo_log) if "group" in r}
        items = []
        for df in (rep, arc):
            for _, r in df.iterrows():
                key = (r["group"], r["struct_id"])
                if key not in prev:
                    base = {"group": r["group"], "struct_id": r["struct_id"], "cif": r["cif"]}
                    for k in ("y_star", "oof_y_hat", "recipe_canonical"):
                        if k in r and pd.notna(r[k]):
                            base[k] = r[k]
                    items.append((base, args.zeo_timeout))
        print(f"[zeo] {len(prev)} cached, {len(items)} to run on {args.workers} workers", flush=True)
        rows = list(prev.values()) + run_pool(_zeo_task, items, args.workers, zeo_log, deadline, "zeo")
        payload = {
            "sprint": "4A-part1",
            "zeopp_command": "network " + " ".join(a.format(s="<s>") for a in ZEO_ARGS) + " <s>.cif",
            "probe_radii_A": {"sa": 1.86, "vol": 1.20, "volpo": 1.65},
            "co2_accessible_rule": f"zeo_ok and Df >= {CO2_KINETIC_DIAMETER} A and POAV_fraction > 0",
            "geom_valid_rule": "no pair < 0.6*(r_cov_i+r_cov_j), no atom without a neighbour < 1.25*(r_cov_i+r_cov_j), min distance >= 0.75 A",
            "inputs": {"flagship": "one PORMake CIF per strict-novel recipe (bridge e2e_eval + full_arc_novelty_recipes)",
                       "arc": f"{len(arc)} CIFs, default_rng(0) draw from ARC zip ({args.arc_zip})"},
            "summary": summarize_zeo(rows),
            "records": rows,
            "sec": time.time() - t_start,
        }
        args.zeo_json.write_text(json.dumps(payload, indent=1, default=float))
        print(f"[zeo] -> {args.zeo_json}", flush=True)
        zeo_by_id = {r["struct_id"]: r for r in rows if r.get("group") == "flagship_strict_novel"}
    elif args.zeo_json.is_file():
        zeo_by_id = {r["struct_id"]: r for r in json.loads(args.zeo_json.read_text())["records"]
                     if r.get("group") == "flagship_strict_novel"}

    if args.part in ("2", "all"):
        if shutil.which("raspa3") is None:
            raise SystemExit("FATAL: 'raspa3' not on PATH")
        panel = pick_strata(rep, zeo_by_id or None, args.per_stratum, args.seed)
        if args.smoke:
            panel = panel.head(1)
        states = state_points(args.desorption_gas)
        chain = [c.strip() for c in args.charge_chain.split(",") if c.strip()]
        gcmc_log = args.work_dir / ("gcmc_tasks_smoke.jsonl" if args.smoke else "gcmc_tasks.jsonl")
        prev = {} if args.fresh else {(r["struct_id"], r["state"]): r for r in _load_jsonl(gcmc_log) if r.get("ok")}
        tasks = []
        for _, r in panel.iterrows():
            for sname, sdef in states.items():
                if (r["struct_id"], sname) in prev:
                    continue
                tasks.append({
                    "struct_id": r["struct_id"], "state": sname, "state_def": sdef, "stratum": r["stratum"],
                    "y_star": float(r["y_star"]), "oof_y_hat": float(r["oof_y_hat"]),
                    "recipe_canonical": r["recipe_canonical"], "cif": r["cif"],
                    "work_dir": str(args.work_dir / "gcmc"), "cutoff": args.cutoff,
                    "cycles": (args.init_cycles, args.prod_cycles, args.print_every),
                    "charge_chain": chain, "timeout": int(3600 * args.task_timeout_hours),
                    "deadline": deadline, "keep_files": False,
                })
        # Largest frameworks first so the long tail does not land in the last wave.
        tasks.sort(key=lambda t: -int(zeo_by_id.get(t["struct_id"], {}).get("n_atoms", 0)))
        print(f"[gcmc] panel={len(panel)} MOFs x {len(states)} states; {len(prev)} cached, {len(tasks)} to run", flush=True)
        rows = list(prev.values()) + run_pool(gcmc_task, tasks, args.workers, gcmc_log, deadline, "gcmc")
        summ = summarize_gcmc([r for r in rows if "state" in r], args.desorption_gas)
        payload = {
            "sprint": "4A-part2",
            "panel": panel[["struct_id", "stratum", "y_star", "oof_y_hat", "recipe_canonical"]].to_dict("records"),
            "strata_mmol_g": {lab: [lo, hi if math.isfinite(hi) else None] for lab, lo, hi in STRATA},
            "state_points": {k: {"T_K": v["T"], "P_bar": v["P_Pa"] / 1e5, "y": dict(v["components"])} for k, v in states.items()},
            "working_capacity": "N_CO2(ads_mix) - N_CO2(des) [mol/kg = mmol/g], absolute loadings",
            "force_field": {"adsorbates": "TraPPE CO2 / N2", "framework": "DREIDING (H,B,C,N,O,F,P,S,Cl,Br,I) else UFF",
                            "mixing": "Lorentz-Berthelot", "cutoff_A": args.cutoff, "truncation": "shifted",
                            "electrostatics": "Ewald", "framework_rigid": True},
            "charge_chain": chain,
            "cycles": {"init": args.init_cycles, "prod": args.prod_cycles},
            "smoke": bool(args.smoke),
            "summary": summ,
            "tasks": rows,
            "sec": time.time() - t_start,
        }
        args.gcmc_json.write_text(json.dumps(payload, indent=1, default=float))
        print(f"[gcmc] -> {args.gcmc_json}", flush=True)
        keys = ("n_with_wc", "wc_vs_y_star", "wc_vs_oof_y_hat", "per_stratum", "stratum_means_monotone")
        print(json.dumps({k: summ.get(k) for k in keys}, indent=1, default=float), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
