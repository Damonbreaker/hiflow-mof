#!/usr/bin/env python3
"""Draw ablation-7, relaxed, CDVAE, CrystalFlow DNG, and true crystals.

One PNG per row of selection.json (the kept 1000). Every panel in every
file uses the same limits. Every panel is the true crystal's a-b face: each cell is rotated onto that
lattice, the cell center is the origin, and a 5 Å bar is the scale. CDVAE and CrystalFlow panels
are unconditional samples (index % n), not reconstructions of the query.

    python after_break/scripts/visualize_ablation7_structures.py \
        --before .../generated_property_k5_q1000_best/eval_gen.pt \
        --after  .../generated_property_k5_q1000_best_uma/eval_gen.pt \
        --cdvae  .../odac_nle150_max150/eval_gen.pt \
        --crystalflow .../eval_gen_dng_odac_nle150_best1595_10k.pt \
        --query-csv $ODAC_DATA_ROOT/test.csv \
        --output-dir after_break/ablation_7_energy_cond/structure_views
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pymatgen.core import Lattice, Structure

# CPK-like colors for the elements that show up in these cells.
_ELEMENT_COLOR = {
    1: "#f2f2f2",
    6: "#4d4d4d",
    7: "#2233ee",
    8: "#ee2222",
    9: "#33ee99",
    15: "#ee8800",
    16: "#dddd00",
    17: "#33ee33",
    29: "#c88033",
    30: "#8f8fc8",
}


def _load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _flat_gen(data: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return flat frac, types, lengths, angles, num_atoms.

    CDVAE stores ``frac_coords`` as ``[num_evals, n_atoms, 3]``. The first
    evaluation is the one used for the 1000-crystal metric file.
    """
    frac = _numpy(data["frac_coords"])
    types = _numpy(data["atom_types"])
    lengths = _numpy(data["lengths"])
    angles = _numpy(data["angles"])
    num_atoms = _numpy(data["num_atoms"])
    if frac.ndim == 3:
        frac = frac[0]
        types = types[0]
        lengths = lengths[0]
        angles = angles[0]
        num_atoms = num_atoms[0]
    counts = np.asarray(num_atoms, dtype=np.int64).reshape(-1)
    types = np.asarray(types, dtype=np.int64).reshape(-1)
    frac = np.asarray(frac, dtype=np.float64).reshape(-1, 3)
    lengths = np.asarray(lengths, dtype=np.float64).reshape(counts.shape[0], -1)[:, :3]
    angles = np.asarray(angles, dtype=np.float64).reshape(counts.shape[0], -1)[:, :3]
    if int(counts.sum()) != int(frac.shape[0]):
        raise SystemExit(
            f"atom count {int(counts.sum())} does not match coordinates {frac.shape[0]}"
        )
    return frac, types, lengths, angles, counts


def _slice(
    flat: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    index: int,
) -> Structure:
    frac, types, lengths, angles, counts = flat
    if index < 0 or index >= int(counts.shape[0]):
        raise SystemExit(f"index {index} is outside 0..{int(counts.shape[0]) - 1}")
    offset = int(counts[:index].sum())
    count = int(counts[index])
    lattice = Lattice.from_parameters(
        float(lengths[index, 0]),
        float(lengths[index, 1]),
        float(lengths[index, 2]),
        float(angles[index, 0]),
        float(angles[index, 1]),
        float(angles[index, 2]),
    )
    species = [int(z) for z in types[offset : offset + count].tolist()]
    coords = np.mod(frac[offset : offset + count], 1.0)
    return Structure(lattice, species, coords, coords_are_cartesian=False)


def _one(data: dict, index: int) -> Structure:
    return _slice(_flat_gen(data), index)


def _choose(records: list[dict], query_id: str, index: int) -> tuple[int, dict]:
    if query_id:
        matches = [i for i, row in enumerate(records) if str(row.get("query_id")) == query_id]
        if not matches:
            raise SystemExit(f"{query_id} is not in selection.json")
        return matches[0], records[matches[0]]
    if index >= 0:
        if index >= len(records):
            raise SystemExit(f"selection.json has {len(records)} rows, got --index {index}")
        return index, records[index]
    for i, row in enumerate(records):
        if row.get("status") == "matched":
            return i, row
    return 0, records[0]


def _true_structure(csv_path: Path, query_id: str) -> Structure:
    table = pd.read_csv(csv_path, usecols=["material_id", "cif"])
    table["material_id"] = table["material_id"].astype(str)
    rows = table.loc[table["material_id"] == query_id, "cif"]
    if rows.empty:
        raise SystemExit(f"{query_id} has no cif in {csv_path}")
    return Structure.from_str(str(rows.iloc[0]), fmt="cif")


def _caption(name: str, structure: Structure) -> str:
    return f"{name}\n{structure.composition.reduced_formula}   N={len(structure)}"


def _cell(structure: Structure) -> np.ndarray:
    return np.asarray(structure.lattice.matrix, dtype=np.float64)


def _view_basis(cell: np.ndarray) -> np.ndarray:
    """Orthonormal rows: a direction, b in the a-b plane, then the normal."""
    a_hat = cell[0] / max(float(np.linalg.norm(cell[0])), 1e-8)
    b_perp = cell[1] - float(np.dot(cell[1], a_hat)) * a_hat
    if float(np.linalg.norm(b_perp)) < 1e-8:
        helper = np.array([0.0, 0.0, 1.0]) if abs(a_hat[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
        b_perp = helper - float(np.dot(helper, a_hat)) * a_hat
    b_hat = b_perp / float(np.linalg.norm(b_perp))
    normal = np.cross(a_hat, b_hat)
    return np.stack([a_hat, b_hat, normal])


def _rotation_onto(cell: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Rotation R with ``cell @ R`` as close as possible to ``reference``."""
    _u, _s, vt = np.linalg.svd(cell.T @ reference)
    u = _u
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) < 0.0:
        vt = vt.copy()
        vt[-1] *= -1.0
        rot = vt.T @ u.T
    return rot


def _frame(structure: Structure, reference: Structure) -> tuple[np.ndarray, np.ndarray]:
    """Project onto the reference crystal's a-b face.

    The cell is rotated onto the reference lattice and the cell center is the
    origin, so all panels share the same view.
    """
    cell = _cell(structure)
    ref = _cell(reference)
    rotation = _rotation_onto(cell, ref)
    center = 0.5 * cell.sum(axis=0)
    cart = np.asarray(structure.cart_coords, dtype=np.float64)
    atoms = (cart - center) @ rotation
    corners = np.zeros((8, 3), dtype=np.float64)
    for index in range(8):
        coef = np.array([(index >> 0) & 1, (index >> 1) & 1, (index >> 2) & 1], dtype=np.float64)
        corners[index] = (coef @ cell - center) @ rotation
    basis = _view_basis(ref)
    return atoms @ basis.T, corners @ basis.T


def _extent(structure: Structure) -> float:
    atoms, corners = _frame(structure, structure)
    points = np.vstack([atoms, corners])
    return float(np.max(np.abs(points[:, :2]))) if len(points) else 0.0


def _draw(
    panels: list[tuple[str, Structure]],
    path: Path,
    title: str,
    half: float,
) -> None:
    n_panels = len(panels)
    width = 4.5 * n_panels
    fig, axes = plt.subplots(1, n_panels, figsize=(width, 5.4))
    if n_panels == 1:
        axes = [axes]
    limit = float(half) * 1.08
    reference = panels[-1][1]
    for ax, (name, structure) in zip(axes, panels):
        atoms, corners = _frame(structure, reference)
        for start in range(8):
            for bit in (1, 2, 4):
                if start & bit:
                    continue
                end = corners[start | bit]
                begin = corners[start]
                ax.plot(
                    [begin[0], end[0]],
                    [begin[1], end[1]],
                    color="#888888",
                    lw=0.6,
                    zorder=1,
                )
        numbers = [site.specie.Z for site in structure]
        colors = [_ELEMENT_COLOR.get(int(z), "#55aa77") for z in numbers]
        ax.scatter(
            atoms[:, 0],
            atoms[:, 1],
            s=28,
            c=colors,
            edgecolors="#222222",
            linewidths=0.3,
            zorder=2,
        )
        ax.axhline(0.0, color="#bbbbbb", lw=0.5, zorder=0)
        ax.axvline(0.0, color="#bbbbbb", lw=0.5, zorder=0)
        ax.plot(0.0, 0.0, marker="+", color="#444444", ms=8, mew=1.0, zorder=3)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(_caption(name, structure), fontsize=9)
        ax.set_xlabel("a (Å)")
        ax.set_ylabel("b (Å)")
        ax.tick_params(labelsize=7)
    # A 5 Å bar in the first panel. The window is shared, so this bar has
    # the same length on every file.
    bar_y = -limit + 0.06 * (2 * limit)
    bar_x = -limit + 0.08 * (2 * limit)
    axes[0].plot([bar_x, bar_x + 5.0], [bar_y, bar_y], color="black", lw=2.0, zorder=4)
    axes[0].text(bar_x + 2.5, bar_y + 0.03 * (2 * limit), "5 Å", ha="center", va="bottom", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--before", required=True, help="Unrelaxed ablation-7 eval_gen.pt")
    parser.add_argument("--after", required=True, help="Relaxed ablation-7 eval_gen.pt")
    parser.add_argument("--cdvae", required=True, help="CDVAE eval_gen.pt")
    parser.add_argument(
        "--crystalflow",
        default="",
        help="CrystalFlow DNG eval_gen*.pt (optional; adds a 5th panel)",
    )
    parser.add_argument("--query-csv", required=True, help="Test CSV with material_id and cif")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--selection", default="", help="selection.json (default: beside --before)")
    parser.add_argument("--query-id", default="", help="Test material_id. Overrides --index.")
    parser.add_argument(
        "--index",
        type=int,
        default=-1,
        help="One row in selection.json. With --query-id, draws that crystal only.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Draw every row in selection.json. This is the 1000-crystal set.",
    )
    args = parser.parse_args()

    before_path = Path(args.before).resolve()
    after_path = Path(args.after).resolve()
    selection_path = (
        Path(args.selection).resolve() if args.selection else before_path.parent / "selection.json"
    )
    if not selection_path.is_file():
        raise SystemExit(f"missing {selection_path}")
    records = json.loads(selection_path.read_text())
    if args.all or (not args.query_id and args.index < 0):
        jobs = list(enumerate(records))
    else:
        jobs = [_choose(records, args.query_id, args.index)]

    before_data = _load(before_path)
    after_data = _load(after_path)
    cdvae_data = _load(Path(args.cdvae).resolve())
    before_flat = _flat_gen(before_data)
    after_flat = _flat_gen(after_data)
    cdvae_flat = _flat_gen(cdvae_data)
    n_cdvae = int(cdvae_flat[4].shape[0])

    cf_flat = None
    n_cf = 0
    if args.crystalflow:
        cf_path = Path(args.crystalflow).resolve()
        if not cf_path.is_file():
            raise SystemExit(f"missing {cf_path}")
        cf_flat = _flat_gen(_load(cf_path))
        n_cf = int(cf_flat[4].shape[0])
        print(f"crystalflow: {cf_path}  n={n_cf}", flush=True)

    table = pd.read_csv(Path(args.query_csv).resolve(), usecols=["material_id", "cif"])
    true_cif = {
        str(material_id): str(cif)
        for material_id, cif in zip(table["material_id"], table["cif"])
    }

    structures: list[tuple[int, dict, list[tuple[str, Structure]]]] = []
    half = 0.0
    for index, record in jobs:
        query_id = str(record["query_id"])
        before = _slice(before_flat, index)
        after = _slice(after_flat, index)
        if len(before) != len(after):
            raise SystemExit(
                f"{query_id}: atom count changed from {len(before)} to {len(after)}"
            )
        cdvae_index = index % n_cdvae
        cdvae = _slice(cdvae_flat, cdvae_index)
        cif = true_cif.get(query_id)
        if not cif:
            raise SystemExit(f"{query_id} has no cif in {args.query_csv}")
        true = Structure.from_str(cif, fmt="cif")
        panels: list[tuple[str, Structure]] = [
            ("Ablation 7 before relaxation", before),
            ("Ablation 7 after relaxation", after),
            (f"CDVAE generated [{cdvae_index}]", cdvae),
        ]
        if cf_flat is not None:
            cf_index = index % n_cf
            cf_struct = _slice(cf_flat, cf_index)
            panels.append((f"CrystalFlow DNG [{cf_index}]", cf_struct))
        panels.append(("True test crystal", true))
        for _, structure in panels:
            half = max(half, _extent(structure))
        structures.append((index, record, panels))
    if half <= 0.0:
        raise SystemExit("no atoms to draw")
    print(f"shared window ±{half * 1.08:.2f} Å  crystals={len(structures)}", flush=True)

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for n_done, (index, record, panels) in enumerate(structures, start=1):
        query_id = str(record["query_id"])
        by_name = {name: structure for name, structure in panels}
        before = by_name["Ablation 7 before relaxation"]
        after = by_name["Ablation 7 after relaxation"]
        cdvae = next(s for n, s in panels if n.startswith("CDVAE"))
        true = by_name["True test crystal"]
        png = out / f"{index:04d}_{query_id}.png"
        _draw(
            panels,
            png,
            (
                f"{query_id}   kept crystal {index}   "
                f"view = true a-b face   same ±{half * 1.08:.1f} Å window"
            ),
            half,
        )
        row = {
            "query_id": query_id,
            "kept_index": index,
            "selection_status": record.get("status"),
            "rms_A": record.get("rms_A"),
            "before_formula": before.composition.reduced_formula,
            "after_formula": after.composition.reduced_formula,
            "true_formula": true.composition.reduced_formula,
            "cdvae_formula": cdvae.composition.reduced_formula,
            "cdvae_index": index % n_cdvae,
            "png": str(png),
            "window_A": half * 1.08,
            "n_panels": len(panels),
        }
        if cf_flat is not None:
            cf_struct = next(s for n, s in panels if n.startswith("CrystalFlow"))
            row["crystalflow_formula"] = cf_struct.composition.reduced_formula
            row["crystalflow_index"] = index % n_cf
        manifest.append(row)
        if n_done % 25 == 0 or n_done == len(structures):
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(f"wrote {n_done}/{len(structures)}", flush=True)
    print(f"done {len(manifest)} pngs in {out}", flush=True)


if __name__ == "__main__":
    main()
