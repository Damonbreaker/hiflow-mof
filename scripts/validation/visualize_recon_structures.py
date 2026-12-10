#!/usr/bin/env python3
"""Visualize reconstruction outputs: GT vs Joint vs CDVAE (and optional runs).

Reads ``results.json`` + ``idx*_gt.cif`` / ``idx*_pred.cif`` from recon_spotcheck
directories and writes:
  - PNG panels per index (GT | joint | cdvae | ...)
  - ``gallery.html`` with formulas, match flags, and embedded images

Example (local mirror of cluster outputs)::

  python scripts/validation/visualize_recon_structures.py \\
    --compare-root outputs/recon_compare/perov5_joint_cdvae \\
    --runs joint cdvae \\
    --output outputs/recon_compare/perov5_joint_cdvae/gallery

  python scripts/validation/visualize_recon_structures.py \\
    --compare-root outputs/recon_compare/perov5_soft_type_ablations \\
    --runs soft mix_soft blend cdvae \\
    --cdvae-dir outputs/recon_compare/perov5_soft_type_ablations/cdvae \\
    --output outputs/recon_compare/perov5_soft_type_ablations/gallery
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from ase.io import read
from ase.visualize.plot import plot_atoms
from pymatgen.core.periodic_table import Element
from pymatgen.io.ase import AseAtomsAdaptor

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _parse_runs(raw: str) -> list[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def _load_results(run_dir: Path) -> dict | None:
    path = run_dir / "results.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _row_for_index(results: dict, index: int) -> dict | None:
    for row in results.get("rows", []):
        if int(row["index"]) == index:
            return row
    return None


def _formula_from_types(atom_types) -> str:
    from collections import Counter

    counts = Counter(int(z) for z in np.asarray(atom_types).reshape(-1))
    return "".join(
        f"{Element.from_Z(z).symbol}{count if count > 1 else ''}"
        for z, count in sorted(counts.items())
    )


def _render_atoms_png(atoms, rotation: str) -> bytes:
    fig, ax = plt.subplots(figsize=(4, 4), dpi=120)
    plot_atoms(
        atoms,
        ax,
        radii=0.35,
        rotation=rotation,
        show_unit_cell=2,
    )
    ax.set_axis_off()
    fig.tight_layout(pad=0)
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    return buf.getvalue()


def _b64_png(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _find_cif(run_dir: Path, index: int, kind: str) -> Path | None:
    candidates = [
        run_dir / f"idx{index:04d}_{kind}.cif",
        run_dir / f"idx{index}_{kind}.cif",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def _structure_summary(atoms) -> dict:
    cell = atoms.get_cell()
    lengths = cell.lengths()
    angles = cell.angles()
    symbols = atoms.get_chemical_symbols()
    return {
        "n_atoms": len(atoms),
        "formula": atoms.get_chemical_formula(),
        "symbols": symbols,
        "lengths": [float(x) for x in lengths],
        "angles": [float(x) for x in angles],
    }


def build_gallery(
    compare_root: Path,
    run_names: list[str],
    output_dir: Path,
    indices: list[int] | None,
    rotations: list[str],
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    img_dir = output_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    run_dirs = {name: compare_root / name for name in run_names}
    results_by_run = {
        name: _load_results(path) for name, path in run_dirs.items()
    }

    all_indices: set[int] = set()
    for results in results_by_run.values():
        if results:
            for row in results["rows"]:
                all_indices.add(int(row["index"]))
    if indices:
        all_indices = {i for i in indices if i in all_indices}
    sorted_indices = sorted(all_indices)

    html_parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>Reconstruction structure gallery</title>",
        "<style>",
        "body { font-family: system-ui, sans-serif; margin: 24px; background: #111; color: #eee; }",
        "h1,h2 { color: #fff; }",
        ".card { background: #1c1c1c; border-radius: 8px; padding: 16px; margin: 20px 0; }",
        ".row { display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start; }",
        ".panel { background: #252525; border-radius: 6px; padding: 8px; width: 220px; }",
        ".panel img { width: 200px; height: 200px; object-fit: contain; background: #fff; }",
        ".label { font-weight: 600; margin-bottom: 4px; }",
        ".meta { font-size: 12px; color: #bbb; line-height: 1.4; }",
        ".match-y { color: #6bcf7f; }",
        ".match-n { color: #ff7b7b; }",
        "table.legend { border-collapse: collapse; margin-top: 12px; }",
        "table.legend td, table.legend th { border: 1px solid #444; padding: 6px 10px; }",
        "</style></head><body>",
        "<h1>Reconstruction structure gallery</h1>",
        "<p>Perov-5 test crystals: ground truth vs model predictions (CIF from recon_spotcheck).</p>",
        "<h2>What each pipeline builds</h2>",
        "<ul>",
        "<li><b>Ground truth</b>: true 5-atom cubic cell from the dataset.</li>",
        "<li><b>Joint</b>: encode UMA → predict N, lattice, composition → CrystalFlow ODE "
        "(lattice + frac coords + DNG type flow). Often wrong element assignment.</li>",
        "<li><b>CDVAE</b>: encode → predict N/lattice/composition → Langevin denoise coords "
        "with composition-corrupted types. Often correct stoichiometry.</li>",
        "</ul>",
    ]

    for index in sorted_indices:
        gt_cif = None
        for run_name in run_names:
            gt_path = _find_cif(run_dirs[run_name], index, "gt")
            if gt_path is not None:
                gt_cif = gt_path
                break
        if gt_cif is None:
            continue

        gt_atoms = read(gt_cif)
        gt_summary = _structure_summary(gt_atoms)

        html_parts.append(f"<div class='card'><h2>idx={index}</h2>")
        html_parts.append(
            f"<p>GT formula: <b>{gt_summary['formula']}</b> | "
            f"N={gt_summary['n_atoms']} | "
            f"a={gt_summary['lengths'][0]:.3f} Å | angles="
            f"{', '.join(f'{a:.1f}' for a in gt_summary['angles'])}</p>"
        )
        html_parts.append("<div class='row'>")
        rotation = rotations[0]
        panels: list[tuple[str, bytes, str]] = []

        png = _render_atoms_png(gt_atoms, rotation)
        panels.append(("GT", png, gt_summary["formula"]))

        for run_name in run_names:
            run_dir = run_dirs[run_name]
            pred_path = _find_cif(run_dir, index, "pred")
            if pred_path is None:
                continue
            pred_atoms = read(pred_path)
            pred_summary = _structure_summary(pred_atoms)
            row = _row_for_index(results_by_run.get(run_name) or {}, index)
            formula = row.get("pred_formula") if row else pred_summary["formula"]
            match = row.get("match") if row else None
            meta = (
                f"formula={formula}<br>"
                f"N={pred_summary['n_atoms']}<br>"
                f"a={pred_summary['lengths'][0]:.3f} Å"
            )
            if match is not None:
                cls = "match-y" if match else "match-n"
                meta += f"<br><span class='{cls}'>match={match}</span>"
                if row and row.get("rms_dist") is not None:
                    meta += f" rms={row['rms_dist']:.4f}"
            png = _render_atoms_png(pred_atoms, rotation)
            panels.append((run_name, png, meta))

        for label, png, meta in panels:
            safe_label = label.replace("/", "_")
            img_name = f"idx{index:04d}_{safe_label}.png"
            (img_dir / img_name).write_bytes(png)
            html_parts.append("<div class='panel'>")
            html_parts.append(f"<div class='label'>{label}</div>")
            html_parts.append(
                f"<img src='images/{img_name}' alt='{label} idx={index}'>"
            )
            html_parts.append(f"<div class='meta'>{meta}</div>")
            html_parts.append("</div>")
        html_parts.append("</div>")

        html_parts.append("<table class='legend'><tr><th>Run</th><th>Pred formula</th>"
                          "<th>Match</th><th>RMS</th></tr>")
        for run_name in run_names:
            row = _row_for_index(results_by_run.get(run_name) or {}, index)
            if not row:
                continue
            match = row.get("match")
            cls = "match-y" if match else "match-n"
            rms = row.get("rms_dist")
            rms_s = f"{rms:.4f}" if rms is not None else "—"
            html_parts.append(
                f"<tr><td>{run_name}</td><td>{row.get('pred_formula','')}</td>"
                f"<td class='{cls}'>{match}</td><td>{rms_s}</td></tr>"
            )
        html_parts.append("</table></div>")

    html_parts.append("</body></html>")
    html_path = output_dir / "gallery.html"
    html_path.write_text("\n".join(html_parts), encoding="utf-8")
    return html_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize recon CIF outputs")
    parser.add_argument(
        "--compare-root",
        type=Path,
        required=True,
        help="Directory containing run subdirs (joint/, cdvae/, ...)",
    )
    parser.add_argument(
        "--runs",
        type=str,
        default="joint,cdvae",
        help="Comma-separated subdir names under compare-root",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory for gallery.html and images/",
    )
    parser.add_argument(
        "--indices",
        type=str,
        default="",
        help="Optional comma-separated subset of indices",
    )
    args = parser.parse_args()

    indices = None
    if args.indices.strip():
        indices = [int(x.strip()) for x in args.indices.split(",") if x.strip()]

    rotations = ["90x,0y,0z"]

    html_path = build_gallery(
        compare_root=args.compare_root.resolve(),
        run_names=_parse_runs(args.runs),
        output_dir=args.output.resolve(),
        indices=indices,
        rotations=rotations,
    )
    print(f"Wrote {html_path}")
    print(f"Open in browser: file://{html_path.resolve()}")


if __name__ == "__main__":
    main()
