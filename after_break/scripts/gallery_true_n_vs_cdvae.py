"""Draw a few already-generated crystals from the true-N pipeline and from CDVAE.

Does not generate. Structure validity is the same check as GenEval: a crystal
fails when two atoms are closer than 0.5 Å, the cell volume is under 0.1 Å³,
or the cell shape is outside the usual bounds.

    python after_break/scripts/gallery_true_n_vs_cdvae.py \
        --pipeline-pt .../generated_aggregate_trueN/eval_gen.pt \
        --cdvae-pt .../odac_nle150_max150/eval_gen.pt \
        --crystalflow-root baselines/crystalflow \
        --output-dir after_break/structure_gallery
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def _load_lists(cm, path: Path, max_crystals: int):
    data_ndim = __import__("eval_utils").load_data(str(path))["frac_coords"].ndim
    batch_idx = -2 if data_ndim == 2 else 0
    crystals, _ = cm.get_crystal_array_list(str(path), batch_idx=batch_idx)
    if max_crystals > 0:
        crystals = crystals[:max_crystals]
    print(f"{path.name}: {len(crystals)} crystals, batch_idx={batch_idx}")
    built = []
    for index, row in enumerate(crystals):
        try:
            crystal = cm.Crystal(row, compute_fp=False)
        except Exception as exc:
            print(f"  skip index {index}: {exc}")
            continue
        built.append((index, crystal))
        if (index + 1) % 200 == 0:
            print(f"  built {index + 1}/{len(crystals)}", flush=True)
    return built


def _min_distance(structure) -> float:
    dist = structure.distance_matrix
    dist = dist + np.diag(np.ones(dist.shape[0]) * min(structure.lattice.abc))
    return float(dist.min())


def _reason(crystal) -> str:
    if not crystal.constructed:
        return str(getattr(crystal, "invalid_reason", "not_constructed"))
    if crystal.struct_valid:
        return "valid"
    from compute_metrics import _is_odd

    if _is_odd(crystal.structure):
        return "odd_cell"
    return "atoms_closer_than_0.5A"


def _row(source: str, index: int, crystal) -> dict:
    structure = getattr(crystal, "structure", None)
    volume = float(structure.volume) if crystal.constructed else float("nan")
    n_atoms = int(len(structure)) if crystal.constructed else int(len(crystal.atom_types))
    distance = _min_distance(structure) if crystal.constructed else float("nan")
    formula = structure.composition.reduced_formula if crystal.constructed else ""
    return {
        "source": source,
        "index": index,
        "struct_valid": int(bool(crystal.struct_valid)),
        "comp_valid": int(bool(crystal.comp_valid)),
        "num_atoms": n_atoms,
        "formula": formula,
        "volume": round(volume, 2) if volume == volume else "",
        "min_distance_A": round(distance, 3) if distance == distance else "",
        "reason": _reason(crystal),
    }


def _pick(built, want_valid: bool, k: int):
    chosen = [(i, c) for i, c in built if bool(c.struct_valid) is want_valid]
    if len(chosen) < k:
        raise SystemExit(
            f"need {k} crystals with struct_valid={want_valid}, found {len(chosen)}"
        )
    return chosen[:k]


def _write_cif(path: Path, crystal) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    crystal.structure.to(filename=str(path))


def _sheet(items, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ase.visualize.plot import plot_atoms
    from pymatgen.io.ase import AseAtomsAdaptor

    cols = min(4, len(items))
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    adaptor = AseAtomsAdaptor()
    for ax, (name, crystal, row) in zip(axes.ravel(), items):
        atoms = adaptor.get_atoms(crystal.structure)
        plot_atoms(atoms, ax, radii=0.35, rotation="12x,18y,0z", show_unit_cell=2)
        ax.set_title(
            f"{name}\nN={row['num_atoms']}  dmin={row['min_distance_A']} Å\n{row['reason']}",
            fontsize=8,
        )
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pipeline-pt", required=True)
    parser.add_argument("--cdvae-pt", required=True)
    parser.add_argument("--crystalflow-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-crystals", type=int, default=1000)
    parser.add_argument("--per-class", type=int, default=6)
    args = parser.parse_args()

    cf_root = Path(args.crystalflow_root).resolve()
    sys.path.insert(0, str(cf_root / "scripts"))
    sys.path.insert(0, str(cf_root))
    import compute_metrics as cm

    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sources = {
        "pipeline_trueN": _load_lists(cm, Path(args.pipeline_pt), args.max_crystals),
        "cdvae": _load_lists(cm, Path(args.cdvae_pt), args.max_crystals),
    }
    rows = []
    sheets = []
    for source, built in sources.items():
        n_valid = sum(bool(c.struct_valid) for _, c in built)
        print(f"{source}: structure valid {n_valid}/{len(built)}")
        for flag, label in ((False, "invalid"), (True, "valid")):
            picked = _pick(built, flag, args.per_class)
            drawn = []
            for index, crystal in picked:
                row = _row(source, index, crystal)
                name = f"{source}_{label}_{index:04d}"
                cif_path = out / source / label / f"{name}.cif"
                _write_cif(cif_path, crystal)
                row["cif"] = str(cif_path.relative_to(out))
                rows.append(row)
                drawn.append((name, crystal, row))
            sheets.append((drawn, out / f"{source}_{label}.png", f"{source} structure-{label}"))

    compare = []
    for source, want_valid in (("pipeline_trueN", 0), ("cdvae", 1)):
        taken = 0
        for row in rows:
            if row["source"] != source or int(row["struct_valid"]) != want_valid:
                continue
            crystal = next(c for i, c in sources[source] if i == int(row["index"]))
            compare.append((Path(row["cif"]).stem, crystal, row))
            taken += 1
            if taken == 4:
                break
    sheets.append((
        compare,
        out / "pipeline_invalid_vs_cdvae_valid.png",
        "First row: pipeline true-N failures. Second row: CDVAE crystals that pass.",
    ))

    summary = out / "summary.csv"
    with summary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {summary}")

    for drawn, path, title in sheets:
        _sheet(drawn, path, title)
    print(f"gallery: {out}")


if __name__ == "__main__":
    main()
