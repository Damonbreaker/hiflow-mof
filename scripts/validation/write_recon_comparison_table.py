#!/usr/bin/env python3
"""Write a detailed five-point ground-truth / Joint / CDVAE reconstruction table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pymatgen.core.periodic_table import Element


def _formula(atom_types: list[int]) -> str:
    counts: dict[int, int] = {}
    for atomic_number in atom_types:
        counts[atomic_number] = counts.get(atomic_number, 0) + 1
    return "".join(
        f"{Element.from_Z(z).symbol}{count if count > 1 else ''}"
        for z, count in sorted(counts.items())
    )


def _format_vector(values, precision: int = 4) -> str:
    return "[" + ", ".join(f"{float(v):.{precision}f}" for v in values) + "]"


def _format_coords(coords) -> str:
    return "<br>".join(_format_vector(row, precision=5) for row in coords)


def _format_types(atom_types: list[int]) -> str:
    symbols = [Element.from_Z(int(z)).symbol for z in atom_types]
    return "[" + ", ".join(symbols) + "]"


def _ground_truth_cell(row: dict) -> str:
    return "<br>".join(
        [
            f"idx={row['index']}  material={row.get('material_id') or '-'}",
            f"N={row['gt_num_atoms']}  formula={row['gt_formula']}",
            f"lengths={_format_vector(row['gt_lengths'])}",
            f"angles={_format_vector(row['gt_angles'])}",
            f"types={_format_types(row['gt_atom_types'])}",
            f"frac coords:<br>{_format_coords(row['gt_frac_coords'])}",
        ]
    )


def _prediction_cell(row: dict) -> str:
    rms = "n/a" if row["rms_dist"] is None else f"{row['rms_dist']:.5f}"
    return "<br>".join(
        [
            f"N={row['pred_num_atoms']}  formula={row['pred_formula']}",
            f"lengths={_format_vector(row['pred_lengths'])}",
            f"angles={_format_vector(row['pred_angles'])}",
            f"types={_format_types(row['pred_atom_types'])}",
            f"frac coords:<br>{_format_coords(row['pred_frac_coords'])}",
            f"StructureMatcher: match={row['match']}, RMS={rms}",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("joint_results")
    parser.add_argument("cdvae_results")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    joint = json.loads(Path(args.joint_results).read_text())
    cdvae = json.loads(Path(args.cdvae_results).read_text())
    joint_by_index = {row["index"]: row for row in joint["rows"]}
    cdvae_by_index = {row["index"]: row for row in cdvae["rows"]}
    indices = joint["indices"]
    if indices != cdvae["indices"]:
        raise ValueError("Joint and CDVAE results were evaluated on different indices")

    lines = [
        "# Perov-5 reconstruction comparison",
        "",
        "Protocol: encode each test structure, then decode all global quantities "
        "and structure without forcing ground-truth N or atom types. Structural "
        "metrics use `StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)`.",
        "",
        "| Ground truth | Joint (100 epochs) | CDVAE (100 epochs) |",
        "|---|---|---|",
    ]
    for index in indices:
        gt_row = joint_by_index[index]
        lines.append(
            "| "
            + _ground_truth_cell(gt_row)
            + " | "
            + _prediction_cell(joint_by_index[index])
            + " | "
            + _prediction_cell(cdvae_by_index[index])
            + " |"
        )

    lines.extend(
        [
            "",
            "## Aggregate structural metrics",
            "",
            "| Model | Match rate | Mean RMS distance (matched structures only) |",
            "|---|---:|---:|",
        ]
    )
    for payload in (joint, cdvae):
        mean_rms = payload["mean_rms_dist"]
        rms = "n/a" if mean_rms is None else f"{mean_rms:.5f}"
        lines.append(
            f"| {payload['backend']} | {payload['match_rate']:.2%} | {rms} |"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
