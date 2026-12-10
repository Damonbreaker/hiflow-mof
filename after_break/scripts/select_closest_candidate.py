"""Keep, for each query crystal, the generated candidate closest to it.

``generate_property_cloud.py`` writes five crystals per test-set energy.
This script groups those five by ``query_id`` and keeps one. The true
crystal is loaded from the query CSV and is used only for this ranking.
It is not an input to the flow.

A candidate that matches under the structure matcher is preferred, and
among matches the smaller RMS distance wins. If none of the five match,
the candidate with the smaller composition and lattice discrepancy is
kept. The input directory is not modified.

    python after_break/scripts/select_closest_candidate.py \
        --gen-dir path/to/generated_property_k5_q1000 \
        --query-csv data/odac_nle150/test.csv \
        --output-dir path/to/generated_property_k5_q1000_best
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Lattice, Structure


def _load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _structure_from_arrays(frac, types, lengths, angles) -> Structure:
    lattice = Lattice.from_parameters(
        float(lengths[0]),
        float(lengths[1]),
        float(lengths[2]),
        float(angles[0]),
        float(angles[1]),
        float(angles[2]),
    )
    species = [int(z) for z in np.asarray(types).tolist()]
    coords = np.mod(np.asarray(frac, dtype=np.float64), 1.0)
    return Structure(lattice, species, coords, coords_are_cartesian=False)


def _true_structure(cif_text: str) -> Structure:
    return Structure.from_str(str(cif_text), fmt="cif")


def _fraction_vector(structure: Structure) -> dict[str, float]:
    counts: dict[str, float] = defaultdict(float)
    for site in structure:
        counts[str(site.specie)] += 1.0
    total = sum(counts.values()) or 1.0
    return {key: value / total for key, value in counts.items()}


def _proxy(true: Structure, generated: Structure) -> float:
    left = _fraction_vector(true)
    right = _fraction_vector(generated)
    keys = set(left) | set(right)
    composition = sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys)
    true_lengths = np.asarray(true.lattice.abc, dtype=np.float64)
    gen_lengths = np.asarray(generated.lattice.abc, dtype=np.float64)
    true_angles = np.asarray(true.lattice.angles, dtype=np.float64)
    gen_angles = np.asarray(generated.lattice.angles, dtype=np.float64)
    length_gap = float(np.mean(np.abs(true_lengths - gen_lengths) / np.maximum(true_lengths, 1e-6)))
    angle_gap = float(np.mean(np.abs(true_angles - gen_angles)) / 180.0)
    return composition + length_gap + angle_gap


def _rank(matcher: StructureMatcher, true: Structure, generated: Structure) -> tuple[int, float, float | None]:
    try:
        rms = matcher.get_rms_dist(true, generated)
    except Exception:
        rms = None
    if rms is not None:
        return 0, float(rms[0]), float(rms[0])
    return 1, _proxy(true, generated), None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gen-dir", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ltol", type=float, default=0.3)
    parser.add_argument("--stol", type=float, default=0.5)
    parser.add_argument("--angle-tol", type=float, default=10.0)
    args = parser.parse_args()

    gen_dir = Path(args.gen_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if gen_dir == out_dir:
        raise SystemExit("--output-dir must differ from --gen-dir")
    payload = _load(gen_dir / "eval_gen.pt")
    jobs = json.loads((gen_dir / "queries.json").read_text())
    num_atoms = _numpy(payload["num_atoms"]).astype(np.int64).reshape(-1)
    if len(jobs) != int(num_atoms.shape[0]):
        raise SystemExit(
            f"queries.json has {len(jobs)} rows but eval_gen.pt has {num_atoms.shape[0]} crystals"
        )
    frac = _numpy(payload["frac_coords"])
    types = _numpy(payload["atom_types"]).reshape(-1)
    lengths = _numpy(payload["lengths"])
    angles = _numpy(payload["angles"])

    wanted = {str(job["query_id"]) for job in jobs}
    table = pd.read_csv(args.query_csv, usecols=["material_id", "cif"])
    table["material_id"] = table["material_id"].astype(str)
    cif_by_id = {
        row.material_id: row.cif
        for row in table.itertuples(index=False)
        if row.material_id in wanted
    }
    missing = sorted(wanted - set(cif_by_id))
    if missing:
        raise SystemExit(f"{len(missing)} query ids are absent from {args.query_csv}, e.g. {missing[:3]}")

    matcher = StructureMatcher(
        ltol=args.ltol,
        stol=args.stol,
        angle_tol=args.angle_tol,
        primitive_cell=False,
        scale=False,
    )
    groups: dict[str, list[int]] = defaultdict(list)
    for index, job in enumerate(jobs):
        groups[str(job["query_id"])].append(index)
    order = list(dict.fromkeys(str(job["query_id"]) for job in jobs))

    spans = []
    offset = 0
    for count in num_atoms.tolist():
        count = int(count)
        spans.append((offset, offset + count))
        offset += count

    chosen = []
    records = []
    n_matched = 0
    for query_id in order:
        true = _true_structure(cif_by_id[query_id])
        best = None
        for index in groups[query_id]:
            start, stop = spans[index]
            try:
                generated = _structure_from_arrays(
                    frac[start:stop], types[start:stop], lengths[index], angles[index]
                )
                priority, distance, rms = _rank(matcher, true, generated)
            except Exception as exc:
                priority, distance, rms = 2, float("inf"), None
                generated = None
                status = f"failed:{type(exc).__name__}"
            else:
                status = "matched" if priority == 0 else "proxy"
            candidate = (priority, distance, index, rms, status)
            if best is None or candidate[:2] < best[:2]:
                best = candidate
        _, _, index, rms, status = best
        if status == "matched":
            n_matched += 1
        chosen.append(index)
        record = dict(jobs[index])
        record.update(
            {
                "candidate_index": index,
                "n_candidates": len(groups[query_id]),
                "status": status,
                "rms_A": rms,
                "true_natoms": int(true.composition.num_atoms) if true is not None else None,
            }
        )
        records.append(record)
        if len(records) % 100 == 0:
            print(f"ranked {len(records)}/{len(order)}", flush=True)

    take_frac = [frac[spans[index][0] : spans[index][1]] for index in chosen]
    setting = dict(payload.get("eval_setting") or {})
    setting["selection"] = {
        "rule": "closest_to_query_crystal",
        "ltol": args.ltol,
        "stol": args.stol,
        "angle_tol": args.angle_tol,
        "scale": False,
        "n_queries": len(chosen),
        "n_candidates": len(jobs),
        "n_structure_matched": n_matched,
    }
    out = {
        "eval_setting": setting,
        "frac_coords": torch.as_tensor(np.concatenate(take_frac, axis=0), dtype=torch.float32),
        "num_atoms": torch.as_tensor(num_atoms[chosen], dtype=torch.long),
        "atom_types": torch.as_tensor(
            np.concatenate([types[spans[index][0] : spans[index][1]] for index in chosen], axis=0),
            dtype=torch.long,
        ),
        "lengths": torch.as_tensor(lengths[chosen], dtype=torch.float32),
        "angles": torch.as_tensor(angles[chosen], dtype=torch.float32),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_dir / "eval_gen.pt")
    (out_dir / "selection.json").write_text(json.dumps(records, indent=2))
    rms_values = [row["rms_A"] for row in records if row["rms_A"] is not None]
    median = float(np.median(rms_values)) if rms_values else float("nan")
    print(
        f"kept {len(chosen)} of {len(jobs)}  matched {n_matched}  median_rms_A {median:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
