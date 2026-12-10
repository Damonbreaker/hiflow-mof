#!/usr/bin/env python3
"""Merge recon_spotcheck results.json files into a RecEval-style table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+", help="results.json from each backend")
    args = parser.parse_args()

    payloads = []
    for path in args.results:
        payloads.append(json.loads(Path(path).read_text()))

    by_backend = {p["backend"]: p for p in payloads}
    # Align on indices from the first file
    indices = payloads[0]["indices"]
    backends = list(by_backend.keys())

    print("Protocol: StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)  [CDVAE/CrystalFlow RecEval]")
    print()
    header = f"{'idx':>5}  {'material':>10}  {'GT':>12}"
    for b in backends:
        header += f"  | {b:>11} match  rms"
    print(header)
    print("-" * len(header))

    for idx in indices:
        row_bits = []
        gt_formula = None
        material_id = None
        for b in backends:
            rows = {r["index"]: r for r in by_backend[b]["rows"]}
            r = rows[idx]
            gt_formula = r["gt_formula"]
            material_id = r.get("material_id")
            rms = "—" if r["rms_dist"] is None else f"{r['rms_dist']:.4f}"
            formula = r["pred_formula"]
            if b == "joint" and r.get("notes", {}).get("source_formula"):
                formula = (
                    f"{r['notes']['source_formula']}→{r['pred_formula']}"
                )
            row_bits.append(f"{formula:>12} {'Y' if r['match'] else 'N':>5} {rms:>6}")
        mid = material_id if material_id is not None else "-"
        print(f"{idx:5d}  {str(mid):>10}  {gt_formula:>12}  | " + "  | ".join(row_bits))

    print()
    print("Summary (match_rate / mean_rms on matched only):")
    for b in backends:
        p = by_backend[b]
        rms = p["mean_rms_dist"]
        rms_s = "n/a" if rms is None else f"{rms:.4f}"
        print(f"  {b:12s}  match_rate={p['match_rate']:.2f}  mean_rms={rms_s}")
        print(f"               run_dir={p['run_dir']}")
        if b == "joint":
            rows = p["rows"]
            source_formula_rate = [
                r.get("notes", {}).get("source_formula_matches_gt")
                for r in rows
                if r.get("notes", {}).get("source_formula_matches_gt") is not None
            ]
            final_formula_rate = [
                r.get("notes", {}).get("final_formula_matches_gt")
                for r in rows
                if r.get("notes", {}).get("final_formula_matches_gt") is not None
            ]
            if source_formula_rate:
                print(
                    "               source_formula_match="
                    f"{sum(source_formula_rate) / len(source_formula_rate):.2f}"
                    "  final_formula_match="
                    f"{sum(final_formula_rate) / len(final_formula_rate):.2f}"
                )


if __name__ == "__main__":
    main()
