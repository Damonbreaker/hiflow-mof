#!/usr/bin/env python3
"""Count ODAC frames with N>150 and whether a per-file UMA cache exists.

Does not load tensors. The encode job wrote one file per structure:

    <uma-root>/{train,val}/<select_key>_uma_s_1p2_odac_l012.pt

The joint cache outputs/uma_embeddings/odac_nle150 is the N<=150 pack only.
Run on PRAGYA (login node is enough):

    python3 after_break/scripts/audit_odac_gt150_embeds.py \\
        --manifest $HOME/~scratch/Jatin/Proj1/odac25_uma/data/odac25_per_traj_combined/manifest.csv \\
        --uma-root $HOME/~scratch/Jatin/Proj1/odac25_uma/data/uma_nodes_l012
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def _safe(s: str) -> str:
    return s.replace("/", "_").replace(" ", "_").replace("\\", "_")


def _band(n: int) -> str:
    if n <= 150:
        return "le150"
    if n <= 300:
        return "151-300"
    if n <= 500:
        return "301-500"
    return "501+"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--uma-root", type=Path, required=True)
    p.add_argument("--model-tag", default="uma_s_1p2")
    p.add_argument("--min-atoms", type=int, default=151)
    args = p.parse_args()

    manifest = args.manifest.expanduser().resolve()
    uma_root = args.uma_root.expanduser().resolve()
    if not manifest.is_file():
        raise SystemExit(f"manifest missing: {manifest}")

    present_names: dict[str, set[str]] = {}
    if uma_root.is_dir():
        for split_dir in uma_root.iterdir():
            if not split_dir.is_dir():
                continue
            names = {f.name for f in split_dir.iterdir() if f.suffix == ".pt"}
            present_names[split_dir.name] = names
            print(f"dir {split_dir.name}: {len(names)} pt files", flush=True)
    else:
        print(f"uma-root missing: {uma_root}", flush=True)

    suffix = f"_{args.model_tag}_odac_l012.pt"
    rows = 0
    gt = 0
    hit = 0
    by_split: Counter[str] = Counter()
    hit_split: Counter[str] = Counter()
    bands: Counter[str] = Counter()
    missing_examples: list[str] = []
    n_max = 0

    with manifest.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "select_key" not in reader.fieldnames:
            raise SystemExit(f"{manifest}: need select_key")
        if "natoms" not in reader.fieldnames:
            raise SystemExit(f"{manifest}: need natoms")
        for row in reader:
            rows += 1
            n = int(float(row["natoms"]))
            n_max = max(n_max, n)
            if n < args.min_atoms:
                continue
            gt += 1
            split = row.get("split") or "train"
            by_split[split] += 1
            bands[_band(n)] += 1
            name = _safe(row["select_key"]) + suffix
            found = name in present_names.get(split, set()) or any(
                name in names for names in present_names.values()
            )
            if found:
                hit += 1
                hit_split[split] += 1
            elif len(missing_examples) < 15:
                missing_examples.append(f"{split} {row['select_key']} N={n}")

    print(f"manifest_rows {rows}")
    print(f"natoms_max {n_max}")
    print(f"n_gt_{args.min_atoms - 1} {gt}")
    print(f"embeds_present {hit}")
    print(f"embeds_missing {gt - hit}")
    print(f"by_split {dict(by_split)}")
    print(f"present_by_split {dict(hit_split)}")
    print(f"bands {dict(bands)}")
    for line in missing_examples:
        print(f"missing {line}")
    return 0 if hit == gt and gt > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
