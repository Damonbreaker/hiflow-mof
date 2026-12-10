"""Audit parent-family leakage across the MOF-level train/val/test split.

    python after_break/ablation_20_property_flow/audit_parent_leakage.py \\
        --frames /path/Nle150/all_frames.csv \\
        --out after_break/ablation_20_property_flow/labels/parent_audit.json

``--frames`` needs ``mof_name`` and ``gen_split``. Reports, per split, how many
MOFs have a parent that also has a MOF in another split, and writes
``mof_name -> seen_parent`` flags (``--flags-csv``) used to stratify results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families import parent_id  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--flags-csv", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.frames, usecols=["mof_name", "gen_split"])
    mof = df.drop_duplicates("mof_name").copy()
    mof["parent"] = mof["mof_name"].map(parent_id)
    train_parents = set(mof.loc[mof.gen_split == "train", "parent"])
    mof["parent_in_train"] = mof["parent"].isin(train_parents)

    report = {"n_mofs": int(len(mof)), "n_parents": int(mof["parent"].nunique())}
    for split in ("train", "val", "test"):
        sub = mof[mof.gen_split == split]
        entry = {
            "n_mofs": int(len(sub)),
            "n_parents": int(sub["parent"].nunique()),
        }
        if split != "train":
            entry["mofs_with_parent_in_train"] = int(sub["parent_in_train"].sum())
            entry["frac_with_parent_in_train"] = float(sub["parent_in_train"].mean())
        report[split] = entry
    sizes = mof.groupby("parent").size()
    report["family_size_hist"] = {
        str(k): int(v) for k, v in sizes.value_counts().sort_index().items()
    }
    report["parents_split_across_splits"] = int(
        (mof.groupby("parent")["gen_split"].nunique() > 1).sum()
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if args.flags_csv:
        mof[["mof_name", "parent", "gen_split", "parent_in_train"]].to_csv(
            args.flags_csv, index=False
        )
        print("wrote", args.flags_csv)


if __name__ == "__main__":
    main()
