#!/usr/bin/env python3
"""Index ODAC frames with N>150 whose MOF is absent from the N<=150 set.

The N<=150 run already owns 2020 MOFs. Frames of those MOFs stay out, so a
later comparison does not train on a second cell of a MOF the small-cell
model has seen. Split is 60/20/20 by mof_name, seed 42, same rule as
build_odac_Nle150_splits.py.

Writes frame_index/{train,val,test}.csv (no CIF) and meta.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fairchem-root",
        type=Path,
        default=Path("/media/user/New/Jatin/fairhcem_dataset_filtered"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("after_break/ablation_8_gt150/frame_index"),
    )
    p.add_argument("--n-min", type=int, default=151)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.60, 0.20, 0.20))
    args = p.parse_args()

    root = args.fairchem_root.expanduser().resolve()
    man = pd.read_csv(root / "odac25_per_traj_combined" / "manifest.csv")
    comp = pd.read_csv(root / "odac25_per_traj_screening" / "structure_atom_composition.csv")
    held = set(
        pd.read_csv(root / "odac25_categories" / "Nle150" / "mof_split_map.csv")["mof_name"]
    )
    keep_cols = [
        c
        for c in (
            "select_key",
            "formula",
            "elements",
            "reduced_formula",
            "n_element_types",
        )
        if c in comp.columns
    ]
    df = man.merge(comp[keep_cols], on="select_key", how="left")
    df["natoms"] = df["natoms"].astype(int)
    df["energy"] = df["energy"].astype(float)

    large = df[df["natoms"] >= args.n_min].copy()
    shared = large[large["mof_name"].isin(held)]
    sub = large[~large["mof_name"].isin(held)].copy()

    mofs = np.array(sorted(sub["mof_name"].unique()))
    rng = np.random.default_rng(args.seed)
    rng.shuffle(mofs)
    n = len(mofs)
    n_train = int(round(n * args.ratios[0]))
    n_val = int(round(n * args.ratios[1]))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1)
    train_m = set(mofs[:n_train])
    val_m = set(mofs[n_train : n_train + n_val])
    test_m = set(mofs[n_train + n_val :])

    def assign(name: str) -> str:
        if name in train_m:
            return "train"
        if name in val_m:
            return "val"
        return "test"

    sub["gen_split"] = sub["mof_name"].map(assign)
    cols = [
        c
        for c in (
            "gen_split",
            "split",
            "select_key",
            "mof_name",
            "sid",
            "fid",
            "natoms",
            "energy",
            "mof_type",
            "xyz_name",
            "xyz_rel",
            "formula",
            "elements",
            "reduced_formula",
            "n_element_types",
        )
        if c in sub.columns
    ]
    out = args.out_dir.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    sub[cols].to_csv(out / "all_frames.csv", index=False)
    counts = {}
    for sp, names in ("train", train_m), ("val", val_m), ("test", test_m):
        part = sub.loc[sub.gen_split == sp, cols]
        part.to_csv(out / f"{sp}.csv", index=False)
        counts[sp] = {"frames": int(len(part)), "mofs": len(names)}

    train = sub[sub.gen_split == "train"]
    e = train["energy"].to_numpy()
    vc = train["natoms"].value_counts()
    meta = {
        "filter": f"natoms >= {args.n_min} and mof_name not in Nle150",
        "seed": args.seed,
        "ratios": {"train": args.ratios[0], "val": args.ratios[1], "test": args.ratios[2]},
        "dropped_shared_mof_frames": int(len(shared)),
        "dropped_shared_mofs": int(shared["mof_name"].nunique()),
        "counts": counts,
        "natoms_min": int(sub["natoms"].min()),
        "natoms_max": int(sub["natoms"].max()),
        "natoms_median": float(sub["natoms"].median()),
        "energy_total_mean_train": float(e.mean()),
        "energy_total_std_train": float(e.std(ddof=0)),
        "train_n_with_one_frame": int((vc == 1).sum()),
        "train_n_with_at_least_two": int((vc >= 2).sum()),
        "train_frames_with_a_same_n_partner": int(vc[vc >= 2].sum()),
        "out": str(out),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
