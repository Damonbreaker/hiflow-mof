"""Turn the Ablation-7 ODAC CSVs into a property-conditioned dataset.

The Ablation-7 stack conditions on ``energy_total = row[prop] * natoms``. Writing
``formation_energy_per_atom = y / natoms`` therefore makes the scalar condition
equal to any per-MOF property ``y`` with no change to the model code (the
column keeps its old name; it is only the carrier). ``energy_total`` is also
set to ``y`` so the property cloud, the critic and the query CSVs agree.

    python after_break/ablation_20_property_flow/make_property_dataset.py \\
        --src-root data/odac_nle150 \\
        --labels after_break/ablation_20_property_flow/labels/mof_labels.csv \\
        --property co2_up_20k \\
        --out-root data/odac_nle150_prop_co2

Outputs in ``--out-root``:

``{train,val,test}.csv``   same columns + ``has_label``, ``parent``, ``prop_y``
``queries_{val,test}.csv`` one row per labelled MOF: material_id, energy_total
                           (= y), natoms, mof_name, parent, parent_in_train
``property_stats.json``    mean / std over labelled train frames (Hydra overrides); labels are
                           log1p-transformed for uptakes (``--transform``), so every error
                           reported downstream is in log1p(mmol/g)

Unlabeled train frames: ``--missing null`` keeps them with ``has_label=0``
(imputed with the train mean; the flow sends them down the classifier-free null
branch and the critic ignores them). ``--missing drop`` removes them. Val/test
frames without a label are always removed.

``--family-disjoint`` removes every train MOF whose parent also has a MOF in
val or test: an unseen-prototype evaluation in the sense of the
prototype-dependence benchmark, without re-splitting (UMA caches stay valid).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families import parent_id  # noqa: E402

SPLITS = ("train", "val", "test")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--property", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--missing", choices=("null", "drop"), default="null")
    ap.add_argument("--family-disjoint", action="store_true")
    ap.add_argument("--min-snapshots", type=int, default=1,
                    help="GCMC labels backed by fewer snapshots/frames are treated as missing")
    ap.add_argument("--transform", choices=("auto", "none", "log1p"), default="auto",
                    help="auto: log1p for uptake labels (heavy right tail, max 12 vs median 1 "
                         "mmol/g would sit far outside the +-4 sigma Gaussian basis), none otherwise")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, out = Path(args.src_root), Path(args.out_root)
    labels = pd.read_csv(args.labels)
    if args.property not in labels.columns:
        raise SystemExit(f"{args.property} not in {args.labels}: {list(labels.columns)}")
    counts = {
        "co2_up_20k": "n_co2_up_20k", "co2_up_mean": "n_co2_up_mean",
        "co2_up_5k": "n_co2_up_5k", "co2_up_50k": "n_co2_up_50k",
        "h2o_up_mean": "n_h2o_up_mean", "h2o_up_5k": "n_h2o_up_5k",
        "h2o_up_50k": "n_h2o_up_50k",
        "eads_co2_min": "n_eads_co2", "eads_co2_mean": "n_eads_co2",
        "eads_h2o_min": "n_eads_h2o", "eads_h2o_mean": "n_eads_h2o",
    }
    y_by_mof = labels.set_index("mof_name")[args.property].copy()
    n_col = counts.get(args.property)
    if n_col is not None and n_col in labels.columns:
        few = labels.set_index("mof_name")[n_col] < args.min_snapshots
        y_by_mof[few] = np.nan

    transform = args.transform
    if transform == "auto":
        if "_up_" in args.property or "_wc_" in args.property:
            transform = "log1p"
        else:
            transform = "none"  # eads_*, *_log_ratio
    if transform == "log1p":
        y_by_mof = np.log1p(y_by_mof.clip(lower=0.0))
    print(f"label transform: {transform}")

    frames = {s: pd.read_csv(src / f"{s}.csv") for s in SPLITS}
    for s, df in frames.items():
        df["parent"] = df["mof_name"].map(parent_id)
        df["prop_y"] = df["mof_name"].map(y_by_mof)
        df["has_label"] = df["prop_y"].notna().astype(int)

    parents = {s: set(frames[s]["parent"]) for s in SPLITS}
    if args.family_disjoint:
        held = parents["val"] | parents["test"]
        before = frames["train"]["mof_name"].nunique()
        frames["train"] = frames["train"][~frames["train"]["parent"].isin(held)].copy()
        print(f"family-disjoint: train MOFs {before} -> {frames['train']['mof_name'].nunique()}")
    train_parents = set(frames["train"]["parent"])

    for s in ("val", "test"):
        frames[s] = frames[s][frames[s]["has_label"] == 1].copy()
    if args.missing == "drop":
        frames["train"] = frames["train"][frames["train"]["has_label"] == 1].copy()

    lab = frames["train"][frames["train"]["has_label"] == 1]
    if lab.empty:
        raise SystemExit("no labelled train frames")
    mean, std = float(lab["prop_y"].mean()), float(lab["prop_y"].std())
    frames["train"].loc[frames["train"]["has_label"] == 0, "prop_y"] = mean

    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    summary = {"property": args.property, "missing": args.missing,
               "family_disjoint": bool(args.family_disjoint)}
    # Keep the original DFT total energy so generation can retrieve by energy while
    # conditioning the flow on the uptake property (energy_total carrier = y).
    dft_by_mid = {}
    for s in SPLITS:
        src_df = pd.read_csv(src / f"{s}.csv", usecols=["material_id", "energy_total"])
        for mid, e in zip(src_df["material_id"].astype(str), src_df["energy_total"]):
            dft_by_mid[str(mid)] = float(e)

    for s in SPLITS:
        df = frames[s].copy()
        y = df["prop_y"].astype(float)
        df["dft_energy_total"] = df["material_id"].astype(str).map(dft_by_mid)
        df["energy_total"] = y
        df["formation_energy_per_atom"] = y / df["natoms"].astype(float)
        df.to_csv(out / f"{s}.csv", index=False)
        summary[s] = {
            "frames": int(len(df)),
            "mofs": int(df["mof_name"].nunique()),
            "labelled_frames": int(df["has_label"].sum()),
        }
        if s != "train":
            one = df.sample(frac=1.0, random_state=int(rng.integers(1 << 31)))
            one = one.drop_duplicates("mof_name").copy()
            one["parent_in_train"] = one["parent"].isin(train_parents).astype(int)
            # energy_total = property y (flow condition); retrieval_energy = DFT E
            one["retrieval_energy"] = one["dft_energy_total"]
            cols = ["material_id", "energy_total", "retrieval_energy", "natoms", "mof_name", "parent",
                    "parent_in_train"]
            if "mof_type" in one.columns:
                cols.append("mof_type")
            one[cols].to_csv(out / f"queries_{s}.csv", index=False)
            summary[s]["query_mofs"] = int(len(one))
            summary[s]["query_parent_in_train"] = int(one["parent_in_train"].sum())

    stats = {
        "property": args.property,
        "transform": transform,
        "mean": mean,
        "std": std,
        "n_labelled_train_frames": int(len(lab)),
        "hydra_overrides": (
            f"model.energy_total_mean={mean:.6f} model.energy_total_std={std:.6f}"
        ),
    }
    (out / "property_stats.json").write_text(json.dumps(stats, indent=2))
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    # Stale caches would silently keep the old property.
    for s in SPLITS:
        (out / f"{s}.pt").unlink(missing_ok=True)
    print(json.dumps({**summary, "stats": stats}, indent=2))


if __name__ == "__main__":
    main()
