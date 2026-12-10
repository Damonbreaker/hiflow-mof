#!/usr/bin/env python3
"""Fast composition(+N) ridge / HistGBM surrogate for uptake ranking (no GCMC, no GPU).

Trains on labelled train MOFs, reports parent-grouped CV and unseen-parent test MAE
in log1p(mmol/g). Saves a joblib model for optional ranking of generated candidates
when an eSCN critic is not available.

    python after_break/ablation_20_property_flow/train_uptake_surrogate.py \\
        --frames-root baselines/crystalflow/data/odac_nle150 \\
        --labels after_break/ablation_20_property_flow/labels/mof_labels.csv \\
        --property h2o_up_mean --out after_break/ablation_20_property_flow/surrogates/h2o_comp.joblib
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families import parent_id  # noqa: E402

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def bag(formula: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for el, n in _FORMULA_TOKEN.findall(str(formula)):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--property", default="h2o_up_mean")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = pd.read_csv(args.labels).set_index("mof_name")
    y_raw = labels[args.property]
    y = np.log1p(y_raw.clip(lower=0.0)) if "_up_" in args.property else y_raw.astype(float)

    rows = []
    for split in ("train", "val", "test"):
        df = pd.read_csv(Path(args.frames_root) / f"{split}.csv")
        df = df.drop_duplicates("mof_name")
        df["y"] = df["mof_name"].map(y)
        df = df[df["y"].notna()].copy()
        df["parent"] = df["mof_name"].map(parent_id)
        df["split"] = split
        rows.append(df)
    all_df = pd.concat(rows, ignore_index=True)
    bags = [bag(f) for f in all_df["pretty_formula"]]
    vocab = sorted({e for b in bags for e in b})
    idx = {e: i for i, e in enumerate(vocab)}
    X = np.zeros((len(all_df), len(vocab) + 1), dtype=np.float64)
    for r, b in enumerate(bags):
        for e, c in b.items():
            X[r, idx[e]] = c
        X[r, -1] = float(all_df.iloc[r]["natoms"])
    yv = all_df["y"].to_numpy()
    parents = all_df["parent"].to_numpy()
    splits = all_df["split"].to_numpy()

    tr = splits == "train"
    te = splits == "test"
    train_parents = set(parents[tr])
    unseen = te & np.array([p not in train_parents for p in parents])

    models = {
        "ridge": Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=10.0))]),
        "hgb": HistGradientBoostingRegressor(max_depth=4, max_iter=200, random_state=0),
    }
    report = {"property": args.property, "n_train": int(tr.sum()), "vocab": vocab, "models": {}}
    gkf = GroupKFold(n_splits=5)
    best_name, best_mae, best_model = None, 1e9, None
    for name, model in models.items():
        cvs = []
        for a, b in gkf.split(X[tr], yv[tr], parents[tr]):
            model.fit(X[tr][a], yv[tr][a])
            pred = model.predict(X[tr][b])
            cvs.append(float(np.mean(np.abs(pred - yv[tr][b]))))
        model.fit(X[tr], yv[tr])
        pred_te = model.predict(X[te]) if te.any() else np.zeros(0)
        mae_te = float(np.mean(np.abs(pred_te - yv[te]))) if te.any() else None
        mae_un = float(np.mean(np.abs(model.predict(X[unseen]) - yv[unseen]))) if unseen.any() else None
        report["models"][name] = {
            "grouped_cv_mae": float(np.mean(cvs)),
            "test_mae": mae_te,
            "unseen_parent_test_mae": mae_un,
            "train_r2": float(model.score(X[tr], yv[tr])) if hasattr(model, "score") else None,
        }
        print(f"{name}: cvMAE={np.mean(cvs):.3f} testMAE={mae_te} unseenMAE={mae_un}")
        if mae_un is not None and mae_un < best_mae:
            best_name, best_mae, best_model = name, mae_un, model

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "vocab": vocab, "property": args.property, "name": best_name}, out)
    (out.with_suffix(".json")).write_text(json.dumps(report, indent=2))
    print(f"wrote {out} (best={best_name}) and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
