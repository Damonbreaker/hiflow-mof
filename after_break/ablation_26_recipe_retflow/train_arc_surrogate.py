#!/usr/bin/env python3
"""LEMO-style property surrogate on ARC-MOF tabular descriptors (no CIF).

Trains ridge / MLP regressors for CO2/N2 selectivity and working capacity from
``geometric_properties.csv`` joined to the prepared ARC property table. This is
the fast oracle LEMO uses in spirit (property feedback); MOFid-Transformer can
replace it later when MOFid strings are available.

    python after_break/ablation_26_recipe_retflow/train_arc_surrogate.py \\
        --arc-dir .../data/arc_mof \\
        --labels .../labels/arc_postcomb_vsa.csv \\
        --target log_co2_n2_selectivity \\
        --out .../labels/arc_surrogate_selectivity.pt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arc-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--target", default="log_co2_n2_selectivity")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = pd.read_csv(args.labels)
    if args.target not in labels.columns:
        raise SystemExit(f"{args.target} not in {list(labels.columns)}")
    geo = pd.read_csv(Path(args.arc_dir) / "geometric_properties.csv")
    id_candidates = [c for c in geo.columns if "name" in c.lower() or c.lower() == "mof"]
    gid = id_candidates[0] if id_candidates else geo.columns[0]
    geo = geo.rename(columns={gid: "mof_name"})
    geo["mof_name"] = geo["mof_name"].astype(str)
    labels["mof_name"] = labels["mof_name"].astype(str)

    num_cols = [
        c for c in geo.columns
        if c != "mof_name" and pd.api.types.is_numeric_dtype(geo[c])
    ]
    merged = labels.merge(geo[["mof_name", *num_cols]], on="mof_name", how="inner")
    y = merged[args.target].to_numpy(dtype=np.float64)
    ok = np.isfinite(y)
    X = merged.loc[ok, num_cols].to_numpy(dtype=np.float64)
    y = y[ok]
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"n={len(y)} features={X.shape[1]} target={args.target}")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    model = RidgeCV(alphas=np.logspace(-3, 3, 13))
    model.fit(Xtr_s, ytr)
    pred = model.predict(Xte_s)
    ss_res = float(np.sum((yte - pred) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2)) or 1.0
    r2 = 1.0 - ss_res / ss_tot
    mae = float(np.mean(np.abs(yte - pred)))
    print(f"held-out R2={r2:.4f} MAE={mae:.4f}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "target": args.target,
            "feature_columns": num_cols,
            "scaler_mean": scaler.mean_,
            "scaler_scale": scaler.scale_,
            "coef": model.coef_,
            "intercept": float(model.intercept_),
            "alpha": float(model.alpha_),
            "r2": r2,
            "mae": mae,
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
        },
        out,
    )
    meta = {"r2": r2, "mae": mae, "target": args.target, "n": int(len(y))}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
