#!/usr/bin/env python3
"""Diagnose Ab30 pred CSV: linker_ok vs order, copy-neighbour rates, sample rows.

  python diagnose_pred_csv.py --pred-csv results/pred_translator_co2_wc.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def canon_linker(s: str) -> str:
    return "|".join(sorted(x for x in str(s).split("|") if x and x != "none"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-csv", type=Path, required=True)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    df = pd.read_csv(args.pred_csv)
    if "neigh_mofid" not in df.columns and "ar_mofid" in df.columns:
        df["neigh_mofid"] = df["ar_mofid"]  # fallback; may not be neighbour

    parts = df["neigh_mofid"].astype(str).str.split(";;", n=2, expand=True)
    if parts.shape[1] >= 3:
        df["neigh_metal"] = parts[0]
        df["neigh_linker"] = parts[1]
        df["neigh_topo"] = parts[2]
    else:
        df["neigh_metal"] = df["neigh_linker"] = df["neigh_topo"] = ""

    n = max(len(df), 1)
    canon_linker_ok = (
        df["true_linker_set"].map(canon_linker) == df["pred_linker_set"].map(canon_linker)
    ).mean()
    raw_linker = float(df["linker_ok"].mean()) if "linker_ok" in df.columns else float("nan")

    summary = {
        "n": int(len(df)),
        "exact_recipe": float(df["exact_recipe"].mean()) if "exact_recipe" in df.columns else None,
        "metal_ok": float(df["metal_ok"].mean()) if "metal_ok" in df.columns else None,
        "linker_ok_raw": raw_linker,
        "linker_ok_canonical_order": float(canon_linker_ok),
        "linker_order_mismatch_only": float(canon_linker_ok - (raw_linker if raw_linker == raw_linker else 0.0)),
        "topo_ok": float(df["topo_ok"].mean()) if "topo_ok" in df.columns else None,
        "copy_neighbour_rate": float((df["pred_mofid"].astype(str) == df["neigh_mofid"].astype(str)).mean()),
        "pred_metal_eq_neigh": float((df["pred_metal_key"].astype(str) == df["neigh_metal"].astype(str)).mean()),
        "pred_linker_eq_neigh": float((df["pred_linker_set"].astype(str) == df["neigh_linker"].astype(str)).mean()),
        "pred_topo_eq_neigh": float((df["pred_topology"].astype(str) == df["neigh_topo"].astype(str)).mean()),
        "unique_pred_rate": float(df["pred_mofid"].nunique() / n),
        "unique_preds": int(df["pred_mofid"].nunique()),
    }
    print(json.dumps(summary, indent=2))

    cols = [
        c
        for c in (
            "query_id",
            "y",
            "true_metal_key",
            "true_linker_set",
            "true_topology",
            "pred_metal_key",
            "pred_linker_set",
            "pred_topology",
            "neigh_metal",
            "neigh_linker",
            "neigh_topo",
            "exact_recipe",
            "linker_ok",
        )
        if c in df.columns
    ]
    print("\n=== first samples ===")
    print(df[cols].head(args.n_samples).to_string(index=False))
    print("\n=== copy-neighbour samples ===")
    cp = df[df["pred_mofid"].astype(str) == df["neigh_mofid"].astype(str)]
    print(cp[cols].head(args.n_samples).to_string(index=False) if len(cp) else "(none)")
    print("\n=== non-copy samples ===")
    nc = df[df["pred_mofid"].astype(str) != df["neigh_mofid"].astype(str)]
    print(nc[cols].head(args.n_samples).to_string(index=False) if len(nc) else "(none)")

    if args.out_json:
        args.out_json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
