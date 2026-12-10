#!/usr/bin/env python3
"""Extend mof_labels.csv with DAC-relevant derived columns (no DFT).

Adds (when possible):
  co2_up_5k / co2_up_50k   pure-CO2 GCMC at 5 / 50 kPa (mmol/g)
  co2_wc_5_50              working capacity q(50kPa)-q(5kPa)
  h2o_up_5k / h2o_up_50k   same for H2O
  h2o_wc_5_50
  co2_h2o_log_ratio        log1p(co2_up_mean) - log1p(h2o_up_mean)
                           (selectivity proxy; positive → CO2-preferring)

Per-pressure columns need the GCMC scan_cache from build_property_labels.py
(--aggregate-only path). If cache is missing, only co2_h2o_log_ratio is added
from the existing mean columns.

    python after_break/ablation_20_property_flow/derive_extended_labels.py \\
        --labels after_break/ablation_20_property_flow/labels/mof_labels.csv \\
        --frames /path/Nle150/all_frames.csv \\
        --cache  after_break/ablation_20_property_flow/labels/scan_cache \\
        --out    after_break/ablation_20_property_flow/labels/mof_labels_ext.csv
"""
from __future__ import annotations

import argparse
import collections
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

PRESSURES = (5000.0, 10000.0, 20000.0, 50000.0)


def _mean_over(g: dict, kind: str, pressures) -> tuple[float, int]:
    vals = [v for p in pressures for v in g.get((kind, p), [])]
    return (float(np.mean(vals)) if vals else np.nan, len(vals))


def aggregate_gcmc(cache: Path) -> dict[str, dict]:
    """mof -> {('co2'|'h2o', P): [mmol/g, ...]} from scan_cache pickles."""
    gc: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    n = 0
    for f in sorted(cache.glob("gcmc_*.pkl")):
        res = pickle.loads(f.read_bytes())
        n += 1
        for mof, mol, p, temp, nco2, nh2o, mass in res["rows"]:
            if temp != 300.0 or mass <= 0:
                continue
            if mol == 0.0:
                gc[mof][("co2", p)].append(nco2 / mass * 1000.0)
            elif mol == -1.0:
                gc[mof][("h2o", p)].append(nh2o / mass * 1000.0)
    print(f"aggregated {n} gcmc cache files, {len(gc)} MOFs with GCMC rows")
    return gc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="", help="optional all_frames.csv (unused if labels has gen_split)")
    ap.add_argument("--cache", default="", help="scan_cache dir with gcmc_*.pkl")
    args = ap.parse_args()

    df = pd.read_csv(args.labels)
    if "mof_name" not in df.columns:
        raise SystemExit("labels need mof_name")

    # Always: selectivity proxy from means (no cache needed).
    if "co2_up_mean" in df.columns and "h2o_up_mean" in df.columns:
        c = df["co2_up_mean"].clip(lower=0.0)
        h = df["h2o_up_mean"].clip(lower=0.0)
        both = c.notna() & h.notna()
        df["co2_h2o_log_ratio"] = np.nan
        df.loc[both, "co2_h2o_log_ratio"] = np.log1p(c[both]) - np.log1p(h[both])
        print(f"co2_h2o_log_ratio labelled: {int(both.sum())}")

    cache = Path(args.cache) if args.cache else Path(args.labels).parent / "scan_cache"
    if cache.is_dir() and any(cache.glob("gcmc_*.pkl")):
        gc = aggregate_gcmc(cache)
        rows = []
        for mof in df["mof_name"]:
            g = gc.get(mof, {})
            r = {"mof_name": mof}
            for kind in ("co2", "h2o"):
                r[f"{kind}_up_5k"], r[f"n_{kind}_up_5k"] = _mean_over(g, kind, (5000.0,))
                r[f"{kind}_up_50k"], r[f"n_{kind}_up_50k"] = _mean_over(g, kind, (50000.0,))
                q5, _ = r[f"{kind}_up_5k"], r[f"n_{kind}_up_5k"]
                q50 = r[f"{kind}_up_50k"]
                if np.isfinite(q5) and np.isfinite(q50):
                    r[f"{kind}_wc_5_50"] = float(q50 - q5)
                else:
                    r[f"{kind}_wc_5_50"] = np.nan
            rows.append(r)
        extra = pd.DataFrame(rows)
        df = df.drop(columns=[c for c in extra.columns if c != "mof_name" and c in df.columns], errors="ignore")
        df = df.merge(extra, on="mof_name", how="left")
        for col in ("co2_up_5k", "co2_up_50k", "co2_wc_5_50", "h2o_wc_5_50"):
            if col in df.columns:
                print(f"{col} labelled: {int(df[col].notna().sum())}")
    else:
        print(f"no gcmc_*.pkl under {cache}; skipped per-pressure / working-capacity columns")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    cov = {}
    for col in df.columns:
        if col in ("mof_name", "gen_split", "mof_type") or col.startswith("n_"):
            continue
        if "gen_split" in df.columns:
            cov[col] = {
                s: int(df.loc[df.gen_split == s, col].notna().sum())
                for s in ("train", "val", "test")
            }
        else:
            cov[col] = {"all": int(df[col].notna().sum())}
    (out.parent / "label_coverage_ext.json").write_text(json.dumps(cov, indent=2))
    print(f"wrote {out} ({len(df)} rows, {len(df.columns)} cols)")


if __name__ == "__main__":
    main()
