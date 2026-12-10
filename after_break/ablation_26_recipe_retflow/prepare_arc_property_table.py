#!/usr/bin/env python3
"""Build a LEMO-style ARC-MOF property table (selectivity + working capacity).

Reads Zenodo ``overall_process.csv`` (+ optional topology list) and writes a
clean CSV for surrogate training / future MOFid alignment.

    python after_break/ablation_26_recipe_retflow/prepare_arc_property_table.py \\
        --arc-dir after_break/ablation_26_recipe_retflow/data/arc_mof \\
        --out after_break/ablation_26_recipe_retflow/labels/arc_postcomb_vsa.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _pick_col(cols, substrings: list[str]) -> str | None:
    low = {c: c.lower() for c in cols}
    for c, lc in low.items():
        if all(s.lower() in lc for s in substrings):
            return c
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arc-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--process-substr", default="post", help="filter process name")
    args = ap.parse_args()

    arc = Path(args.arc_dir)
    proc = pd.read_csv(arc / "overall_process.csv")
    print(f"overall_process columns ({len(proc.columns)}): {list(proc.columns)[:12]}...")

    # Heuristic column detection (ARC-MOF schema varies slightly by version).
    id_col = _pick_col(proc.columns, ["name"]) or _pick_col(proc.columns, ["mof"]) or proc.columns[0]
    sel_col = (
        _pick_col(proc.columns, ["select", "co2"])
        or _pick_col(proc.columns, ["selectivity"])
        or _pick_col(proc.columns, ["sel"])
    )
    wc_col = (
        _pick_col(proc.columns, ["working", "co2"])
        or _pick_col(proc.columns, ["working_capacity"])
        or _pick_col(proc.columns, ["wc"])
    )
    process_col = _pick_col(proc.columns, ["process"]) or _pick_col(proc.columns, ["condition"])

    print(f"id={id_col}  selectivity={sel_col}  working_capacity={wc_col}  process={process_col}")
    df = proc.copy()
    if process_col is not None:
        mask = df[process_col].astype(str).str.lower().str.contains(args.process_substr.lower())
        # also keep rows that look like post-combustion VSA even if process name differs
        if mask.sum() == 0:
            print(f"no rows matched process~{args.process_substr}; keeping all")
        else:
            df = df[mask].copy()
            print(f"filtered process~{args.process_substr}: {len(df)} rows")

    out = pd.DataFrame({"mof_name": df[id_col].astype(str)})
    if sel_col:
        out["co2_n2_selectivity"] = pd.to_numeric(df[sel_col], errors="coerce")
        out["log_co2_n2_selectivity"] = np.log1p(out["co2_n2_selectivity"].clip(lower=0))
    if wc_col:
        out["co2_working_capacity"] = pd.to_numeric(df[wc_col], errors="coerce")
        out["log_co2_wc"] = np.log1p(out["co2_working_capacity"].clip(lower=0))

    topo_path = arc / "all_topology_lists.csv"
    if topo_path.is_file():
        topo = pd.read_csv(topo_path)
        tid = _pick_col(topo.columns, ["name"]) or _pick_col(topo.columns, ["mof"]) or topo.columns[0]
        tcol = _pick_col(topo.columns, ["topo"]) or _pick_col(topo.columns, ["net"])
        if tcol:
            topo = topo[[tid, tcol]].drop_duplicates(tid)
            topo.columns = ["mof_name", "topology"]
            topo["mof_name"] = topo["mof_name"].astype(str)
            out = out.merge(topo, on="mof_name", how="left")

    out = out.dropna(subset=[c for c in out.columns if c.startswith("co2") or c.startswith("log_")], how="all")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}  n={len(out)}  cols={list(out.columns)}")


if __name__ == "__main__":
    main()
