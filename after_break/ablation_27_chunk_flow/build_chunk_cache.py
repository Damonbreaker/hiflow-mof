#!/usr/bin/env python3
"""Extract SBU chunks from ODAC (or property) CSVs into a torch cache.

Usage:
  python build_chunk_cache.py \\
    --csv data/odac_nle150_prop_h2o_up_mean_fd/train.csv \\
    --labels after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \\
    --prop h2o_up_mean \\
    --out after_break/ablation_27_chunk_flow/clouds/chunks_train_h2o.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "after_break" / "ablation_21_cg_gnn"))

from chunks import (  # noqa: E402
    build_cell_record,
    cell_from_cif,
    chunk_to_dict,
    extract_chunks,
)


def load_prop_map(labels: Path | None, prop: str) -> dict[str, float]:
    if labels is None or not labels.is_file():
        return {}
    df = pd.read_csv(labels)
    key = "mof_name" if "mof_name" in df.columns else "material_id"
    if prop not in df.columns:
        raise SystemExit(f"property '{prop}' not in {labels}; cols={list(df.columns)[:20]}")
    out = {}
    for _, r in df.iterrows():
        v = r[prop]
        if pd.isna(v):
            continue
        out[str(r[key])] = float(v)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--prop", type=str, default="h2o_up_mean")
    ap.add_argument("--n-min", type=int, default=1)
    ap.add_argument("--n-max", type=int, default=40)
    ap.add_argument("--drop-guest", action="store_true", default=True)
    ap.add_argument("--keep-guest", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    drop_guest = not args.keep_guest

    df = pd.read_csv(args.csv)
    if args.limit and args.limit > 0:
        df = df.head(args.limit)
    prop_map = load_prop_map(args.labels, args.prop)

    chunks = []
    n_cells = 0
    n_fail = 0
    sizes = []
    kinds_count = {0: 0, 1: 0, 2: 0}
    ys = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"chunks:{args.csv.name}"):
        mid = str(row.get("material_id", ""))
        name = str(row.get("mof_name", mid))
        y = prop_map.get(name, prop_map.get(mid, float("nan")))
        if "energy_total" in row and not np.isfinite(y) and args.prop in ("energy_total", "energy"):
            y = float(row["energy_total"])
        try:
            Z, frac, cell = cell_from_cif(str(row["cif"]))
            rec = build_cell_record(Z, frac, cell, material_id=mid, mof_name=name, y=y)
            chs = extract_chunks(rec, drop_guest=drop_guest, n_min=args.n_min, n_max=args.n_max)
        except Exception:
            n_fail += 1
            continue
        n_cells += 1
        for ch in chs:
            chunks.append(chunk_to_dict(ch))
            sizes.append(ch.n)
            kinds_count[ch.kind] = kinds_count.get(ch.kind, 0) + 1
            if np.isfinite(ch.y):
                ys.append(float(ch.y))

    ys_arr = np.asarray(ys, dtype=np.float64) if ys else np.zeros(0)
    meta = {
        "csv": str(args.csv),
        "labels": str(args.labels) if args.labels else None,
        "prop": args.prop,
        "n_cells_ok": n_cells,
        "n_cells_fail": n_fail,
        "n_chunks": len(chunks),
        "n_min": args.n_min,
        "n_max": args.n_max,
        "drop_guest": drop_guest,
        "kind_counts": {str(k): int(v) for k, v in kinds_count.items()},
        "size_mean": float(np.mean(sizes)) if sizes else 0.0,
        "size_p50": float(np.median(sizes)) if sizes else 0.0,
        "size_p95": float(np.percentile(sizes, 95)) if sizes else 0.0,
        "y_mean": float(ys_arr.mean()) if len(ys_arr) else 0.0,
        "y_std": float(ys_arr.std()) if len(ys_arr) else 1.0,
        "y_n": int(len(ys_arr)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"chunks": chunks, "meta": meta}, args.out)
    (args.out.with_suffix(".json")).write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
