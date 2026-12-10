#!/usr/bin/env python3
"""Build a halo-chunk cache for Ab32 from a CIF CSV (material_id, cif TEXT, y) - same CSVs as Ab27/Ab31.

The existing Ab27/Ab31 chunk caches hold chunks WITHOUT their neighbouring atoms, so a halo cannot be rebuilt
from them; the CSV (ARC co2_wc: ``data/arc_co2_wc_mean_fd/{train,val}.csv``) is re-decomposed with the same
``sbu.decompose`` / ``extract`` rules. ``--y-stats-from`` copies y_mean / y_std from an existing Ab27/Ab31
chunk cache so the y* standardisation matches the Ab31 co2_wc checkpoint exactly.

  python build_halo_cache.py --csv data/arc_co2_wc_mean_fd/train.csv \
      --y-stats-from after_break/ablation_27_chunk_flow/clouds/chunks_train_co2_wc_mean_fd.pt \
      --out after_break/ablation_32_seq_phys_chunk_cfm/clouds/halo_train_co2_wc.pt --max-chunks-per-cell 8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import halo as H  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cif-col", default="cif")
    ap.add_argument("--y-col", default="y")
    ap.add_argument("--id-col", default="material_id")
    ap.add_argument("--limit", type=int, default=0, help="max cells (0 = all)")
    ap.add_argument("--max-chunks-per-cell", type=int, default=8, help="random subsample of chunks per cell (0 = all)")
    ap.add_argument("--r-halo", type=float, default=H.R_HALO)
    ap.add_argument("--max-halo", type=int, default=H.MAX_HALO)
    ap.add_argument("--n-max", type=int, default=H.N_MAX)
    ap.add_argument("--y-stats-from", type=Path, default=None, help="existing chunk cache whose meta has y_mean/y_std")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop reading cells after this budget and save what exists")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.limit and args.limit > 0:
        df = df.head(args.limit)
    rng = np.random.default_rng(args.seed)
    chunks: list[dict] = []
    n_ok = n_fail = 0
    t0 = time.time()
    for k, r in enumerate(df.itertuples(index=False)):
        if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
            print(f"time budget reached at cell {k}; saving partial cache", flush=True)
            break
        try:
            rd = r._asdict()
            rec, *_ = H.cif_to_record(str(rd[args.cif_col]))
            y = float(rd[args.y_col]) if args.y_col in rd and pd.notna(rd[args.y_col]) else float("nan")
            chunks += H.cell_to_samples(
                rec,
                y=y,
                mid=str(rd.get(args.id_col, k)),
                r_halo=args.r_halo,
                max_halo=args.max_halo,
                n_max=args.n_max,
                max_chunks=args.max_chunks_per_cell,
                rng=rng,
            )
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            if n_fail <= 5:
                print(f"  cell {k} failed: {type(e).__name__}: {str(e)[:100]}", flush=True)
        if (k + 1) % 200 == 0:
            print(f"  cells {k + 1}/{len(df)} chunks={len(chunks)} fail={n_fail} ({time.time() - t0:.0f}s)", flush=True)

    ys = np.array([c["y"] for c in chunks], dtype=np.float64)
    ys = ys[np.isfinite(ys)]
    meta = {
        "csv": str(args.csv),
        "n_cells_ok": n_ok,
        "n_cells_fail": n_fail,
        "n_chunks": len(chunks),
        "r_halo": args.r_halo,
        "max_halo": args.max_halo,
        "n_max": args.n_max,
        "max_chunks_per_cell": args.max_chunks_per_cell,
        "kind_counts": {str(k): int(sum(c["kind"] == k for c in chunks)) for k in (0, 1)},
        "size_active_mean": float(np.mean([len(c["z"]) for c in chunks])) if chunks else 0.0,
        "size_active_p95": float(np.percentile([len(c["z"]) for c in chunks], 95)) if chunks else 0.0,
        "size_halo_mean": float(np.mean([len(c["hz"]) for c in chunks])) if chunks else 0.0,
        "size_halo_p95": float(np.percentile([len(c["hz"]) for c in chunks], 95)) if chunks else 0.0,
    }
    if args.y_stats_from is not None and Path(args.y_stats_from).is_file():
        import torch

        m0 = torch.load(args.y_stats_from, map_location="cpu", weights_only=False).get("meta", {})
        meta["y_mean"], meta["y_std"], meta["y_stats_from"] = float(m0["y_mean"]), float(m0["y_std"]), str(args.y_stats_from)
    else:
        meta["y_mean"] = float(ys.mean()) if ys.size else 0.0
        meta["y_std"] = float(ys.std()) if ys.size > 1 else 1.0
        meta["y_stats_from"] = "this cache"
    import torch

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"chunks": chunks, "meta": meta}, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
