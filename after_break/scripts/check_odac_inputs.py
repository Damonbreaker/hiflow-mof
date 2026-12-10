"""Preflight for the sequential ODAC runs: structures, atom counts, UMA caches.

    python after_break/scripts/check_odac_inputs.py \
        --data-root data/odac_nle150 \
        --embed-root outputs/uma_embeddings/odac_nle150 [--load-embeddings]

Checks the CSVs exist and reports split sizes and atom-count range, verifies
N <= n_max and prints the bitwise head width (unsigned, no sign bit). The
embedding files are only stat()-ed unless ``--load-embeddings`` is given
(train is several GB); then material_id coverage and per-row shapes are checked.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

from cdvae.pl_modules.n_predict import _num_bits_for_range

SPLITS = ("train", "val", "test")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--embed-root", required=True)
    parser.add_argument("--n-min", type=int, default=1)
    parser.add_argument("--n-max", type=int, default=150)
    parser.add_argument("--load-embeddings", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    embed_root = Path(args.embed_root)
    ok = True
    frames = {}
    for split in SPLITS:
        csv = data_root / f"{split}.csv"
        emb = embed_root / f"{split}_uma_l012.pt"
        if not csv.is_file():
            print(f"MISSING structures: {csv}")
            ok = False
            continue
        if not emb.is_file():
            print(f"MISSING UMA cache:  {emb}")
            ok = False
        df = pd.read_csv(csv, usecols=["material_id", "natoms", "mof_name"])
        frames[split] = df
        n = df["natoms"]
        size_gb = emb.stat().st_size / 1e9 if emb.is_file() else float("nan")
        print(
            f"{split:5s}: {len(df):6d} structures, {df['mof_name'].nunique():5d} MOFs, "
            f"N min/median/max = {n.min()}/{n.median():.0f}/{n.max()}, "
            f"UMA cache {size_gb:.2f} GB"
        )
        if n.max() > args.n_max or n.min() < args.n_min:
            print(f"  ERROR: atom count outside [{args.n_min}, {args.n_max}]")
            ok = False

    if "train" in frames and "val" in frames:
        shared = set(frames["train"]["mof_name"]) & set(frames["val"]["mof_name"])
        print(f"MOFs shared between train and val: {len(shared)}")

    n_bits = _num_bits_for_range(args.n_min, args.n_max)
    print(
        f"bitwise N head: {n_bits} unsigned bits encode N-{args.n_min} in "
        f"[0, {2 ** n_bits - 1}] (N up to {args.n_min + 2 ** n_bits - 1}, "
        f"predictions clamped to {args.n_max}); no sign bit"
    )

    if args.load_embeddings:
        for split, df in frames.items():
            emb = embed_root / f"{split}_uma_l012.pt"
            if not emb.is_file():
                continue
            payload = torch.load(emb, map_location="cpu", weights_only=False)
            ids = [str(m) for m in payload["material_ids"]]
            index = dict(zip(ids, payload["node_embeddings"]))
            missing = [m for m in df["material_id"].astype(str) if m not in index]
            bad_shape = [
                m
                for m, n in zip(df["material_id"].astype(str), df["natoms"])
                if m in index and tuple(index[m].shape) != (int(n), 384)
            ]
            print(
                f"{split:5s} cache: {len(ids)} entries, feature_dim="
                f"{payload.get('feature_dim')}, missing ids={len(missing)}, "
                f"shape mismatches={len(bad_shape)}"
            )
            if missing or bad_shape:
                ok = False
            del payload, index

    print("PREFLIGHT OK" if ok else "PREFLIGHT FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
