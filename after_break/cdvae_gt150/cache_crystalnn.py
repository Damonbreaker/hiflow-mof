#!/usr/bin/env python3
"""Build the CDVAE CrystalNN cache for ODAC N>150, one crystal at a time.

CDVAE keeps every graph in memory and writes nothing until the whole split
returns. The 48-hour job was killed at crystal 56832 of 58291, so that work
is gone. This script writes ``{index:06d}.pt`` as each crystal finishes and
skips files already present, so a resubmit continues.

The dict is the same object ``preprocess`` returns. ``CrystDataset`` still
adds ``scaled_lattice`` itself.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from multiprocessing import get_context
from pathlib import Path

import pandas as pd


def _build(task):
    index, material_id, cif, prop_name, prop_value, niggli, primitive, graph_method, out_path = task
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from cdvae.common.data_utils import build_crystal, build_crystal_graph
    import torch

    crystal = build_crystal(cif, niggli=niggli, primitive=primitive)
    graph_arrays = build_crystal_graph(crystal, graph_method)
    result = {
        "mp_id": material_id,
        "cif": cif,
        "graph_arrays": graph_arrays,
        prop_name: prop_value,
    }
    tmp = out_path + ".tmp"
    torch.save(result, tmp)
    os.replace(tmp, out_path)
    return index, ""


def _cache_one(csv_path: Path, out_dir: Path, workers: int, prop: str) -> None:
    df = pd.read_csv(csv_path)
    if prop not in df.columns:
        raise SystemExit(f"{csv_path} has no column {prop}")
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(df)
    pending = []
    for index in range(n):
        dest = out_dir / f"{index:06d}.pt"
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        row = df.iloc[index]
        pending.append(
            (
                index,
                str(row["material_id"]),
                str(row["cif"]),
                prop,
                float(row[prop]),
                True,
                False,
                "crystalnn",
                str(dest),
            )
        )
    print(f"{csv_path.name}: {n - len(pending)}/{n} already cached, {len(pending)} left", flush=True)
    failures = []
    if pending:
        ctx = get_context("fork")
        with ctx.Pool(processes=workers, maxtasksperchild=8) as pool:
            for done, (index, err) in enumerate(pool.imap_unordered(_safe, pending, chunksize=1), start=1):
                if err:
                    failures.append((index, err))
                    print(f"FAIL {csv_path.name} index {index}: {err.splitlines()[-1]}", flush=True)
                if done % 100 == 0 or done == len(pending):
                    print(f"{csv_path.name}: finished {done}/{len(pending)} this run", flush=True)
    missing = [i for i in range(n) if not (out_dir / f"{i:06d}.pt").is_file()]
    if failures or missing:
        print(f"{csv_path.name}: incomplete, failures={len(failures)} missing={len(missing)}", flush=True)
        raise SystemExit(1)
    (out_dir / "COMPLETE").write_text(f"{n}\n")
    print(f"{csv_path.name}: COMPLETE {n}", flush=True)


def _safe(task):
    try:
        return _build(task)
    except Exception:
        return task[0], traceback.format_exc()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data-dir", required=True, help="Directory with train.csv, val.csv, test.csv")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--split", required=True, choices=("train", "val", "test", "all"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--prop", default="formation_energy_per_atom")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    for split in splits:
        csv_path = data_dir / f"{split}.csv"
        if not csv_path.is_file():
            raise SystemExit(f"missing {csv_path}")
        _cache_one(csv_path, cache_dir / split, args.workers, args.prop)
    print("cache step done", flush=True)


if __name__ == "__main__":
    main()
