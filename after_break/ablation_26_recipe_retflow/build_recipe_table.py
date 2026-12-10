#!/usr/bin/env python3
"""Build per-crystal recipe table (topology / metal / linker) for recipe retrieval.

Two inputs (pick one):

* ``--csv`` with a ``cif`` column (Ablation-20 property CSVs) — usable before ``train.pt``
* ``--cache`` CrystalFlow ``train.pt`` — aligns exactly with flow graphs

Uses Ablation-21 SBU decomposition + Ablation-23 topology hashing (no MOFid).

    python after_break/ablation_26_recipe_retflow/build_recipe_table.py \\
        --csv data/odac_nle150_prop_h2o_up_mean_fd/train.csv \\
        --out after_break/ablation_26_recipe_retflow/labels/recipe_train.csv
"""
from __future__ import annotations

import argparse
import io
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "after_break" / "ablation_23_block_energy"))
sys.path.insert(0, str(ROOT / "after_break" / "ablation_21_cg_gnn"))

from sbu import decompose  # noqa: E402
import block_energy as be  # noqa: E402


def _cell_from_params(lengths, angles) -> np.ndarray:
    from diffcsp.common.data_utils import lattice_params_to_matrix

    a, b, c = [float(x) for x in lengths]
    alpha, beta, gamma = [float(x) for x in angles]
    return np.asarray(lattice_params_to_matrix(a, b, c, alpha, beta, gamma), dtype=np.float64)


def _fail(mid: str, exc: Exception) -> dict:
    return {
        "material_id": str(mid),
        "topology": "",
        "metal_key": "",
        "primary_metal": 0,
        "linker_set": "",
        "n_nodes": 0,
        "ok": 0,
        "error": f"{type(exc).__name__}: {exc}",
    }


def _ok(mid: str, d: dict) -> dict:
    return {
        "material_id": str(mid),
        "topology": str(d["topology"]),
        "metal_key": ",".join(str(z) for z in d["metal_key"]),
        "primary_metal": int(d["primary_metal"]),
        "linker_set": str(d["linker_set"]),
        "n_nodes": int(d["n_nodes"]),
        "ok": 1,
        "error": "",
    }


def _one_cache(args):
    mid, frac, types, lengths, angles = args
    try:
        cell = _cell_from_params(lengths, angles)
        rec = decompose(
            np.asarray(types, dtype=np.int64),
            np.asarray(frac, dtype=np.float64),
            cell,
        )
        return _ok(mid, be.describe(rec))
    except Exception as exc:  # noqa: BLE001
        return _fail(mid, exc)


def _one_cif(args):
    mid, cif = args
    try:
        from ase.io import read

        atoms = read(io.StringIO(cif), format="cif")
        rec = decompose(
            atoms.get_atomic_numbers(),
            atoms.get_scaled_positions(),
            np.asarray(atoms.cell.array, dtype=np.float64),
        )
        return _ok(mid, be.describe(rec))
    except Exception as exc:  # noqa: BLE001
        return _fail(mid, exc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache", default="", help="CrystalFlow train.pt / val.pt / test.pt")
    ap.add_argument("--csv", default="", help="CSV with material_id + cif (+ optional has_label)")
    ap.add_argument("--labeled-csv", default="", help="optional filter when using --cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=0)
    args = ap.parse_args()
    if bool(args.cache) == bool(args.csv):
        raise SystemExit("pass exactly one of --cache or --csv")

    names: dict[str, str] = {}
    jobs = []
    worker = _one_cache

    if args.csv:
        worker = _one_cif
        table = pd.read_csv(args.csv, dtype={"material_id": str})
        if "has_label" in table.columns:
            table = table[table["has_label"] == 1]
        if "mof_name" in table.columns:
            names = dict(zip(table["material_id"].astype(str), table["mof_name"].astype(str)))
        if args.max_rows:
            table = table.head(args.max_rows)
        if "cif" not in table.columns:
            raise SystemExit(f"{args.csv} needs a cif column")
        jobs = list(zip(table["material_id"].astype(str), table["cif"].astype(str)))
    else:
        cached = torch.load(args.cache, map_location="cpu", weights_only=False)
        keep = None
        if args.labeled_csv:
            table = pd.read_csv(args.labeled_csv, dtype={"material_id": str})
            if "has_label" in table.columns:
                keep = set(table.loc[table["has_label"] == 1, "material_id"].astype(str))
            else:
                keep = set(table["material_id"].astype(str))
            if "mof_name" in table.columns:
                names = dict(zip(table["material_id"].astype(str), table["mof_name"].astype(str)))
        for row in cached:
            mid = str(row["mp_id"])
            if keep is not None and mid not in keep:
                continue
            frac, atom_types, length, angle, _, _, num_atoms, _ = row["graph_arrays"]
            jobs.append((mid, frac, atom_types, length, angle))
            if args.max_rows and len(jobs) >= args.max_rows:
                break

    if args.workers <= 1:
        rows = [worker(j) for j in jobs]
    else:
        rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(worker, j) for j in jobs]
            for fut in as_completed(futs):
                rows.append(fut.result())

    df = pd.DataFrame(rows)
    if names:
        df["mof_name"] = df["material_id"].map(names).fillna("")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    n_ok = int(df["ok"].sum())
    print(f"wrote {out}  rows={len(df)} ok={n_ok} fail={len(df) - n_ok}")
    if n_ok:
        print(
            f"unique topo={df.loc[df.ok == 1, 'topology'].nunique()}  "
            f"metal={df.loc[df.ok == 1, 'metal_key'].nunique()}  "
            f"linker={df.loc[df.ok == 1, 'linker_set'].nunique()}"
        )


if __name__ == "__main__":
    main()
