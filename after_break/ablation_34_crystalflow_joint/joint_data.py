"""Joint (A, X) halo-chunk cache + dataset for Ablation 34.

Cache = Ab32 halo samples (``halo.sample_dict``) + per-atom site class / parent geometry:
    cls  (n_act,) int8     site class of each ACTIVE atom (elements.py)
    pvec (n_act,3) f32     vector atom -> bonded parent for terminal monovalent sites (0 otherwise)
    pz   (n_act,)  int16   atomic number of that parent (0 if none)
plus ``meta['cells']``: one record per source cell (cell matrix, composition counts, n_atoms, y) used by the optional
6D lattice flow (``--flow-lattice``). Source: ARC-MOF CIFs from the ARCMOF zip, ids/labels from the Ab29 label CSV
(``mofid_arc_co2_wc_train.csv``) -- read-only.

  python joint_data.py build --split train --limit 10 --out clouds/joint_smoke_train.pt         # dry run: 10 MOFs
  python joint_data.py build --split train --max-chunks-per-cell 8 --out clouds/joint_train.pt   # PRAGYA (full)
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
A32 = AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm"
for _p in (A32, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import elements as E  # noqa: E402
import halo as H  # noqa: E402
import sandbox as SB  # noqa: E402
from halo_data import HaloChunkDataset, collate_halo  # noqa: E402

DEFAULT_ZIP = Path("/media/user/New/Jatin/phd/obj1/ARCMOF_20230516.zip")
LABELS = AFTER_BREAK / "ablation_29_arc_moformer_jepa" / "labels"


def _stem_map(z: zipfile.ZipFile) -> dict[str, str]:
    return {Path(n).stem: n for n in z.namelist() if n.endswith(".cif")}


def cell_samples(
    cif_text: str,
    *,
    y: float,
    mid: str,
    r_halo: float = H.R_HALO,
    max_halo: int = H.MAX_HALO,
    n_max: int = H.N_MAX,
    include_single_metals: bool = True,
    max_chunks: int = 0,
    max_metal_chunks: int = 4,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict], dict]:
    """All trainable chunks of one cell with joint-flow annotations. Returns (samples, cell_record)."""
    from ase.io import read

    atoms = read(io.StringIO(cif_text), format="cif")
    rec, Z, frac, cell = H.cif_to_record(cif_text)
    cls, parent, pvec = E.classify_atoms(atoms)
    assert len(cls) == len(rec.atom_types), "atom order mismatch between ase and SBU decomposition"
    rng = rng or np.random.default_rng(0)
    ids_m = H.chunk_ids(rec, "metal", n_max, n_min=1 if include_single_metals else None)
    ids_l = H.chunk_ids(rec, "linker", n_max)
    # metals carry the isovalent-swap sites and are few per cell, so they get their own quota (not crowded out by linkers)
    if max_metal_chunks and len(ids_m) > max_metal_chunks:
        ids_m = sorted(rng.choice(ids_m, size=max_metal_chunks, replace=False).tolist())
    if max_chunks and len(ids_l) > max_chunks:
        ids_l = sorted(rng.choice(ids_l, size=max_chunks, replace=False).tolist())
    ids = ids_m + ids_l
    halos = H.build_halos(rec, rec.rel, ids, r_halo=r_halo, max_halo=max_halo)
    out = []
    for s in ids:
        d = H.sample_dict(rec, rec.rel, s, halos[s], y=y, mid=mid)
        idx = d["atom_indices"]
        d["cent"] = np.asarray(rec.cent[s], dtype=np.float64)  # chunk x is relative to this centroid (needed for fractional coords)
        d["cls"] = cls[idx].astype(np.int8)
        d["pvec"] = pvec[idx].astype(np.float32)
        d["pz"] = np.where(parent[idx] >= 0, Z[np.maximum(parent[idx], 0)], 0).astype(np.int16)
        out.append(d)
    cell_rec = {
        "mid": mid, "cell": np.asarray(cell, dtype=np.float64), "n": int(len(Z)), "y": float(y),
        "counts": np.bincount(np.clip(Z, 0, 100), minlength=101).astype(np.int16),
    }
    return out, cell_rec


class JointChunkDataset(HaloChunkDataset):
    """HaloChunkDataset that also requires the joint annotations."""

    def __init__(self, cache_path, **kw):
        super().__init__(cache_path, **kw)
        miss = [i for i, r in enumerate(self.rows[:50]) if "cls" not in r]
        if miss:
            raise SystemExit(f"{cache_path}: not a joint cache (rows lack 'cls'); build it with joint_data.py build")


def collate_joint(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    b = collate_halo(items)
    B, N = b["z"].shape
    cls = torch.zeros(B, N, dtype=torch.long)
    pz = torch.zeros(B, N, dtype=torch.long)
    pvec = torch.zeros(B, N, 3, dtype=torch.float32)
    for k, it in enumerate(items):
        n = len(it["cls"])
        cls[k, :n] = torch.as_tensor(np.asarray(it["cls"], dtype=np.int64))
        pz[k, :n] = torch.as_tensor(np.asarray(it["pz"], dtype=np.int64))
        pvec[k, :n] = torch.as_tensor(np.asarray(it["pvec"], dtype=np.float32))
    b.update(cls=cls, pz=pz, pvec=pvec)
    return b


def build_cache(args) -> None:
    import pandas as pd

    out = SB.assert_writable(args.out)
    df = pd.read_csv(args.csv or LABELS / f"mofid_arc_co2_wc_{args.split}.csv")
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(df)) if args.shuffle else np.arange(len(df))
    df = df.iloc[order]
    ids = df["material_id"].astype(str).tolist()
    ys = pd.to_numeric(df["y"], errors="coerce").to_numpy()
    zf = zipfile.ZipFile(args.arc_zip)
    sm = _stem_map(zf)
    chunks: list[dict] = []
    cells: list[dict] = []
    n_ok = n_fail = 0
    t0 = time.time()
    for k, (mid, y) in enumerate(zip(ids, ys)):
        if args.limit and n_ok >= args.limit:
            break
        name = sm.get(mid) or (sm.get(mid[: -len("_repeat")]) if mid.endswith("_repeat") else None)
        if name is None:
            n_fail += 1
            continue
        try:
            rows, crec = cell_samples(
                zf.read(name).decode("utf-8", errors="replace"), y=float(y), mid=mid,
                include_single_metals=not args.no_single_metals, max_chunks=args.max_chunks_per_cell,
                max_metal_chunks=args.max_metal_chunks_per_cell, rng=rng,
            )
            chunks += rows
            cells.append(crec)
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            n_fail += 1
            if n_fail <= 5:
                print(f"  {mid} failed: {type(e).__name__}: {str(e)[:100]}", flush=True)
        if n_ok and n_ok % 200 == 0:
            print(f"  cells {n_ok} chunks={len(chunks)} fail={n_fail} ({time.time() - t0:.0f}s)", flush=True)
    yy = np.array([c["y"] for c in cells if np.isfinite(c["y"])], dtype=np.float64)
    cls_all = np.concatenate([c["cls"] for c in chunks]) if chunks else np.zeros(0, dtype=np.int8)
    meta = {
        "source": "ARC-MOF CIFs (zip) + Ab29 label csv", "split": args.split, "n_cells_ok": n_ok, "n_cells_fail": n_fail,
        "n_chunks": len(chunks), "r_halo": H.R_HALO, "max_halo": H.MAX_HALO, "n_max": H.N_MAX,
        "include_single_metals": not args.no_single_metals, "max_chunks_per_cell": args.max_chunks_per_cell, "max_metal_chunks_per_cell": args.max_metal_chunks_per_cell,
        "y_mean": float(yy.mean()) if yy.size else 0.0, "y_std": float(yy.std()) if yy.size > 1 else 1.0,
        "active_atoms": int(cls_all.size),
        "class_counts": {E.CLS_NAME[k]: int((cls_all == k).sum()) for k in range(E.N_CLS)},
        "cells": cells,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"chunks": chunks, "meta": meta}, out)
    SB.write_json(out.with_suffix(".json"), {k: v for k, v in meta.items() if k != "cells"})
    print(json.dumps({k: v for k, v in meta.items() if k != "cells"}, indent=2))
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--split", default="train", choices=["train", "val", "test"])
    b.add_argument("--csv", type=Path, default=None)
    b.add_argument("--arc-zip", type=Path, default=DEFAULT_ZIP)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--limit", type=int, default=0, help="max cells (0 = all)")
    b.add_argument("--max-chunks-per-cell", type=int, default=8)
    b.add_argument("--max-metal-chunks-per-cell", type=int, default=4)
    b.add_argument("--no-single-metals", action="store_true")
    b.add_argument("--shuffle", action="store_true")
    b.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "build":
        build_cache(args)


if __name__ == "__main__":
    main()
