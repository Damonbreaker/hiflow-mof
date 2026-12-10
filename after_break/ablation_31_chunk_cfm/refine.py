#!/usr/bin/env python3
"""Ab31 refine: neighbour start → chunk CFM (coords+types) → stitch.

Lattice is NEVER from the chunk net:
  --lattice-mode inherit  keep neighbour cell (v1 default)
  --lattice-mode predict  CellLatticeHead on y* + neighbour params, then CFM in that cell

  python refine.py \\
    --ckpt clouds/chunk_cfm.pt \\
    --queries .../queries_test.csv --pool .../train.csv \\
    --prop co2_up_mean --lattice-mode inherit --out results/inherit
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import importlib.util

HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
ROOT = AFTER_BREAK.parent
A27 = AFTER_BREAK / "ablation_27_chunk_flow"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A27))
sys.path.insert(0, str(AFTER_BREAK / "ablation_21_cg_gnn"))
sys.path.insert(0, str(ROOT))  # after_break.property_cloud, aligned_pipeline

from chunks import (  # noqa: E402
    build_cell_record,
    cell_from_cif,
    extract_chunks,
    stitch_chunks,
)
from dataset import chunk_to_batch  # noqa: E402
from chunk_flow import ChunkFlow  # noqa: E402
from lattice_head import CellLatticeHead, cell_to_params, params_to_cell  # noqa: E402


def _load_a27_refine():
    """Load Ab27 refine helpers without clashing with this module name."""
    path = A27 / "refine.py"
    spec = importlib.util.spec_from_file_location("ablation27_refine", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_a27 = _load_a27_refine()
attach_y = _a27.attach_y
load_prop = _a27.load_prop
merge_pool_recipes = _a27.merge_pool_recipes
retrieve_by_recipe_csv = _a27.retrieve_by_recipe_csv
retrieve_neighbour = _a27.retrieve_neighbour
try_cloud_retrieve = _a27.try_cloud_retrieve


def atoms_to_cif(Z: np.ndarray, frac: np.ndarray, cell: np.ndarray) -> str:
    from ase import Atoms
    from ase.io import write

    atoms = Atoms(numbers=Z, scaled_positions=frac, cell=cell, pbc=True)
    buf = io.BytesIO()
    write(buf, atoms, format="cif")
    return buf.getvalue().decode("utf-8")


def choose_cell(
    neigh_cell: np.ndarray,
    *,
    lattice_mode: str,
    lattice_model: CellLatticeHead | None,
    y_raw: float,
    y_mean: float,
    y_std: float,
    device: torch.device,
) -> tuple[np.ndarray, dict]:
    """Return (cell_3x3, info). Chunk CFM never touches lattice."""
    info: dict = {"lattice_mode": lattice_mode}
    L, A = cell_to_params(neigh_cell)
    neigh_params = np.concatenate([L, A])
    info["neigh_lengths"] = L.tolist()
    info["neigh_angles"] = A.tolist()
    if lattice_mode == "inherit" or lattice_model is None:
        info["pred_lengths"] = L.tolist()
        info["pred_angles"] = A.tolist()
        return neigh_cell.copy(), info

    y_std_v = (float(y_raw) - y_mean) / (y_std if abs(y_std) > 1e-8 else 1.0)
    with torch.no_grad():
        pred = lattice_model(
            torch.tensor([y_std_v], device=device, dtype=torch.float32),
            torch.tensor(neigh_params[None], device=device, dtype=torch.float32),
        )[0].detach().cpu().numpy()
    lengths, angles = pred[:3], pred[3:]
    # physical clamps
    lengths = np.clip(lengths, 2.0, 80.0)
    angles = np.clip(angles, 60.0, 120.0)
    cell = params_to_cell(lengths, angles)
    info["pred_lengths"] = lengths.tolist()
    info["pred_angles"] = angles.tolist()
    return cell, info


def refine_cell(
    model: ChunkFlow,
    Z: np.ndarray,
    frac: np.ndarray,
    cell: np.ndarray,
    *,
    y: float,
    y_mean: float,
    y_std: float,
    n_steps: int,
    noise_scale: float,
    freeze_frac: float,
    device: torch.device,
    n_min: int,
    n_max: int,
    start_mode: str = "neighbour",
    resample_types: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rec = build_cell_record(Z, frac, cell, y=y)
    chunks = extract_chunks(rec, drop_guest=True, n_min=n_min, n_max=n_max)
    refined_rel: dict[int, np.ndarray] = {}
    refined_types: dict[int, np.ndarray] = {}
    info = {"n_chunks": len(chunks), "chunk_ns": [], "kinds": [], "start_mode": start_mode}
    model.eval()
    for ch in chunks:
        ch.y = y
        batch = chunk_to_batch(
            ch, y_mean=y_mean, y_std=y_std, freeze_frac=freeze_frac, device=device
        )
        if start_mode == "noise":
            start_rel = None
            start_types = batch["atom_types"]
        else:
            start_rel = batch["rel"]
            start_types = batch["atom_types"]
        new_rel, new_types = model.sample(
            batch,
            n_steps=n_steps,
            start_rel=start_rel,
            start_types=start_types,
            noise_scale=noise_scale if start_mode == "neighbour" else 1.0,
            resample_types=resample_types,
        )
        refined_rel[ch.sbu_index] = new_rel.detach().cpu().numpy()
        refined_types[ch.sbu_index] = new_types.detach().cpu().numpy()
        info["chunk_ns"].append(ch.n)
        info["kinds"].append(int(ch.kind))

    Z2, frac2, cell2 = stitch_chunks(rec, refined_rel)
    if resample_types:
        Z2 = Z2.copy()
        for s, nt in refined_types.items():
            idx = np.where(rec.sbu == s)[0]
            Z2[idx] = nt.astype(np.int64)
    move = []
    for s, new_rel in refined_rel.items():
        idx = np.where(rec.sbu == s)[0]
        move.append(float(np.linalg.norm(new_rel - rec.rel[idx], axis=1).mean()))
    info["mean_chunk_rms"] = float(np.mean(move)) if move else 0.0
    return Z2, frac2, cell2, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--prop", type=str, default="co2_up_mean")
    ap.add_argument("--cloud", type=Path, default=None)
    ap.add_argument(
        "--retrieve-by",
        choices=["property", "recipe", "self"],
        default="property",
    )
    ap.add_argument("--pool-recipe", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--lattice-mode",
        choices=["inherit", "predict"],
        default="inherit",
        help="inherit neighbour cell (v1) or CellLatticeHead then CFM",
    )
    ap.add_argument("--lattice-ckpt", type=Path, default=None)
    ap.add_argument(
        "--start-mode",
        choices=["neighbour", "noise"],
        default="neighbour",
        help="chunk CFM x0: neighbour coords (recommended) or pure noise",
    )
    ap.add_argument("--resample-types", action="store_true")
    ap.add_argument("--n-tol", type=int, default=10)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--noise-scale", type=float, default=0.3)
    ap.add_argument("--freeze-frac", type=float, default=0.2)
    ap.add_argument("--n-min", type=int, default=1)
    ap.add_argument("--n-max", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument(
        "--clash-relief",
        action="store_true",
        help="soft-sphere relaxation (lattice fixed) when min_dist < --clash-trigger; raw CIF kept as *_refined_raw.cif",
    )
    ap.add_argument("--clash-trigger", type=float, default=0.75)
    ap.add_argument("--clash-target", type=float, default=0.85)
    ap.add_argument("--clash-steps", type=int, default=50)
    ap.add_argument(
        "--seed",
        type=int,
        default=-1,
        help="inference RNG seed (torch/numpy); -1 = unseeded (previous behaviour). Used by shuffle_y_control.py",
    )
    args = ap.parse_args()
    if args.seed >= 0:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "FATAL refine.py: --device cuda but torch.cuda.is_available() is False. "
            "Run this on a PBS GPU node (qsub), not a login node (login02)."
        )

    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = ChunkFlow.load_bundle(args.ckpt, map_location=device).to(device)
    y_mean = float(blob.get("y_mean", 0.0))
    y_std = float(blob.get("y_std", 1.0)) or 1.0

    lattice_model = None
    lat_y_mean, lat_y_std = y_mean, y_std
    if args.lattice_mode == "predict":
        if args.lattice_ckpt is None or not Path(args.lattice_ckpt).is_file():
            raise SystemExit("--lattice-mode predict requires --lattice-ckpt")
        lat_blob = torch.load(args.lattice_ckpt, map_location=device, weights_only=False)
        lattice_model = CellLatticeHead.load_bundle(args.lattice_ckpt, map_location=device).to(
            device
        )
        lattice_model.eval()
        lat_y_mean = float(lat_blob.get("y_mean", y_mean))
        lat_y_std = float(lat_blob.get("y_std", y_std)) or 1.0

    prop_map = load_prop(args.labels, args.prop)
    queries = attach_y(pd.read_csv(args.queries), prop_map, args.prop)
    if "prop_y" in queries.columns:
        miss = ~np.isfinite(queries["_y"])
        queries.loc[miss, "_y"] = queries.loc[miss, "prop_y"].astype(float)
    pool = attach_y(pd.read_csv(args.pool), prop_map, args.prop)
    if "prop_y" in pool.columns:
        miss = ~np.isfinite(pool["_y"])
        pool.loc[miss, "_y"] = pool.loc[miss, "prop_y"].astype(float)
    pool = merge_pool_recipes(pool, args.pool_recipe)

    by_id = {str(r.material_id): r for _, r in pool.iterrows()} if "material_id" in pool.columns else {}
    by_name = {str(r.mof_name): r for _, r in pool.iterrows()} if "mof_name" in pool.columns else {}

    if args.limit and args.limit > 0:
        queries = queries.head(args.limit)

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, q in tqdm(queries.iterrows(), total=len(queries), desc="refine"):
        yq = float(q["_y"])
        if not np.isfinite(yq):
            continue
        neigh = None
        retrieve_mode = args.retrieve_by
        if args.retrieve_by == "self":
            neigh = q
            retrieve_mode = "self"
        else:
            mid = try_cloud_retrieve(
                args.cloud, q, n_tol=args.n_tol, retrieve_by=args.retrieve_by
            )
            if mid:
                neigh = by_id.get(mid) or by_name.get(mid)
            if neigh is None and args.retrieve_by == "recipe":
                if {"topology", "metal_key", "linker_set"}.issubset(q.index):
                    neigh = retrieve_by_recipe_csv(
                        {
                            "topology": str(q["topology"]),
                            "metal_key": str(q["metal_key"]),
                            "linker_set": str(q["linker_set"]),
                        },
                        pool,
                        yq=yq,
                        nq=int(q.get("natoms", 0) or 0),
                        n_tol=args.n_tol,
                        exclude_mof=str(q.get("mof_name", "")),
                        exclude_parent=str(q.get("parent", q.get("mof_name", ""))),
                    )
                    if neigh is not None:
                        retrieve_mode = "recipe_csv"
            if neigh is None:
                neigh = retrieve_neighbour(
                    q, pool, n_tol=args.n_tol, exclude_same_mof=True, exclude_same_parent=True
                )
                retrieve_mode = "property_csv"
        if neigh is None:
            continue
        try:
            Z, frac, cell_n = cell_from_cif(str(neigh["cif"]))
            cell, lat_info = choose_cell(
                cell_n,
                lattice_mode=args.lattice_mode,
                lattice_model=lattice_model,
                y_raw=yq,
                y_mean=lat_y_mean,
                y_std=lat_y_std,
                device=device,
            )
            Z2, frac2, cell2, info = refine_cell(
                model,
                Z,
                frac,
                cell,
                y=yq,
                y_mean=y_mean,
                y_std=y_std,
                n_steps=args.n_steps,
                noise_scale=args.noise_scale,
                freeze_frac=args.freeze_frac,
                device=device,
                n_min=args.n_min,
                n_max=args.n_max,
                start_mode=args.start_mode,
                resample_types=args.resample_types,
            )
            cif_out = atoms_to_cif(Z2, frac2, cell2)
            cif_raw = None
            relief_info: dict = {}
            if args.clash_relief:
                from ase import Atoms
                from clash_relief import relieve

                a_raw = Atoms(numbers=Z2, scaled_positions=frac2, cell=cell2, pbc=True)
                a_new, relief_info = relieve(
                    a_raw,
                    trigger=args.clash_trigger,
                    target=args.clash_target,
                    steps=args.clash_steps,
                )
                if relief_info["relief_applied"]:
                    cif_raw = cif_out
                    cif_out = atoms_to_cif(
                        a_new.get_atomic_numbers(), a_new.get_scaled_positions(), np.asarray(a_new.cell)
                    )
            cif_nei = str(neigh["cif"])
        except Exception as e:
            rows.append(
                {
                    "query_id": str(q.get("material_id", "")),
                    "query_mof": str(q.get("mof_name", "")),
                    "error": str(e),
                }
            )
            continue

        qid = str(q.get("material_id", q.get("mof_name", "")))
        stem = qid.replace("/", "_")
        (args.out / f"{stem}_refined.cif").write_text(cif_out)
        (args.out / f"{stem}_neighbour.cif").write_text(cif_nei)
        if cif_raw is not None:
            (args.out / f"{stem}_refined_raw.cif").write_text(cif_raw)
        rows.append(
            {
                "query_id": qid,
                "query_mof": str(q.get("mof_name", "")),
                "query_y": yq,
                "neighbour_id": str(neigh.get("material_id", "")),
                "neighbour_mof": str(neigh.get("mof_name", "")),
                "neighbour_y": float(neigh.get("_y", float("nan"))),
                "neighbour_natoms": int(neigh.get("natoms", len(Z))),
                "retrieve_mode": retrieve_mode,
                "refined_cif": f"{stem}_refined.cif",
                "neighbour_cif": f"{stem}_neighbour.cif",
                "refined_raw_cif": f"{stem}_refined_raw.cif" if cif_raw is not None else "",
                **info,
                **lat_info,
                **relief_info,
            }
        )

    summary = {
        "n_queries": int(len(queries)),
        "n_ok": int(sum(1 for r in rows if "error" not in r)),
        "n_fail": int(sum(1 for r in rows if "error" in r)),
        "prop": args.prop,
        "ckpt": str(args.ckpt),
        "lattice_mode": args.lattice_mode,
        "start_mode": args.start_mode,
        "n_steps": args.n_steps,
        "noise_scale": args.noise_scale,
        "note": "chunk CFM has no lattice head; lattice inherit|predict at cell level",
        "clash_relief": bool(args.clash_relief),
        "seed": int(args.seed),
    }
    if args.clash_relief:
        md_raw = [r["min_dist_raw"] for r in rows if "min_dist_raw" in r]
        md_aft = [r["min_dist_after"] for r in rows if "min_dist_after" in r]
        summary.update(
            clash_trigger=args.clash_trigger,
            clash_target=args.clash_target,
            clash_steps=args.clash_steps,
            n_relief_applied=int(sum(1 for r in rows if r.get("relief_applied"))),
            mean_min_dist_raw=float(np.mean(md_raw)) if md_raw else None,
            mean_min_dist_after=float(np.mean(md_aft)) if md_aft else None,
            frac_min_dist_lt_0p6_raw=float(np.mean([m < 0.6 for m in md_raw])) if md_raw else None,
            frac_min_dist_lt_0p6_after=float(np.mean([m < 0.6 for m in md_aft])) if md_aft else None,
        )
    (args.out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False)
    print(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
