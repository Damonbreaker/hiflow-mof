#!/usr/bin/env python3
"""End-to-end Ablation 27: retrieve → SBU chunks → local CrystalFlow → stitch.

Coarse structure comes from a retrieved neighbour (property / recipe / energy
cloud, or a CSV start). Fine geometry is refined per SBU with ChunkFlow.

  python refine.py \\
    --ckpt checkpoints/chunk_flow_h2o.pt \\
    --queries data/odac_nle150_prop_h2o_up_mean_fd/queries_test.csv \\
    --pool data/odac_nle150_prop_h2o_up_mean_fd/train.csv \\
    --labels after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \\
    --prop h2o_up_mean --out results/refine_h2o --limit 20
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

HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent  # .../after_break
ROOT = AFTER_BREAK.parent  # pipeline root
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(AFTER_BREAK / "ablation_21_cg_gnn"))
sys.path.insert(0, str(ROOT))  # after_break.* and aligned_pipeline.*

from chunks import (  # noqa: E402
    build_cell_record,
    cell_from_cif,
    extract_chunks,
    stitch_chunks,
)
from dataset import chunk_to_batch  # noqa: E402
from local_flow import ChunkFlow  # noqa: E402
from mofid_model import MofidBundle  # noqa: E402

# recipe distance (same weights as property_cloud.recipe_distance)
from after_break.property_cloud import recipe_distance  # noqa: E402


def atoms_to_cif(Z: np.ndarray, frac: np.ndarray, cell: np.ndarray) -> str:
    from ase import Atoms
    from ase.io import write

    atoms = Atoms(numbers=Z, scaled_positions=frac, cell=cell, pbc=True)
    buf = io.BytesIO()
    write(buf, atoms, format="cif")
    return buf.getvalue().decode("utf-8")


def load_prop(labels: Path | None, prop: str) -> dict[str, float]:
    if labels is None or not Path(labels).is_file():
        return {}
    df = pd.read_csv(labels)
    key = "mof_name" if "mof_name" in df.columns else "material_id"
    if prop not in df.columns:
        return {}
    return {
        str(r[key]): float(r[prop])
        for _, r in df.iterrows()
        if pd.notna(r[prop])
    }


def attach_y(df: pd.DataFrame, prop_map: dict[str, float], prop: str) -> pd.DataFrame:
    out = df.copy()
    if prop in out.columns:
        out["_y"] = out[prop].astype(float)
        return out
    ys = []
    for _, r in out.iterrows():
        name = str(r.get("mof_name", ""))
        mid = str(r.get("material_id", ""))
        y = prop_map.get(name, prop_map.get(mid, float("nan")))
        if not np.isfinite(y) and "energy_total" in r and prop in ("energy_total", "energy"):
            y = float(r["energy_total"])
        ys.append(y)
    out["_y"] = ys
    return out


def retrieve_neighbour(
    query_row: pd.Series,
    pool: pd.DataFrame,
    *,
    n_tol: int = 10,
    exclude_same_mof: bool = True,
    exclude_same_parent: bool = True,
) -> pd.Series | None:
    """Property-kNN in the pool (fallback when no Ab20/26 cloud is wired)."""
    yq = float(query_row["_y"])
    nq = int(query_row.get("natoms", 0))
    q_mof = str(query_row.get("mof_name", ""))
    q_parent = str(query_row.get("parent", q_mof))
    cand = pool[np.isfinite(pool["_y"])].copy()
    if nq > 0:
        cand = cand[(cand["natoms"] - nq).abs() <= n_tol]
    if exclude_same_mof and q_mof:
        cand = cand[cand["mof_name"].astype(str) != q_mof]
    if exclude_same_parent and "parent" in cand.columns and q_parent:
        cand = cand[cand["parent"].astype(str) != q_parent]
    elif exclude_same_parent and q_mof:
        # approximate parent = mof_name stem before __
        cand = cand[~cand["mof_name"].astype(str).str.startswith(q_parent)]
    if cand.empty:
        return None
    d = (cand["_y"] - yq).abs()
    return cand.loc[d.idxmin()]


def try_cloud_retrieve(
    cloud_path: Path | None,
    query_row: pd.Series,
    *,
    n_tol: int,
    retrieve_by: str,
    recipe: dict[str, str] | None = None,
) -> str | None:
    """Return neighbour material_id from PropertyCloud if available."""
    if cloud_path is None or not Path(cloud_path).is_file():
        return None
    try:
        from after_break.property_cloud import PropertyCloud  # type: ignore

        cloud = PropertyCloud.load(cloud_path)
        y = float(query_row["_y"])
        n = int(query_row.get("natoms", 0)) or None
        q_mof = str(query_row.get("mof_name", query_row.get("material_id", "")))
        use_recipe = retrieve_by in ("recipe", "mofid") and getattr(cloud, "has_recipe", False)
        if use_recipe:
            r = recipe or {}
            topo = str(r.get("topology") or query_row.get("topology") or query_row.get("topo") or "")
            metal = str(r.get("metal_key") or query_row.get("metal_key") or query_row.get("metal") or "")
            linker = str(
                r.get("linker_set") or query_row.get("linker_set") or query_row.get("linker") or ""
            )
            idxs = cloud.nearest_recipe(
                topo,
                metal,
                linker,
                k=1,
                energy=y,
                num_atoms=n,
                n_tol=n_tol,
                exclude_group=q_mof,
            )
        else:
            idxs = cloud.nearest_diverse(
                y, k=1, query_mof=q_mof, num_atoms=n, n_tol=n_tol
            )
        if not idxs:
            return None
        i = int(idxs[0])
        return str(cloud.material_ids[i])
    except Exception as e:
        print(f"[warn] cloud retrieve failed: {e}")
        return None


def retrieve_by_recipe_csv(
    recipe: dict[str, str],
    pool: pd.DataFrame,
    *,
    yq: float,
    nq: int,
    n_tol: int,
    exclude_mof: str,
    exclude_parent: str,
) -> pd.Series | None:
    """Match predicted MOFid/recipe against a pool that has recipe columns."""
    need = {"topology", "metal_key", "linker_set"}
    if not need.issubset(set(pool.columns)):
        return None
    cand = pool.dropna(subset=["topology", "metal_key", "linker_set"]).copy()
    if nq > 0 and "natoms" in cand.columns:
        cand = cand[(cand["natoms"] - nq).abs() <= n_tol]
    if exclude_mof and "mof_name" in cand.columns:
        cand = cand[cand["mof_name"].astype(str) != exclude_mof]
    if exclude_parent and "parent" in cand.columns:
        cand = cand[cand["parent"].astype(str) != exclude_parent]
    if cand.empty:
        return None
    scores = []
    for idx, r in cand.iterrows():
        dy = float(r["_y"]) - yq if np.isfinite(r.get("_y", np.nan)) else 0.0
        dn = float(r["natoms"]) - nq if nq and "natoms" in r else 0.0
        d = recipe_distance(
            recipe["topology"],
            recipe["metal_key"],
            recipe["linker_set"],
            str(r["topology"]),
            str(r["metal_key"]),
            str(r["linker_set"]),
            dy=dy,
            dn=dn,
        )
        scores.append((d, idx))
    scores.sort(key=lambda t: t[0])
    return cand.loc[scores[0][1]]


def merge_pool_recipes(pool: pd.DataFrame, recipe_csv: Path | None) -> pd.DataFrame:
    if recipe_csv is None or not Path(recipe_csv).is_file():
        return pool
    r = pd.read_csv(recipe_csv, dtype={"material_id": str})
    cols = [c for c in ("material_id", "topology", "metal_key", "linker_set", "mofid", "ok") if c in r.columns]
    r = r[cols]
    if "ok" in r.columns:
        r = r[r["ok"] == 1]
    return pool.merge(r.drop(columns=["ok"], errors="ignore"), on="material_id", how="left")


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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    rec = build_cell_record(Z, frac, cell, y=y)
    chunks = extract_chunks(rec, drop_guest=True, n_min=n_min, n_max=n_max)
    refined: dict[int, np.ndarray] = {}
    info = {"n_chunks": len(chunks), "chunk_ns": [], "kinds": []}
    model.eval()
    for ch in chunks:
        ch.y = y
        batch = chunk_to_batch(
            ch, y_mean=y_mean, y_std=y_std, freeze_frac=freeze_frac, device=device
        )
        start = batch["rel"]
        new_rel = model.sample(
            batch, n_steps=n_steps, start_rel=start, noise_scale=noise_scale
        )
        refined[ch.sbu_index] = new_rel.detach().cpu().numpy()
        info["chunk_ns"].append(ch.n)
        info["kinds"].append(int(ch.kind))
    Z2, frac2, cell2 = stitch_chunks(rec, refined)
    # RMS movement of refined atoms
    move = []
    for s, new_rel in refined.items():
        idx = np.where(rec.sbu == s)[0]
        move.append(float(np.linalg.norm(new_rel - rec.rel[idx], axis=1).mean()))
    info["mean_chunk_rms"] = float(np.mean(move)) if move else 0.0
    return Z2, frac2, cell2, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True, help="CIF pool for neighbours (usually train.csv)")
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--prop", type=str, default="h2o_up_mean")
    ap.add_argument("--cloud", type=Path, default=None, help="optional Ab20/26 PropertyCloud")
    ap.add_argument(
        "--retrieve-by",
        choices=["property", "recipe", "mofid", "self"],
        default="property",
        help="mofid = LEMO inverse predictor y→recipe then recipe retrieve",
    )
    ap.add_argument("--mofid-ckpt", type=Path, default=None, help="inverse MOFid predictor (.pt)")
    ap.add_argument(
        "--pool-recipe",
        type=Path,
        default=None,
        help="mofid/recipe table for pool (from build_mofid_table.py)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-tol", type=int, default=10)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--noise-scale", type=float, default=0.3)
    ap.add_argument("--freeze-frac", type=float, default=0.2)
    ap.add_argument("--n-min", type=int, default=1)
    ap.add_argument("--n-max", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    blob = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = ChunkFlow.load_bundle(args.ckpt, map_location=device).to(device)
    y_mean = float(blob.get("y_mean", 0.0))
    y_std = float(blob.get("y_std", 1.0)) or 1.0

    prop_map = load_prop(args.labels, args.prop)
    queries = attach_y(pd.read_csv(args.queries), prop_map, args.prop)
    # Ab20 property CSVs stash y in prop_y
    if "prop_y" in queries.columns:
        miss = ~np.isfinite(queries["_y"])
        queries.loc[miss, "_y"] = queries.loc[miss, "prop_y"].astype(float)
    pool = attach_y(pd.read_csv(args.pool), prop_map, args.prop)
    if "prop_y" in pool.columns:
        miss = ~np.isfinite(pool["_y"])
        pool.loc[miss, "_y"] = pool.loc[miss, "prop_y"].astype(float)
    pool = merge_pool_recipes(pool, args.pool_recipe)

    mofid_model = None
    if args.retrieve_by == "mofid":
        if args.mofid_ckpt is None or not Path(args.mofid_ckpt).is_file():
            raise SystemExit("--retrieve-by mofid requires --mofid-ckpt")
        mofid_model = MofidBundle.load_bundle(args.mofid_ckpt, map_location=device).to(device)
        mofid_model.eval()

    # index pool by material_id / mof_name for cloud hits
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
        pred_recipe = None
        if args.retrieve_by == "self":
            neigh = q
            retrieve_mode = "self"
        else:
            if args.retrieve_by == "mofid" and mofid_model is not None:
                pred_recipe = mofid_model.predict_mofid(
                    torch.tensor([yq], device=device)
                )[0]
            mid = try_cloud_retrieve(
                args.cloud,
                q,
                n_tol=args.n_tol,
                retrieve_by=args.retrieve_by,
                recipe=pred_recipe,
            )
            if mid:
                neigh = by_id.get(mid) or by_name.get(mid)
                if pred_recipe is not None:
                    retrieve_mode = "mofid_cloud"
            if neigh is None and pred_recipe is not None:
                neigh = retrieve_by_recipe_csv(
                    pred_recipe,
                    pool,
                    yq=yq,
                    nq=int(q.get("natoms", 0) or 0),
                    n_tol=args.n_tol,
                    exclude_mof=str(q.get("mof_name", "")),
                    exclude_parent=str(q.get("parent", q.get("mof_name", ""))),
                )
                if neigh is not None:
                    retrieve_mode = "mofid_csv"
            if neigh is None and args.retrieve_by == "recipe":
                # ground-truth recipe on query row if present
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
            Z, frac, cell = cell_from_cif(str(neigh["cif"]))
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
            )
            cif_out = atoms_to_cif(Z2, frac2, cell2)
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
        rec = {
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
            **info,
        }
        if pred_recipe is not None:
            rec.update(
                {
                    "pred_mofid": pred_recipe.get("mofid", ""),
                    "pred_topology": pred_recipe.get("topology", ""),
                    "pred_metal_key": pred_recipe.get("metal_key", ""),
                    "pred_linker_set": pred_recipe.get("linker_set", ""),
                }
            )
        rows.append(rec)

    summary = {
        "n_queries": int(len(queries)),
        "n_ok": int(sum(1 for r in rows if "error" not in r)),
        "n_fail": int(sum(1 for r in rows if "error" in r)),
        "prop": args.prop,
        "ckpt": str(args.ckpt),
        "retrieve_by": args.retrieve_by,
        "mofid_ckpt": str(args.mofid_ckpt) if args.mofid_ckpt else None,
        "n_steps": args.n_steps,
        "noise_scale": args.noise_scale,
        "freeze_frac": args.freeze_frac,
    }
    (args.out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False)
    print(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
