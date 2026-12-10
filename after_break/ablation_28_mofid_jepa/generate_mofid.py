#!/usr/bin/env python3
"""Infer predicted MOFid via JEPA: k neighbours → ẑ → mofid → assemble template.

PORMAKE slot: retrieve a train CIF whose recipe matches the predicted MOFid.
Swap ``assemble_id`` for real PORMAKE later.

    python generate_mofid.py \\
      --ckpt clouds/mofid_jepa_co2.pt \\
      --queries data/.../queries_test.csv \\
      --pool-mofid ../ablation_27.../mofid_train_co2.csv \\
      --k 5 --out results/pred_mofid_co2.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from jepa_mofid import MofidJEPA  # noqa: E402
from mofid_encoder import decode_to_mofid  # noqa: E402


def _linker_jaccard(a: str, b: str) -> float:
    sa = {x for x in str(a).split("|") if x and x != "none"}
    sb = {x for x in str(b).split("|") if x and x != "none"}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def recipe_distance(topo_q, metal_q, linker_q, topo_j, metal_j, linker_j, dy=0.0, dn=0.0):
    return (
        100.0 * float(str(topo_q) != str(topo_j))
        + 10.0 * float(str(metal_q) != str(metal_j))
        + 5.0 * (1.0 - _linker_jaccard(linker_q, linker_j))
        + 0.01 * abs(float(dy))
        + 0.001 * abs(float(dn))
    )


def load_y(queries: pd.DataFrame, labels: Path | None, prop: str) -> pd.Series:
    if "prop_y" in queries.columns:
        y = queries["prop_y"].astype(float)
    elif "energy_total" in queries.columns:
        y = queries["energy_total"].astype(float)
    else:
        y = pd.Series(np.nan, index=queries.index)
    if labels and Path(labels).is_file():
        lab = pd.read_csv(labels)
        key = "mof_name" if "mof_name" in lab.columns else "material_id"
        amap = {
            str(r[key]): float(r[prop])
            for _, r in lab.iterrows()
            if prop in lab.columns and pd.notna(r[prop])
        }
        fill = []
        for i, r in queries.iterrows():
            if np.isfinite(y.loc[i]):
                fill.append(float(y.loc[i]))
            else:
                fill.append(
                    amap.get(
                        str(r.get("mof_name", "")),
                        amap.get(str(r.get("material_id", "")), float("nan")),
                    )
                )
        y = pd.Series(fill, index=queries.index)
    return y


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool-mofid", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=None)
    ap.add_argument("--prop", default="co2_up_mean")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-tol", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    model = MofidJEPA.load_bundle(args.ckpt, map_location=args.device).to(args.device)
    model.eval()
    vocab = model.vocab

    pool = pd.read_csv(args.pool_mofid)
    pool = pool[pool["ok"] == 1].drop_duplicates("material_id").reset_index(drop=True)
    if "parent" not in pool.columns:
        pool["parent"] = pool.get("mof_name", pool["material_id"]).astype(str)
    if "natoms" not in pool.columns:
        pool["natoms"] = 0
    if "mof_name" not in pool.columns:
        pool["mof_name"] = pool["material_id"]

    q = pd.read_csv(args.queries, dtype={"material_id": str})
    y = load_y(q, args.labels, args.prop)

    rows = []
    for i, qr in q.iterrows():
        yi = float(y.loc[i])
        if not np.isfinite(yi):
            continue
        q_mof = str(qr.get("mof_name", ""))
        q_parent = str(qr.get("parent", q_mof))
        nq = int(qr.get("natoms", 0) or 0)
        cand = pool[pool["parent"].astype(str) != q_parent].copy()
        if q_mof:
            cand = cand[cand["mof_name"].astype(str) != q_mof]
        if nq > 0:
            cand = cand[(cand["natoms"] - nq).abs() <= args.n_tol]
        if cand.empty:
            continue
        d = (cand["y"].astype(float) - yi).abs()
        neighs = cand.loc[d.nsmallest(min(args.k, len(cand))).index]

        z_list = []
        for _, n in neighs.iterrows():
            mn = torch.tensor(
                [vocab.encode_field(vocab.metal, str(n["metal_key"]))], device=args.device
            )
            ln = torch.tensor(
                [vocab.encode_field(vocab.linker, str(n["linker_set"]))], device=args.device
            )
            tn = torch.tensor(
                [vocab.encode_field(vocab.topo, str(n["topology"]))], device=args.device
            )
            with torch.no_grad():
                z_hat, _ = model.predict_from_neighbour(
                    mn, ln, tn, torch.tensor([yi], device=args.device)
                )
            z_list.append(z_hat)

        z_mean = torch.cat(z_list, dim=0).mean(dim=0, keepdim=True)
        blended = decode_to_mofid(model.decode, vocab, z_mean)[0]

        best_j, best_d = None, float("inf")
        for j, r in pool.iterrows():
            dist = recipe_distance(
                blended["topology"],
                blended["metal_key"],
                blended["linker_set"],
                str(r["topology"]),
                str(r["metal_key"]),
                str(r["linker_set"]),
                dy=float(r["y"]) - yi,
            )
            if dist < best_d:
                best_d, best_j = dist, j
        assemble = pool.loc[best_j] if best_j is not None else None

        rows.append(
            {
                "query_id": str(qr.get("material_id", "")),
                "query_mof": q_mof,
                "y": yi,
                "pred_mofid": blended["mofid"],
                "pred_metal_key": blended["metal_key"],
                "pred_linker_set": blended["linker_set"],
                "pred_topology": blended["topology"],
                "n_neighbours": int(len(neighs)),
                "neigh_ids": ";".join(neighs["material_id"].astype(str)),
                "assemble_id": "" if assemble is None else str(assemble["material_id"]),
                "assemble_mof": "" if assemble is None else str(assemble["mof_name"]),
                "assemble_recipe_dist": float(best_d),
            }
        )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}  n={len(out)}")


if __name__ == "__main__":
    main()
