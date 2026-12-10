#!/usr/bin/env python3
"""Infer MOFid via MOFormer-JEPA: k neighbours → ẑ → decode recipe.

    python generate_mofid.py \\
      --ckpt clouds/moformer_jepa_co2_wc.pt \\
      --queries labels/mofid_arc_co2_wc_test.csv \\
      --pool-mofid labels/mofid_arc_co2_wc_train.csv \\
      --k 5 --out results/pred_mofid_co2_wc.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from jepa_moformer import MoformerJEPA, decode_to_mofid  # noqa: E402


def _linker_jaccard(a: str, b: str) -> float:
    sa = {x for x in str(a).split("|") if x and x != "none"}
    sb = {x for x in str(b).split("|") if x and x != "none"}
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / float(len(sa | sb))


def recipe_distance(topo_q, metal_q, linker_q, topo_j, metal_j, linker_j, dy=0.0):
    return (
        100.0 * float(str(topo_q) != str(topo_j))
        + 10.0 * float(str(metal_q) != str(metal_j))
        + 5.0 * (1.0 - _linker_jaccard(linker_q, linker_j))
        + 0.01 * abs(float(dy))
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool-mofid", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    model = MoformerJEPA.load_bundle(args.ckpt, map_location=args.device).to(args.device)
    model.eval()
    vocab = model.vocab

    pool = pd.read_csv(args.pool_mofid)
    pool = pool[pool.get("ok", 1) == 1].drop_duplicates("material_id").reset_index(drop=True)
    if "parent" not in pool.columns:
        pool["parent"] = pool["material_id"].astype(str)

    q = pd.read_csv(args.queries)
    if "y" not in q.columns and "prop_y" in q.columns:
        q["y"] = q["prop_y"]
    q = q.dropna(subset=["y"]).reset_index(drop=True)
    if args.limit:
        q = q.head(args.limit)

    rows = []
    for _, qr in q.iterrows():
        yi = float(qr["y"])
        q_id = str(qr.get("material_id", qr.get("stem", "")))
        q_parent = str(qr.get("parent", q_id))
        cand = pool[pool["parent"].astype(str) != q_parent].copy()
        if cand.empty:
            continue
        d = (cand["y"].astype(float) - yi).abs()
        neighs = cand.loc[d.nsmallest(min(args.k, len(cand))).index]

        z_list = []
        for _, n in neighs.iterrows():
            with torch.no_grad():
                z_hat, _ = model.predict_from_neighbour_strings(
                    [str(n["metal_key"])],
                    [str(n["linker_set"])],
                    [str(n["topology"])],
                    torch.tensor([yi], device=args.device),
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

        true_m = str(qr.get("metal_key", ""))
        true_l = str(qr.get("linker_set", ""))
        true_t = str(qr.get("topology", ""))
        exact = int(
            blended["metal_key"] == true_m
            and blended["linker_set"] == true_l
            and blended["topology"] == true_t
        )

        rows.append(
            {
                "query_id": q_id,
                "y": yi,
                "true_mofid": qr.get("mofid", ""),
                "true_metal_key": true_m,
                "true_linker_set": true_l,
                "true_topology": true_t,
                "pred_mofid": blended["mofid"],
                "pred_moformer_mofid": blended["moformer_mofid"],
                "pred_metal_key": blended["metal_key"],
                "pred_linker_set": blended["linker_set"],
                "pred_topology": blended["topology"],
                "exact_recipe": exact,
                "n_neighbours": int(len(neighs)),
                "neigh_ids": ";".join(neighs["material_id"].astype(str)),
                "assemble_id": "" if assemble is None else str(assemble["material_id"]),
                "assemble_recipe_dist": float(best_d),
            }
        )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    exact_rate = float(out["exact_recipe"].mean()) if len(out) else 0.0
    print(f"wrote {args.out} n={len(out)} exact_recipe={exact_rate:.3f}")


if __name__ == "__main__":
    main()
