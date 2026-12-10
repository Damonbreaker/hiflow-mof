#!/usr/bin/env python3
"""Generate MOFid from Stage-C combined checkpoint.

  python generate_staged.py --ckpt clouds/combined.pt \\
    --queries .../mofid_arc_co2_wc_test.csv \\
    --pool-mofid .../mofid_arc_co2_wc_train.csv \\
    --out results/pred_staged_co2_wc.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
A27 = HERE.parent / "ablation_27_chunk_flow"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A29))
sys.path.insert(0, str(A27))

from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from staged_models import CombinedInverse  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool-mofid", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model = CombinedInverse.load(args.ckpt, map_location=args.device).to(args.device)
    model.eval()
    vocab = model.vocab
    tok = model.goal1.ctx.tokenizer
    L = model.goal1.ctx.max_length

    pool = pd.read_csv(args.pool_mofid)
    pool = pool[pool.get("ok", 1) == 1].drop_duplicates("material_id").reset_index(drop=True)
    if "parent" not in pool.columns:
        pool["parent"] = pool["material_id"].astype(str)

    q = pd.read_csv(args.queries).dropna(subset=["y"]).reset_index(drop=True)
    if args.limit:
        q = q.head(args.limit)

    def enc(m, l, t, device):
        s = recipe_to_moformer_mofid(str(m), str(l), str(t))
        ids = tok.encode(s, max_length=L, truncation=True, padding="max_length")
        return torch.tensor([ids], dtype=torch.long, device=device)

    rows = []
    for _, qr in q.iterrows():
        yi = float(qr["y"])
        q_id = str(qr.get("material_id", qr.get("stem", "")))
        q_parent = str(qr.get("parent", q_id))
        cand = pool[pool["parent"].astype(str) != q_parent]
        if cand.empty:
            continue
        d = (cand["y"].astype(float) - yi).abs()
        neighs = cand.loc[d.nsmallest(min(args.k, len(cand))).index]

        z_list = []
        with torch.no_grad():
            for _, n in neighs.iterrows():
                nt = enc(n["metal_key"], n["linker_set"], n["topology"], args.device)
                z_hat = model.goal1.predict_z(nt, torch.tensor([yi], device=args.device))
                z_list.append(model.bridge(z_hat))
            z_mean = torch.cat(z_list, dim=0).mean(dim=0, keepdim=True)
            from staged_common import decode_batch

            blended = decode_batch(model.goal2.decode, vocab, z_mean)[0]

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
                "pred_metal_key": blended["metal_key"],
                "pred_linker_set": blended["linker_set"],
                "pred_topology": blended["topology"],
                "exact_recipe": exact,
                "metal_ok": int(blended["metal_key"] == true_m),
                "linker_ok": int(blended["linker_set"] == true_l),
                "topo_ok": int(blended["topology"] == true_t),
                "n_neighbours": int(len(neighs)),
            }
        )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        f"wrote {args.out} n={len(out)} exact={out.exact_recipe.mean():.4f} "
        f"metal={out.metal_ok.mean():.4f} linker={out.linker_ok.mean():.4f} "
        f"topo={out.topo_ok.mean():.4f}"
    )


if __name__ == "__main__":
    main()
