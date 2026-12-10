#!/usr/bin/env python3
"""Generate MOFid via dual-encoder v2.

Default path=direct: k neighbours → trainable MOFormer + y → DecodeHeads
(MOFGPT/LEMO-style supervised inverse). Optional path=bridge (legacy JEPA).

    python generate_dual.py \\
      --ckpt clouds/dual_enc_co2_wc.pt \\
      --queries ../ablation_29.../labels/mofid_arc_co2_wc_test.csv \\
      --pool-mofid ../ablation_29.../labels/mofid_arc_co2_wc_train.csv \\
      --out results/pred_mofid_dual_co2_wc.csv --inv-path direct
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

from dual_model import DualEncJEPA, decode_to_mofid  # noqa: E402
from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--queries", type=Path, required=True)
    ap.add_argument("--pool-mofid", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--inv-path", choices=["direct", "bridge"], default="direct")
    args = ap.parse_args()

    model = DualEncJEPA.load_bundle(args.ckpt, map_location=args.device).to(args.device)
    model.eval()
    vocab = model.vocab
    tok = model.jepa_ctx.tokenizer
    L = model.jepa_ctx.max_length

    pool = pd.read_csv(args.pool_mofid)
    pool = pool[pool.get("ok", 1) == 1].drop_duplicates("material_id").reset_index(drop=True)
    if "parent" not in pool.columns:
        pool["parent"] = pool["material_id"].astype(str)

    q = pd.read_csv(args.queries).dropna(subset=["y"]).reset_index(drop=True)
    if args.limit:
        q = q.head(args.limit)

    def encode_recipe(m, l, t, device):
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
        for _, n in neighs.iterrows():
            nt = encode_recipe(n["metal_key"], n["linker_set"], n["topology"], args.device)
            with torch.no_grad():
                y_t = torch.tensor([yi], device=args.device)
                y_s = model.standardize_y(y_t)
                y_emb = model.y_cond(y_s)
                z_n = model.jepa_ctx.forward_tokens(nt)
                if args.inv_path == "bridge":
                    z_hat = model.predictor(z_n, y_emb)
                    z_list.append(model.bridge(z_hat))
                else:
                    z_list.append(model.direct_inv(z_n, y_emb))

        z_mean = torch.cat(z_list, dim=0).mean(dim=0, keepdim=True)
        with torch.no_grad():
            blended = decode_to_mofid(model.decode, vocab, z_mean)[0]

        true_m = str(qr.get("metal_key", ""))
        true_l = str(qr.get("linker_set", ""))
        true_t = str(qr.get("topology", ""))
        exact = int(
            blended["metal_key"] == true_m
            and blended["linker_set"] == true_l
            and blended["topology"] == true_t
        )
        metal_ok = int(blended["metal_key"] == true_m)
        linker_ok = int(blended["linker_set"] == true_l)
        topo_ok = int(blended["topology"] == true_t)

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
                "metal_ok": metal_ok,
                "linker_ok": linker_ok,
                "topo_ok": topo_ok,
                "n_neighbours": int(len(neighs)),
            }
        )

    out = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    n = len(out)
    print(
        f"wrote {args.out} n={n} exact={out.exact_recipe.mean():.4f} "
        f"metal={out.metal_ok.mean():.4f} linker={out.linker_ok.mean():.4f} "
        f"topo={out.topo_ok.mean():.4f}"
    )


if __name__ == "__main__":
    main()
