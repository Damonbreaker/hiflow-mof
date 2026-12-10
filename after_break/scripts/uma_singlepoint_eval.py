#!/usr/bin/env python3
"""Unrelaxed UMA single-point energy error of any generated ``eval_gen.pt``.

Gives Ablation 7 (or any other generator) the same metric Ablation 19 reports:
|E_UMA(G) - e_query| on the generated structure as is, plus the honest per-query
top-1 (smallest UMA error among that query's candidates, no true-structure access).

    python after_break/scripts/uma_singlepoint_eval.py \
        --gen-dir $ABL7_STAGE3_DIR/generated_property_k5_q200 \
        --query-ids-from $ABL19D_RESULTS/graph_target_flow_k5_q200/queries.json \
        --out $ABL19D_RESULTS/ab7_uma_singlepoint.json

``--gen-dir`` needs ``eval_gen.pt`` and ``queries.json`` (one row per crystal, in order,
with ``query_id`` and ``query_energy``). ``--query-ids-from`` restricts the comparison to
the queries of another run so both methods are scored on the same set.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from after_break.crystal_graph_utils import UMACrystalGraphTargeter, cellpar_to_matrix


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gen-dir", required=True)
    ap.add_argument("--query-ids-from", default="", help="queries.json of the run to match")
    ap.add_argument("--uma-checkpoint", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-crystals", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    gen = Path(args.gen_dir)
    data = torch.load(gen / "eval_gen.pt", map_location="cpu", weights_only=False)
    rows = json.loads((gen / "queries.json").read_text())
    n_at = data["num_atoms"].long().view(-1).numpy()
    if len(rows) != n_at.shape[0]:
        raise SystemExit(f"queries.json rows {len(rows)} != crystals {n_at.shape[0]} in {gen}")
    offs = np.concatenate([[0], np.cumsum(n_at)])
    frac = data["frac_coords"].numpy().astype(np.float64)
    types = data["atom_types"].numpy().astype(np.int64).reshape(-1)
    lengths = data["lengths"].numpy().astype(np.float64)
    angles = data["angles"].numpy().astype(np.float64)

    keep = list(range(len(rows)))
    if args.query_ids_from:
        wanted = {str(r["query_id"]) for r in json.loads(Path(args.query_ids_from).read_text())}
        keep = [i for i in keep if str(rows[i]["query_id"]) in wanted]
        missing = wanted - {str(rows[i]["query_id"]) for i in keep}
        if missing:
            print(f"WARNING: {len(missing)} wanted queries absent in {gen}", flush=True)
    if args.max_crystals > 0:
        keep = keep[: args.max_crystals]
    print(f"scoring {len(keep)} crystals from {gen}", flush=True)

    targeter = UMACrystalGraphTargeter(
        checkpoint=args.uma_checkpoint, device=args.device, task_name="odac"
    )
    print(f"UMA: {targeter.checkpoint_used}", flush=True)

    recs = []
    t0 = time.time()
    for n, i in enumerate(keep):
        s0, s1 = int(offs[i]), int(offs[i + 1])
        cell = cellpar_to_matrix(lengths[i], angles[i])
        try:
            e, _, _ = targeter.evaluate(frac[s0:s1], types[s0:s1], cell, need_grads=False)
        except Exception:
            e = float("nan")
        eq = float(rows[i]["query_energy"])
        recs.append(
            {
                "query_id": str(rows[i]["query_id"]),
                "query_energy": eq,
                "n_atoms": int(n_at[i]),
                "e_uma": float(e),
                "abs_err": abs(float(e) - eq) if np.isfinite(e) else float("inf"),
            }
        )
        if (n + 1) % 100 == 0 or n + 1 == len(keep):
            fin = [r["abs_err"] for r in recs if np.isfinite(r["abs_err"])]
            print(f"  {n + 1}/{len(keep)}  running MAE {np.mean(fin):.3f} eV", flush=True)

    fin = np.asarray([r["abs_err"] for r in recs if np.isfinite(r["abs_err"])])
    by_q: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_q[r["query_id"]].append(r)
    best = [min(v, key=lambda r: r["abs_err"]) for v in by_q.values()]
    best_err = np.asarray([b["abs_err"] for b in best if np.isfinite(b["abs_err"])])
    best_pa = np.asarray(
        [b["abs_err"] / max(b["n_atoms"], 1) for b in best if np.isfinite(b["abs_err"])]
    )
    summary = {
        "gen_dir": str(gen),
        "query_ids_from": args.query_ids_from,
        "unrelaxed": True,
        "n_crystals": len(recs),
        "n_queries": len(by_q),
        "n_nonfinite": int(len(recs) - fin.size),
        "mae_uma_all_eV": float(fin.mean()) if fin.size else float("nan"),
        "median_uma_all_eV": float(np.median(fin)) if fin.size else float("nan"),
        "mae_uma_top1_eV": float(best_err.mean()) if best_err.size else float("nan"),
        "median_uma_top1_eV": float(np.median(best_err)) if best_err.size else float("nan"),
        "mae_uma_top1_eV_per_atom": float(best_pa.mean()) if best_pa.size else float("nan"),
        "uma_checkpoint": targeter.checkpoint_used,
        "seconds": time.time() - t0,
    }
    print(json.dumps(summary, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "per_crystal": recs}, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
