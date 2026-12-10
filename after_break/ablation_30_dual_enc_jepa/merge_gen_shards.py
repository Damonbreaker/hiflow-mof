#!/usr/bin/env python3
"""Merge sharded generate_combined_ar.py outputs into the single files the assembler expects.

generate_combined_ar.py --num-shards S --shard-index i --out <base>.shard{i}of{S}.csv writes, per shard,
  <base>.shard{i}of{S}.csv, <base>.shard{i}of{S}_candidates.csv, <base>.shard{i}of{S}_gen_stats.json.
This script concatenates them (ordered by the global query index ``qidx``), refuses to merge if any shard is
missing / has a different configuration / the union does not cover every query exactly once, and writes
  <out>, <out stem>_candidates.csv, <out stem>_gen_stats.json   (stats recomputed from the merged rows).

  python merge_gen_shards.py --out pred.csv --num-shards 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_29_arc_moformer_jepa"))

from generate_combined_ar import STATIC_KEYS, compute_gen_stats  # noqa: E402


def shard_path(out: Path, i: int, s: int) -> Path:
    return out.with_name(f"{out.stem}.shard{i}of{s}.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="final merged predictions CSV")
    ap.add_argument("--num-shards", type=int, required=True)
    ap.add_argument("--expect-queries", type=int, default=0, help="optional: required number of merged queries")
    args = ap.parse_args()
    S = int(args.num_shards)
    mains, cands, stats0, missing = [], [], None, []
    for i in range(S):
        p = shard_path(args.out, i, S)
        cp = p.with_name(p.stem + "_candidates.csv")
        sp = p.with_name(p.stem + "_gen_stats.json")
        if not (p.is_file() and cp.is_file() and sp.is_file()):
            missing.append(str(p))
            continue
        st = json.loads(sp.read_text())
        if stats0 is None:
            stats0 = st
        else:
            diff = {k: (stats0.get(k), st.get(k)) for k in STATIC_KEYS if stats0.get(k) != st.get(k)}
            if diff:
                raise SystemExit(f"FATAL: shard {i} configuration differs from shard 0: {diff}")
        mains.append(pd.read_csv(p))
        cands.append(pd.read_csv(cp))
    if missing:
        raise SystemExit(f"FATAL: missing shard outputs (generation incomplete?): {missing}")
    out = pd.concat(mains, ignore_index=True).sort_values("qidx").reset_index(drop=True)
    if out["qidx"].duplicated().any():
        raise SystemExit("FATAL: duplicate qidx across shards")
    n = len(out)
    if args.expect_queries and n != args.expect_queries:
        raise SystemExit(f"FATAL: merged {n} queries, expected {args.expect_queries}")
    qorder = {q: k for k, q in enumerate(out["query_id"].astype(str))}
    cdf = pd.concat(cands, ignore_index=True)
    cdf["_o"] = cdf["query_id"].astype(str).map(qorder)
    cdf = cdf.sort_values(["_o", "cand_rank"]).drop(columns="_o").reset_index(drop=True)

    cand_path = args.out.with_name(args.out.stem + "_candidates.csv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    cdf.to_csv(cand_path, index=False)
    static = {k: stats0.get(k) for k in STATIC_KEYS}
    has_head = stats0.get("recipe_prop_head") is not None
    stats = compute_gen_stats(out, static, str(cand_path), has_head)
    stats.update(num_shards=S, device=stats0.get("device"), query_batch=stats0.get("query_batch"), merged_from=[str(shard_path(args.out, i, S)) for i in range(S)])
    args.out.with_name(args.out.stem + "_gen_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"merged {S} shards -> {args.out} ({n} queries, {len(cdf)} candidate rows)")
    print("MULTI-SAMPLE " + json.dumps(stats))


if __name__ == "__main__":
    main()
