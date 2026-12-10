#!/usr/bin/env python3
"""Add topology/metal/linker columns to Ablation-20 query CSVs.

    python after_break/ablation_26_recipe_retflow/attach_query_recipes.py \\
        --queries data/.../queries_test.csv \\
        --recipe-csv labels/recipe_test.csv \\
        --out data/.../queries_test_recipe.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--queries", required=True)
    ap.add_argument("--recipe-csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    q = pd.read_csv(args.queries, dtype={"material_id": str})
    r = pd.read_csv(args.recipe_csv, dtype={"material_id": str})
    r = r[r["ok"] == 1][["material_id", "topology", "metal_key", "linker_set"]]
    out = q.merge(r, on="material_id", how="left")
    n_miss = int(out["topology"].isna().sum())
    print(f"queries={len(out)} missing_recipe={n_miss}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
