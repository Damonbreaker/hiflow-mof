#!/usr/bin/env python3
"""Compare energy vs recipe retrieval: same-topology / metal / linker hit rates.

    python after_break/ablation_26_recipe_retflow/diagnose_recipe_retrieval.py \\
        --cloud clouds/recipe_cloud_h2o_up_mean_fd.pt \\
        --queries data/.../queries_test_recipe.csv \\
        --k 5 --n-tol 10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from after_break.families import parent_id
from after_break.property_cloud import PropertyCloud, _linker_jaccard


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cloud", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-tol", type=int, default=10)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cloud = PropertyCloud.load(args.cloud)
    q = pd.read_csv(args.queries, dtype={"material_id": str})
    need = {"mof_name", "energy_total", "natoms", "topology", "metal_key", "linker_set"}
    missing = need - set(q.columns)
    if missing:
        raise SystemExit(f"query CSV missing {missing}")

    stats = {
        "energy": {"topo": 0, "metal": 0, "linker": 0, "n": 0},
        "recipe": {"topo": 0, "metal": 0, "linker": 0, "n": 0},
    }
    for row in q.itertuples(index=False):
        for mode in ("energy", "recipe"):
            try:
                if mode == "energy":
                    hits = cloud.nearest_diverse(
                        float(row.energy_total),
                        args.k,
                        str(row.mof_name),
                        num_atoms=int(row.natoms),
                        n_tol=args.n_tol,
                        group_fn=parent_id,
                    )
                else:
                    hits = cloud.nearest_recipe_diverse(
                        str(row.topology),
                        str(row.metal_key),
                        str(row.linker_set),
                        args.k,
                        str(row.mof_name),
                        energy=float(row.energy_total),
                        num_atoms=int(row.natoms),
                        n_tol=args.n_tol,
                        group_fn=parent_id,
                    )
            except RuntimeError:
                continue
            stats[mode]["n"] += 1
            # top-1 quality
            j = hits[0]
            stats[mode]["topo"] += int(cloud.topology[j] == str(row.topology))
            stats[mode]["metal"] += int(cloud.metal_key[j] == str(row.metal_key))
            stats[mode]["linker"] += int(
                _linker_jaccard(cloud.linker_set[j], str(row.linker_set)) >= 0.99
            )

    report = {}
    for mode, s in stats.items():
        n = max(s["n"], 1)
        report[mode] = {
            "queries": s["n"],
            "top1_same_topo": s["topo"] / n,
            "top1_same_metal": s["metal"] / n,
            "top1_same_linker": s["linker"] / n,
        }
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
