#!/usr/bin/env python3
"""Attach recipe fields to a property cloud for Ablation-26 retrieval.

    python after_break/ablation_26_recipe_retflow/build_recipe_cloud.py \\
        --train-cache $DATA/train.pt \\
        --labeled-csv $DATA/train.csv \\
        --recipe-csv after_break/ablation_26_recipe_retflow/labels/recipe_train.csv \\
        --output after_break/ablation_26_recipe_retflow/clouds/recipe_cloud_h2o.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch

from after_break.property_cloud import PropertyCloud, build_payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-cache", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--prop-key", default="formation_energy_per_atom")
    ap.add_argument("--labeled-csv", required=True)
    ap.add_argument("--recipe-csv", required=True)
    args = ap.parse_args()

    cached = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    table = pd.read_csv(args.labeled_csv, dtype={"material_id": str})
    keep_ids = set(table.loc[table["has_label"] == 1, "material_id"].astype(str))
    names = dict(zip(table["material_id"].astype(str), table["mof_name"].astype(str)))
    before = len(cached)
    cached = [row for row in cached if str(row["mp_id"]) in keep_ids]
    print(f"labeled-only cloud: {before} -> {len(cached)} crystals")

    recipe = pd.read_csv(args.recipe_csv, dtype={"material_id": str})
    recipe = recipe[recipe["ok"] == 1].drop_duplicates("material_id")
    rmap = recipe.set_index("material_id")

    payload = build_payload(cached, args.prop_key)
    payload["mof_name"] = [names.get(i, "") for i in payload["material_ids"]]
    topo, metal, linker = [], [], []
    missing = 0
    for mid in payload["material_ids"]:
        if mid not in rmap.index:
            topo.append("")
            metal.append("")
            linker.append("")
            missing += 1
            continue
        row = rmap.loc[mid]
        topo.append(str(row["topology"]))
        metal.append(str(row["metal_key"]))
        linker.append(str(row["linker_set"]))
    payload["topology"] = topo
    payload["metal_key"] = metal
    payload["linker_set"] = linker
    print(f"recipe coverage: {len(payload['material_ids']) - missing}/{len(payload['material_ids'])}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    cloud = PropertyCloud(payload)
    print(
        f"wrote {out}  crystals={len(cloud)}  has_recipe={cloud.has_recipe}  "
        f"energy mean={float(cloud.energy.mean()):.4f}"
    )


if __name__ == "__main__":
    main()
