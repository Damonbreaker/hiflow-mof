"""Build the train-set total-energy cloud used by ablation 6.

Reads the preprocessed CrystalFlow cache (niggli graphs), not the raw CIF
column, so retrieved coordinates match the structures Stage 3 trains on.

    python after_break/scripts/build_property_cloud.py \
        --train-cache $ODAC_DATA_ROOT/train.pt \
        --output after_break/ablation_6_property_cloud/property_cloud_train.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from after_break.property_cloud import PropertyCloud, build_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prop-key", default="formation_energy_per_atom")
    parser.add_argument(
        "--labeled-csv",
        default="",
        help="Ablation 20: train CSV with material_id and has_label; crystals "
        "without a label stay out of the retrieval cloud.",
    )
    args = parser.parse_args()

    cache = Path(args.train_cache)
    if not cache.is_file():
        raise SystemExit(f"missing train cache: {cache}")
    cached = torch.load(cache, map_location="cpu", weights_only=False)
    if args.labeled_csv:
        import pandas as pd

        table = pd.read_csv(args.labeled_csv, dtype={"material_id": str})
        keep_ids = set(table.loc[table["has_label"] == 1, "material_id"])
        names = dict(zip(table["material_id"], table["mof_name"].astype(str)))
        before = len(cached)
        cached = [row for row in cached if str(row["mp_id"]) in keep_ids]
        print(f"labeled-only cloud: {before} -> {len(cached)} crystals")
    payload = build_payload(cached, args.prop_key)
    if args.labeled_csv:
        payload["mof_name"] = [names.get(i, "") for i in payload["material_ids"]]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    cloud = PropertyCloud(payload)
    print(
        f"wrote {out}  crystals={len(cloud)}  "
        f"energy mean={float(cloud.energy.mean()):.2f}  "
        f"energy std={float(cloud.energy.std()):.2f}"
    )


if __name__ == "__main__":
    main()
