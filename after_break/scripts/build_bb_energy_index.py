"""Ablation 19d Phase 2: join MOFid BB tags with property-cloud geometry keys.

    python after_break/scripts/build_bb_energy_index.py \\
        --cloud after_break/ablation_7_energy_cond/property_cloud_train.pt \\
        --bb-jsonl after_break/ablation_19d_atomflow/results/bb_index_train.jsonl \\
        --out after_break/ablation_19d_atomflow/results/bb_energy_index.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from after_break.property_cloud import PropertyCloud


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cloud", required=True)
    parser.add_argument("--bb-jsonl", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cloud = PropertyCloud.load(args.cloud)
    id_to_cloud = {mid: i for i, mid in enumerate(cloud.material_ids)}

    material_ids: list[str] = []
    cloud_indices: list[int] = []
    nodes: list[list[str]] = []
    linkers: list[list[str]] = []
    fallback: list[list[str]] = []
    mofid_ok: list[bool] = []
    energies: list[float] = []
    natoms: list[int] = []

    n_miss = 0
    with Path(args.bb_jsonl).open() as fh:
        for line in fh:
            rec = json.loads(line)
            mid = str(rec["material_id"])
            if mid not in id_to_cloud:
                n_miss += 1
                continue
            idx = id_to_cloud[mid]
            material_ids.append(mid)
            cloud_indices.append(idx)
            nodes.append(list(rec.get("nodes") or []))
            linkers.append(list(rec.get("linkers") or []))
            fallback.append(list(rec.get("fallback") or []))
            mofid_ok.append(bool(rec.get("mofid_ok")))
            energies.append(float(cloud.energy[idx]))
            natoms.append(int(cloud.num_atoms[idx]))

    payload = {
        "material_ids": material_ids,
        "cloud_indices": torch.tensor(cloud_indices, dtype=torch.long),
        "energy": torch.tensor(energies, dtype=torch.float32),
        "num_atoms": torch.tensor(natoms, dtype=torch.long),
        "nodes": nodes,
        "linkers": linkers,
        "fallback": fallback,
        "mofid_ok": mofid_ok,
        "cloud_path": str(Path(args.cloud).resolve()),
        "bb_jsonl": str(Path(args.bb_jsonl).resolve()),
        "n_cloud_miss": n_miss,
        "n_mofid_ok": int(sum(mofid_ok)),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    print(
        f"wrote {out}  n={len(material_ids)}  mofid_ok={payload['n_mofid_ok']}  "
        f"cloud_miss={n_miss}",
        flush=True,
    )


if __name__ == "__main__":
    main()
