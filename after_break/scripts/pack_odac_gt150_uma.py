#!/usr/bin/env python3
"""Pack per-file UMA caches for the N>150 CSVs.

Looks up <uma-root>/{train,val,test}/<material_id>_uma_s_1p2_odac_l012.pt.
The FairChem split directory is not the generative split: a crystal in
gen train may live under uma-root/val. Skips a split whose sidecar json
already matches the CSV row count, so a walltime resume does not reload it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import torch


def _safe(text: str) -> str:
    return text.replace("/", "_").replace(" ", "_").replace("\\", "_")


def _load_node(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        if "node_emb_l012" in payload:
            tensor = payload["node_emb_l012"]
        elif "node_embeddings" in payload:
            tensor = payload["node_embeddings"]
        else:
            raise KeyError(f"{path}: no node_emb_l012")
    else:
        tensor = payload
    tensor = torch.as_tensor(tensor, dtype=torch.float32).contiguous()
    if tensor.ndim != 2 or tensor.shape[-1] != 384:
        raise ValueError(f"{path}: expected [N,384], got {tuple(tensor.shape)}")
    return tensor


def _find(uma_root: Path, material_id: str, model_tag: str) -> Path | None:
    name = f"{_safe(material_id)}_{model_tag}_odac_l012.pt"
    for split_dir in ("train", "val", "test"):
        cand = uma_root / split_dir / name
        if cand.is_file():
            return cand
    flat = uma_root / name
    return flat if flat.is_file() else None


def pack_split(csv_path: Path, uma_root: Path, out_path: Path, model_tag: str) -> None:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    sidecar = Path(str(out_path) + ".done")
    if sidecar.is_file() and out_path.is_file():
        recorded = json.loads(sidecar.read_text())
        if int(recorded.get("n", -1)) == len(rows):
            print(f"skip {out_path.name}: {len(rows)} already packed", flush=True)
            return
    ids: list[str] = []
    embeddings: list[torch.Tensor] = []
    counts: list[int] = []
    missing: list[str] = []
    for i, row in enumerate(rows):
        material_id = str(row["material_id"])
        found = _find(uma_root, material_id, model_tag)
        if found is None:
            missing.append(material_id)
            continue
        feat = _load_node(found)
        expected = int(row["natoms"])
        if int(feat.shape[0]) != expected:
            raise SystemExit(
                f"{material_id}: embedding N={feat.shape[0]} csv N={expected}"
            )
        ids.append(material_id)
        embeddings.append(feat)
        counts.append(expected)
        if (i + 1) % 2000 == 0:
            print(f"  {csv_path.name}: {i + 1}/{len(rows)}", flush=True)
    if missing:
        print(f"ERROR: {len(missing)}/{len(rows)} missing under {uma_root}", file=sys.stderr)
        for material_id in missing[:20]:
            print(f"  missing {material_id}", file=sys.stderr)
        raise SystemExit(1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "split": csv_path.stem,
            "dataset": "odac_gt150",
            "feature_dim": 384,
            "representation": "l0_l1_l2",
            "model_name": "uma-s-1p2",
            "task_name": "odac",
            "num_crystals": len(ids),
            "material_ids": ids,
            "num_atoms": torch.tensor(counts, dtype=torch.long),
            "node_embeddings": embeddings,
            "metadata": {"uma_root": str(uma_root), "csv": str(csv_path)},
        },
        out_path,
    )
    sidecar.write_text(json.dumps({"n": len(ids)}))
    print(f"saved {len(ids)} → {out_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv-dir", type=Path, required=True)
    p.add_argument("--uma-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--model-tag", default="uma_s_1p2")
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = p.parse_args()
    uma_root = args.uma_root.expanduser().resolve()
    if not uma_root.is_dir():
        raise SystemExit(f"uma-root not a directory: {uma_root}")
    for split in args.splits:
        csv_path = args.csv_dir.expanduser().resolve() / f"{split}.csv"
        if not csv_path.is_file():
            raise SystemExit(f"missing {csv_path}")
        pack_split(
            csv_path,
            uma_root,
            args.out_dir.expanduser().resolve() / f"{split}_uma_l012.pt",
            args.model_tag,
        )


if __name__ == "__main__":
    main()
