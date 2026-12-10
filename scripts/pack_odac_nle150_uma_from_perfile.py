#!/usr/bin/env python3
"""Pack existing ODAC25 per-file UMA embeds → joint split caches for odac_nle150.

No UMA forward. Reuses:
  <uma_root>/{train,val}/<select_key>_uma_s_1p2_odac_l012.pt
    with key node_emb_l012 [N,384]

CSV material_id == select_key (from build_odac_cdvae_csvs.py).

Example (Pragya login or compute — CPU fine):
  python scripts/pack_odac_nle150_uma_from_perfile.py \\
    --csv-dir data/odac_nle150 \\
    --uma-root $HOME/~scratch/Jatin/Proj1/odac25_uma/data/uma_nodes_l012 \\
    --out-dir outputs/uma_embeddings/odac_nle150
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch


def _safe(s: str) -> str:
    return s.replace("/", "_").replace(" ", "_").replace("\\", "_")


def _candidate_paths(uma_root: Path, material_id: str, model_tag: str = "uma_s_1p2") -> list[Path]:
    stem = f"{_safe(material_id)}_{model_tag}_odac_l012.pt"
    out = []
    for split_dir in ("train", "val", "test"):
        out.append(uma_root / split_dir / stem)
    # also flat
    out.append(uma_root / stem)
    return out


def _load_node(path: Path) -> torch.Tensor:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        if "node_emb_l012" in payload:
            t = payload["node_emb_l012"]
        elif "node_embeddings" in payload:
            t = payload["node_embeddings"]
        else:
            raise KeyError(f"{path}: no node_emb_l012 (keys={list(payload)[:12]})")
    else:
        t = payload
    t = torch.as_tensor(t, dtype=torch.float32)
    if t.ndim != 2 or t.shape[-1] != 384:
        raise ValueError(f"{path}: expected [N,384], got {tuple(t.shape)}")
    return t


def pack_split(
    csv_path: Path,
    uma_root: Path,
    out_path: Path,
    *,
    model_tag: str,
) -> None:
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"empty CSV: {csv_path}")
    if "material_id" not in rows[0]:
        raise SystemExit(f"{csv_path}: missing material_id column")

    material_ids: list[str] = []
    node_embeddings: list[torch.Tensor] = []
    num_atoms: list[int] = []
    missing: list[str] = []

    for i, row in enumerate(rows):
        mid = str(row["material_id"])
        found = None
        for cand in _candidate_paths(uma_root, mid, model_tag=model_tag):
            if cand.is_file():
                found = cand
                break
        if found is None:
            missing.append(mid)
            continue
        feat = _load_node(found)
        material_ids.append(mid)
        node_embeddings.append(feat)
        num_atoms.append(int(feat.shape[0]))
        if (i + 1) % 2000 == 0:
            print(f"  {csv_path.name}: {i+1}/{len(rows)}", flush=True)

    if missing:
        print(
            f"ERROR: {len(missing)}/{len(rows)} missing embeds under {uma_root}",
            file=sys.stderr,
        )
        for m in missing[:20]:
            print(f"  missing {m}", file=sys.stderr)
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more", file=sys.stderr)
        raise SystemExit(1)

    if len(material_ids) != len(rows):
        raise SystemExit("internal count mismatch")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "split": csv_path.stem,
        "dataset": "odac_nle150",
        "feature_dim": 384,
        "representation": "l0_l1_l2",
        "model_name": "uma-s-1p2",
        "task_name": "odac",
        "num_crystals": len(material_ids),
        "material_ids": material_ids,
        "num_atoms": torch.tensor(num_atoms, dtype=torch.long),
        "node_embeddings": node_embeddings,
        "metadata": {
            "source": "pack_odac_nle150_uma_from_perfile",
            "uma_root": str(uma_root),
            "csv": str(csv_path),
        },
    }
    torch.save(payload, out_path)
    print(f"saved {len(material_ids)} → {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument(
        "--uma-root",
        type=Path,
        required=True,
        help="Root with train/ and val/ per-file *_odac_l012.pt",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="e.g. outputs/uma_embeddings/odac_nle150",
    )
    ap.add_argument("--model-tag", default="uma_s_1p2")
    ap.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
    )
    args = ap.parse_args()

    uma_root = args.uma_root.expanduser().resolve()
    csv_dir = args.csv_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if not uma_root.is_dir():
        raise SystemExit(f"uma-root not a directory: {uma_root}")

    for sp in args.splits:
        csv_path = csv_dir / f"{sp}.csv"
        if not csv_path.is_file():
            raise SystemExit(f"missing {csv_path}")
        pack_split(
            csv_path,
            uma_root,
            out_dir / f"{sp}_uma_l012.pt",
            model_tag=args.model_tag,
        )


if __name__ == "__main__":
    main()
