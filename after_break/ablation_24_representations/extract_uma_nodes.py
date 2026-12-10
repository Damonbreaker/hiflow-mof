#!/usr/bin/env python3
"""Frozen UMA-s-1p2 (task odac) invariant node features for every cached crystal.

Rows follow ``rep_<split>.pt`` (same order, same atom order as ``build_repr_cache.py``), features are
l0 (128) + ||l1|| (128) + ||l2|| (128) per atom, stored in fp16.

    python extract_uma_nodes.py --csv <split>.csv --rep-cache <rep_split.pt> --out <uma_split.pt> \
        --ckpt <uma-s-1p2.pt> [--shard 0 --n-shards 2] [--max-rows N]

Needs fairchem (UMA env). Shards write ``<out>.shard<k>`` and ``--merge`` joins them.
"""
from __future__ import annotations

import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CH = 128


def invariants(node: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if node.shape[2] == CH:
        sph = node
    elif node.shape[1] == CH:
        sph = node.transpose(1, 2)
    else:
        raise RuntimeError(f"unexpected node embedding shape {tuple(node.shape)}")
    l0 = sph[:, 0, :]
    l1 = sph[:, 1:4, :].square().sum(1).clamp_min(eps).sqrt()
    l2 = sph[:, 4:9, :].square().sum(1).clamp_min(eps).sqrt()
    return torch.cat([l0, l1, l2], -1)


def load_backbone(ckpt: str, device: str):
    from fairchem.core.units.mlip_unit import load_predict_unit

    pred = load_predict_unit(ckpt, device=device)
    model = pred.model.module if hasattr(pred.model, "module") else pred.model
    model.to(torch.device(device))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return pred, model.backbone


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rep-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out = Path(args.out)
    if args.merge:
        parts = [torch.load(f"{out}.shard{k}", weights_only=False) for k in range(args.n_shards)]
        by_id = {m: f for p in parts for m, f in zip(p["material_id"], p["feats"])}
        ids = [m for m in torch.load(args.rep_cache, weights_only=False)["material_id"] if m in by_id]
        feats = [by_id[m] for m in ids]
        torch.save({"material_id": ids, "feats": feats, "dim": 3 * CH}, out)
        print(f"merged {len(ids)} crystals -> {out}")
        return

    from ase.io import read
    from fairchem.core.datasets import data_list_collater
    from fairchem.core.datasets.atomic_data import AtomicData

    meta = torch.load(args.rep_cache, weights_only=False)
    mids = meta["material_id"]
    df = pd.read_csv(args.csv, usecols=["material_id", "cif"]).set_index("material_id")
    n = len(mids) if not args.max_rows else min(args.max_rows, len(mids))
    idx = list(range(args.shard, n, args.n_shards))
    pred, backbone = load_backbone(args.ckpt, args.device)
    dev = torch.device(args.device)
    feats, got, t0 = [], [], time.time()
    for c, i in enumerate(idx):
        mid = mids[i]
        atoms = read(io.StringIO(df.loc[mid, "cif"]), format="cif")
        atoms.info.setdefault("charge", 0)
        atoms.info.setdefault("spin", 0)
        assert len(atoms) == len(meta["records"][i]["Z"]), f"{mid}: atom count mismatch with the rep cache"
        data = AtomicData.from_ase(atoms, task_name="odac", r_edges=False)
        batch = data_list_collater([data], otf_graph=True).to(dev)
        with torch.no_grad():
            if c == 0:  # the predictor's first call finishes moving the model's non-buffer tensors to the GPU
                try:
                    pred.predict(batch)
                except Exception as exc:
                    print("predict() warm-up failed:", repr(exc)[:200])
            o = backbone.forward(batch)
        node = o["node_embedding"] if "node_embedding" in o else o["node_emb"]
        feats.append(invariants(node.detach().float()).half().cpu())
        got.append(mid)
        if c % 200 == 0:
            print(f"[shard {args.shard}] {c}/{len(idx)} {time.time() - t0:.0f}s ({(c + 1) / (time.time() - t0):.1f}/s)", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    dst = f"{out}.shard{args.shard}" if args.n_shards > 1 else str(out)
    torch.save({"material_id": got, "feats": feats, "dim": 3 * CH, "idx": idx}, dst)
    print(f"wrote {dst} ({len(got)} crystals, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
