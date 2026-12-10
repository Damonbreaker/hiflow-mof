#!/usr/bin/env python3
"""Smoke: SBU extract/stitch + one-step ChunkFlow train/sample on real ODAC CIFs.

  /home/user/anaconda3/bin/python after_break/ablation_27_chunk_flow/tests/smoke_ablation27.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ABL = HERE.parent
ROOT = ABL.parents[1]
sys.path.insert(0, str(ABL))
sys.path.insert(0, str(ROOT / "after_break" / "ablation_21_cg_gnn"))

from chunks import (  # noqa: E402
    build_cell_record,
    cell_from_cif,
    chunk_to_dict,
    dict_to_chunk,
    extract_chunks,
    stitch_chunks,
)
from dataset import ChunkDataset, chunk_to_batch, collate_chunks  # noqa: E402
from local_flow import ChunkFlow, FlowConfig  # noqa: E402


def find_csv() -> Path:
    cands = [
        ROOT / "baselines/crystalflow/data/odac_nle150/test.csv",
        ROOT / "data/odac_nle150_prop_h2o_up_mean_fd/test.csv",
        ROOT / "data/odac_nle150/test.csv",
    ]
    for p in cands:
        if p.is_file():
            return p
    raise SystemExit("no ODAC test.csv found")


csv = Path(sys.argv[1]) if len(sys.argv) > 1 else find_csv()
df = pd.read_csv(csv).head(4)
print("csv", csv, "n", len(df))

# --- extract / stitch identity ---
all_chunks = []
for _, row in df.iterrows():
    Z, frac, cell = cell_from_cif(str(row["cif"]))
    rec = build_cell_record(
        Z, frac, cell,
        material_id=str(row.get("material_id", "")),
        mof_name=str(row.get("mof_name", "")),
        y=float(row.get("energy_total", 0.0)),
    )
    chs = extract_chunks(rec, drop_guest=True, n_min=3, n_max=40)
    assert chs, f"no chunks for {row.get('mof_name')}"
    # identity stitch
    refined = {ch.sbu_index: ch.rel.copy() for ch in chs}
    Z2, frac2, cell2 = stitch_chunks(rec, refined)
    assert Z2.shape == Z.shape
    # Cartesians of refined SBUs should match (wrapped frac may differ by lattice image)
    cart0 = (rec.cent[rec.sbu] + rec.rel)
    cart1 = frac2 @ cell2
    # compare only atoms belonging to refined SBUs, after aligning by MIC
    for ch in chs:
        idx = ch.atom_indices
        d = cart1[idx] - cart0[idx]
        # project MIC in frac then back
        df_ = (d @ np.linalg.inv(cell2) + 0.5) % 1.0 - 0.5
        err = np.linalg.norm(df_ @ cell2, axis=1).max()
        assert err < 1e-3, err
    all_chunks.extend(chunk_to_dict(ch) for ch in chs)
    print(
        f"  {row.get('mof_name')}: atoms={len(Z)} chunks={len(chs)} "
        f"sizes={[c.n for c in chs]} kinds={[c.kind for c in chs]}"
    )

assert len(all_chunks) >= 2
print("extract/stitch OK", "n_chunks", len(all_chunks))

# --- tiny train + sample ---
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cache = td / "chunks.pt"
    meta = {"y_mean": 0.0, "y_std": 1.0, "n_chunks": len(all_chunks)}
    torch.save({"chunks": all_chunks, "meta": meta}, cache)
    ds = ChunkDataset(cache, freeze_frac=0.2)
    batch = collate_chunks([ds[i] for i in range(min(4, len(ds)))])
    model = ChunkFlow(FlowConfig(hidden=32, layers=2, cond_dim=1, sigma=0.5))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for _ in range(8):
        out = model.forward_loss(batch)
        opt.zero_grad()
        out["loss"].backward()
        opt.step()
        losses.append(float(out["loss"].item()))
    print("train losses", [f"{x:.4f}" for x in losses])
    assert np.isfinite(losses[-1])

    ch = dict_to_chunk(all_chunks[0])
    b1 = chunk_to_batch(ch, freeze_frac=0.2)
    rel0 = b1["rel"].clone()
    rel1 = model.sample(b1, n_steps=10, start_rel=rel0, noise_scale=0.2)
    assert rel1.shape == rel0.shape
    rms = (rel1 - rel0).pow(2).mean().sqrt().item()
    print("sample rms vs start", f"{rms:.4f}")
    ckpt = td / "model.pt"
    torch.save({**model.state_dict_bundle(), "y_mean": 0.0, "y_std": 1.0}, ckpt)
    m2 = ChunkFlow.load_bundle(ckpt)
    assert sum(p.numel() for p in m2.parameters()) == sum(p.numel() for p in model.parameters())

print("SMOKE OK")
