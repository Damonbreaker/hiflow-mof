#!/usr/bin/env python3
"""Smoke: chunk CFM has no lattice; neighbour-start + both lattice modes wire up."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from chunk_flow import ChunkFlow, FlowConfig  # noqa: E402
from lattice_head import CellLatticeHead, cell_to_params, params_to_cell  # noqa: E402


def test_no_lattice_in_chunk_net():
    m = ChunkFlow(FlowConfig(hidden=32, layers=2, predict_types=True))
    names = [n for n, _ in m.named_parameters()]
    assert not any("lattice" in n.lower() for n in names), names
    assert m.net.out_type is not None
    assert not hasattr(m.net, "out_lattice")


def test_neighbour_start_loss_and_sample():
    B, n = 2, 6
    model = ChunkFlow(FlowConfig(hidden=32, layers=2, train_start="neighbour"))
    rel = torch.randn(B * n, 3)
    batch = {
        "atom_types": torch.randint(1, 20, (B * n,)),
        "atom_types_start": torch.randint(1, 20, (B * n,)),
        "rel": rel,
        "rel_start": rel + 0.3 * torch.randn_like(rel),
        "num_atoms": torch.tensor([n, n]),
        "kind": torch.tensor([0, 1]),
        "y": torch.zeros(B),
        "batch": torch.repeat_interleave(torch.arange(B), n),
        "freeze": torch.zeros(B * n, dtype=torch.bool),
    }
    out = model.forward_loss(batch)
    assert torch.isfinite(out["loss"])
    rel_s, types_s = model.sample(batch, n_steps=5, start_rel=batch["rel_start"], noise_scale=0.1)
    assert rel_s.shape == rel.shape
    assert types_s.shape == batch["atom_types"].shape


def test_lattice_head_inherit_vs_predict():
    cell = np.eye(3) * 10.0
    L, A = cell_to_params(cell)
    assert abs(L[0] - 10) < 1e-6
    cell2 = params_to_cell(L, A)
    assert cell2.shape == (3, 3)

    head = CellLatticeHead(hidden=64, residual=True)
    y = torch.zeros(4)
    neigh = torch.tensor([[10.0, 10.0, 10.0, 90.0, 90.0, 90.0]] * 4)
    tgt = neigh + torch.randn_like(neigh) * 0.1
    loss = head.loss(y, neigh, tgt)["loss"]
    assert torch.isfinite(loss)
    pred = head(y, neigh)
    assert pred.shape == (4, 6)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "lat.pt"
        torch.save(
            {
                "state_dict": head.state_dict(),
                "residual": True,
                "y_bins": 32,
                "mlp_hidden": 64,
                "y_mean": 0.0,
                "y_std": 1.0,
            },
            path,
        )
        loaded = CellLatticeHead.load_bundle(path)
        assert loaded.residual


def test_noise_start_still_works():
    model = ChunkFlow(FlowConfig(hidden=32, layers=2, train_start="noise"))
    n = 5
    batch = {
        "atom_types": torch.randint(1, 10, (n,)),
        "rel": torch.randn(n, 3),
        "num_atoms": torch.tensor([n]),
        "kind": torch.tensor([0]),
        "y": torch.zeros(1),
        "batch": torch.zeros(n, dtype=torch.long),
    }
    out = model.forward_loss(batch)
    assert torch.isfinite(out["loss"])


if __name__ == "__main__":
    test_no_lattice_in_chunk_net()
    test_neighbour_start_loss_and_sample()
    test_lattice_head_inherit_vs_predict()
    test_noise_start_still_works()
    print("OK ablation_31 smoke")
