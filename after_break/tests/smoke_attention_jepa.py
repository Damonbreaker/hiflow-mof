"""CPU check: extensive attention keeps a count, and the JEPA step backprops."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

from after_break.attention_jepa import AttentionJEPAPrior, ExtensiveAttentionPool

OPTIM = OmegaConf.create(
    {"use_lr_scheduler": False, "optimizer": {"_target_": "torch.optim.Adam", "lr": 1e-3}}
)
DATA = OmegaConf.create({"lattice_scale_method": "scale_length"})


def _batch(specs):
    items = []
    for material_id, count, energy in specs:
        items.append(
            Data(
                atom_types=torch.randint(1, 20, (count,)),
                frac_coords=torch.rand(count, 3),
                lengths=torch.tensor([[6.0, 6.2, 6.4]]),
                angles=torch.tensor([[90.0, 95.0, 88.0]]),
                num_atoms=torch.tensor([count]),
                num_nodes=count,
                uma_node_features=torch.ones(count, 8),
                material_id=material_id,
                energy_total=torch.tensor([energy]),
            )
        )
    return Batch.from_data_list(items)


def main() -> None:
    pool = ExtensiveAttentionPool(8, energy_dim=4, hidden_dim=8)
    one = torch.ones(1, 8)
    two = torch.ones(2, 8)
    with torch.no_grad():
        z1 = pool(one, torch.zeros(1, dtype=torch.long), None, n_max=4)
        z2 = pool(two, torch.zeros(2, dtype=torch.long), None, n_max=4)
    assert torch.allclose(z2, 2 * z1), (z1, z2)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        nodes = {
            "n0": torch.ones(4, 8),
            "n1": torch.ones(6, 8),
        }
        torch.save(
            {
                "train_ids": ["n0", "n1"],
                "train_pool": torch.zeros(2, 8),
                "train_num_atoms": torch.tensor([4, 6]),
                "query_ids": ["m0", "m1"],
                "query_neighbor": torch.tensor([0, 1]),
            },
            root / "table.pt",
        )
        torch.save(
            {
                "material_ids": ["n0", "n1"],
                "node_embeddings": [nodes["n0"], nodes["n1"]],
            },
            root / "embed.pt",
        )
        model = AttentionJEPAPrior(
            neighbor_table_path=str(root / "table.pt"),
            train_embeddings_path=str(root / "embed.pt"),
            latent_dim=8,
            node_feature_dim=8,
            hidden_dim=8,
            fc_num_layers=1,
            absolute_n_max=4,
            energy_n_basis=4,
            optim=OPTIM,
            data=DATA,
        )
        model.log = lambda *args, **kwargs: None
        model.log_dict = lambda *args, **kwargs: None
        model.setup()
        batch = _batch((("m0", 3, -100.0), ("m1", 5, -80.0)))
        model.train()
        loss = model._shared_step(batch, "train")
        loss.backward()
        assert model.pool_attn.student_gate.weight.grad is not None
        assert model.pool_attn.teacher_gate.weight.grad is not None
        assert model.delta_head.weight.grad is not None
        assert model.predictor[-1].weight.grad is not None
    print("attention jepa smoke ok")


if __name__ == "__main__":
    main()
