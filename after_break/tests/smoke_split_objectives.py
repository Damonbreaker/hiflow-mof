"""One training step for each ablation-14 objective."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

from after_break.split_objectives import SplitObjectivePrior
from diffcsp.common.data_utils import (
    StandardScalerTorch,
    lattice_params_to_matrix_torch,
    lattice_polar_decompose_torch,
)

OPTIM = OmegaConf.create(
    {"use_lr_scheduler": False, "optimizer": {"_target_": "torch.optim.Adam", "lr": 1e-3}}
)
DATA = OmegaConf.create({"lattice_scale_method": "scale_length"})


def _crystal(material_id, count, energy, nodes):
    lengths = torch.tensor([[6.0, 6.2, 6.4]])
    angles = torch.tensor([[90.0, 95.0, 88.0]])
    lattice = lattice_params_to_matrix_torch(lengths, angles)
    return Data(
        atom_types=torch.randint(1, 20, (count,)),
        frac_coords=torch.rand(count, 3),
        lengths=lengths,
        angles=angles,
        lattice_polar=lattice_polar_decompose_torch(lattice),
        num_atoms=torch.tensor([count]),
        num_nodes=count,
        uma_node_features=nodes,
        material_id=material_id,
        energy_total=torch.tensor([energy]),
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        torch.save(
            {
                "train_ids": ["n0", "n1"],
                "train_pool": torch.randn(2, 8),
                "train_num_atoms": torch.tensor([4, 6]),
                "query_ids": ["m0", "m1"],
                "query_neighbor": torch.tensor([0, 1]),
            },
            root / "table.pt",
        )
        torch.save(
            {
                "material_ids": ["n0", "n1"],
                "node_embeddings": [torch.randn(4, 8), torch.randn(6, 8)],
            },
            root / "embed.pt",
        )
        crystals = []
        for material_id, count in (("n0", 4), ("n1", 6)):
            crystals.append(
                {
                    "mp_id": material_id,
                    "graph_arrays": (
                        torch.rand(count, 3),
                        torch.randint(1, 10, (count,)),
                        torch.tensor([6.0, 6.2, 6.4]),
                        torch.tensor([90.0, 95.0, 88.0]),
                        None,
                        None,
                        count,
                        None,
                    ),
                }
            )
        torch.save(crystals, root / "train.pt")
        batch = Batch.from_data_list(
            [
                _crystal("m0", 3, -100.0, torch.randn(3, 8)),
                _crystal("m1", 5, -80.0, torch.randn(5, 8)),
            ]
        )
        target = torch.cat(
            [batch.lengths / batch.num_atoms.view(-1, 1).float().pow(1 / 3), batch.angles],
            dim=-1,
        )
        scaler = StandardScalerTorch()
        scaler.fit(target)
        specs = (
            ("ascent", "mean", "cosine", "categorical"),
            ("delta_n", "sum", "l1", "categorical"),
            ("delta_n", "attn", "l1", "bitwise"),
            ("delta_lattice", "attn", "euclidean", "categorical"),
            ("delta_composition", "attn", "cosine", "categorical"),
            ("delta_composition", "attn", "jaccard", "categorical"),
        )
        for objective, pool_kind, distance, n_loss in specs:
            model = SplitObjectivePrior(
                objective=objective,
                pool_kind=pool_kind,
                distance=distance,
                n_loss=n_loss,
                neighbor_table_path=str(root / "table.pt"),
                train_embeddings_path=str(root / "embed.pt"),
                train_crystal_path=str(root / "train.pt"),
                latent_dim=8,
                node_feature_dim=8,
                hidden_dim=8,
                fc_num_layers=1,
                absolute_n_max=10,
                energy_n_basis=4,
                ascent_steps=2,
                optim=OPTIM,
                data=DATA,
            )
            model.log = lambda *args, **kwargs: None
            model.log_dict = lambda *args, **kwargs: None
            model.lattice_scaler = scaler
            model.setup()
            model.train()
            loss = model._shared_step(batch, "train")
            assert loss is not None, objective
            loss.backward()
            assert model.predictor[-1].weight.grad is not None, objective
            model.zero_grad(set_to_none=True)
            print(objective, pool_kind, distance, "ok")
    print("split objectives smoke ok")


if __name__ == "__main__":
    main()
