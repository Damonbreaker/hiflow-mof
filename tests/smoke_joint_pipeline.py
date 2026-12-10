"""CPU smoke checks for the joint model without loading UMA."""

from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

from aligned_pipeline.attention_vae import VAEAtomCompressor
from aligned_pipeline.composition import composition_logits_to_atom_types
from aligned_pipeline.joint_model import JointUMAGlobalFlow
from diffcsp.common.data_utils import StandardScalerTorch


class FakeFrozenEncoder(nn.Module):
    def __init__(self, num_targets=384, **kwargs):
        super().__init__()
        self.node_feature_dim = num_targets
        self.embedding = nn.Embedding(101, self.node_feature_dim)
        self.embedding.weight.requires_grad_(False)

    def encode_nodes(self, batch):
        features = self.embedding(batch.atom_types).detach()
        return [
            features[batch.batch == index]
            for index in range(batch.num_graphs)
        ]


class FakeLiveFlow(nn.Module):
    source_mode = "live"

    def __init__(self, **kwargs):
        super().__init__()
        self.gain = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        batch,
        *,
        source_lattice_mat,
        source_cemb=None,
        **kwargs,
    ):
        loss_lattice = (source_lattice_mat.mean() * self.gain).pow(2)
        loss_coord = 0.01 * self.gain.pow(2)
        if source_cemb is not None:
            loss_coord = loss_coord + 0.01 * source_cemb.mean().pow(2)
        return {
            "loss": loss_lattice + loss_coord,
            "loss_lattice": loss_lattice,
            "loss_coord": loss_coord,
            "loss_type": loss_coord.new_zeros(()),
        }


def _batch_and_scaler():
    items = [
        Data(
            atom_types=torch.tensor([6, 8, 8]),
            frac_coords=torch.rand(3, 3),
            lengths=torch.tensor([[4.0, 4.2, 4.4]]),
            angles=torch.tensor([[90.0, 91.0, 89.0]]),
            num_atoms=torch.tensor([3]),
            num_nodes=3,
        ),
        Data(
            atom_types=torch.tensor([14, 8]),
            frac_coords=torch.rand(2, 3),
            lengths=torch.tensor([[3.8, 3.9, 4.1]]),
            angles=torch.tensor([[88.0, 92.0, 90.0]]),
            num_atoms=torch.tensor([2]),
            num_nodes=2,
        ),
    ]
    batch = Batch.from_data_list(items)
    target = torch.cat(
        [
            batch.lengths
            / batch.num_atoms.view(-1, 1).float().pow(1.0 / 3.0),
            batch.angles,
        ],
        dim=-1,
    )
    scaler = StandardScalerTorch()
    scaler.fit(target)
    batch.scaled_lattice = scaler.transform(target)
    return batch, scaler, target


def _model(latent_dim=384):
    encoder = OmegaConf.create(
        {"_target_": "__main__.FakeFrozenEncoder"}
    )
    flow = OmegaConf.create({"_target_": "__main__.FakeLiveFlow"})
    optim = OmegaConf.create(
        {
            "use_lr_scheduler": False,
            "optimizer": {
                "_target_": "torch.optim.Adam",
                "lr": 1e-3,
            },
        }
    )
    data = OmegaConf.create({"lattice_scale_method": "scale_length"})
    return JointUMAGlobalFlow(
        encoder=encoder,
        flow=flow,
        latent_dim=latent_dim,
        hidden_dim=latent_dim,
        fc_num_layers=1,
        n_min=1,
        n_max=20,
        optim=optim,
        data=data,
        logging=OmegaConf.create({}),
    )


def main():
    torch.manual_seed(7)

    compressor = VAEAtomCompressor()
    z, mu, logvar, attention = compressor(torch.randn(5, 384))
    assert z.shape == mu.shape == logvar.shape == (1, 384)
    assert attention.shape == (1, 5)
    assert torch.allclose(attention.sum(), torch.tensor(1.0))

    logits = torch.full((5, 100), -20.0)
    logits[:, 5] = torch.log(torch.tensor(0.6))
    logits[:, 7] = torch.log(torch.tensor(0.4))
    atom_types = composition_logits_to_atom_types(
        logits, torch.tensor([5])
    )
    counts = torch.bincount(atom_types, minlength=101)
    assert atom_types.numel() == 5
    assert counts[6] == 3 and counts[8] == 2

    batch, scaler, target = _batch_and_scaler()
    assert torch.allclose(
        scaler.inverse_transform(batch.scaled_lattice), target, atol=1e-6
    )

    model = _model()
    model.lattice_scaler = scaler
    outputs = model(batch)
    losses = model._losses(batch, outputs)
    expected_keys = {
        "loss",
        "global_loss",
        "flow_loss",
        "n_loss",
        "lattice_loss",
        "composition_loss",
        "kld_loss",
        "attn_entropy",
        "flow_lattice_loss",
        "flow_coord_loss",
    }
    assert expected_keys.issubset(losses)
    assert outputs["flow"] is not None
    assert "source_atom_types" not in outputs
    assert outputs["source_lattice_mat"].shape == (2, 3, 3)
    assert outputs["z"].shape == (2, 384)

    model.zero_grad(set_to_none=True)
    losses["flow_loss"].backward(retain_graph=True)
    assert model.lattice_head[-1].weight.grad is not None
    assert model.composition_head[-1].weight.grad is None
    assert all(parameter.grad is None for parameter in model.n_head.parameters())
    assert model.flow.gain.grad is not None

    model.zero_grad(set_to_none=True)
    losses["loss"].backward()
    assert model.composition_head[-1].weight.grad is not None
    assert any(parameter.grad is not None for parameter in model.n_head.parameters())
    assert all(
        parameter.grad is None and not parameter.requires_grad
        for parameter in model.encoder.embedding.parameters()
    )

    cached_model = _model()
    cached_model.lattice_scaler = scaler
    batch.uma_node_features = torch.randn(batch.num_nodes, 384)

    def encoder_must_not_run(_):
        raise AssertionError("cached UMA features should bypass live encoder")

    cached_model.encoder.encode_nodes = encoder_must_not_run
    cached_outputs = cached_model(batch)
    assert cached_outputs["z"].shape == (2, 384)

    assert model.compressor.d_model == 384
    assert model.compressor.latent_dim == 384
    print("joint pipeline smoke checks passed")


if __name__ == "__main__":
    main()
