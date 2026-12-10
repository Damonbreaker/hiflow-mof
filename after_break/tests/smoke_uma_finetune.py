"""CPU checks for the fine-tunable UMA decoder with a fake eSCN backbone.

FairChem is not needed: ``UMAEncoderWrap._ensure_loaded`` is patched to
install a small backbone with the same surface (``blocks``, ``norm``,
``regress_config``, ``activation_checkpoint_chunk_size``, ``node_embedding``).
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import torch
import torch.nn as nn
from omegaconf import OmegaConf

import after_break.seq_flow as seq_flow
from after_break.tests.smoke_seq_pipeline import DATA, OPTIM, _batch, make_prior
from after_break.uma_finetune import (
    FineTunableUMAEncoder,
    FineTunableUMAVelocityDecoder,
    L1VectorCoordHead,
)
from cdvae.pl_modules.encoder_uma import UMAEncoderWrap

CHANNELS = 128


@dataclasses.dataclass
class FakeRegressConfig:
    direct_forces: bool = False
    forces: bool = True
    stress: bool = True
    hessian: bool = False


class FakeBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(CHANNELS, CHANNELS)
        self.activation_checkpoint_chunk_size = 64

    def forward(self, x):
        return x + torch.tanh(self.lin(x))


class FakeBackbone(nn.Module):
    def __init__(self, num_blocks=4):
        super().__init__()
        self.embed = nn.Linear(3, 9 * CHANNELS)
        self.blocks = nn.ModuleList(FakeBlock() for _ in range(num_blocks))
        self.norm = nn.LayerNorm(CHANNELS)
        self.regress_config = FakeRegressConfig()
        self.activation_checkpoint_chunk_size = 64

    def forward(self, batch):
        x = self.embed(batch.pos).view(-1, 9, CHANNELS)
        for block in self.blocks:
            x = block(x)
        return {"node_embedding": self.norm(x)}


class FakeBatch(SimpleNamespace):
    def to(self, device):
        return FakeBatch(pos=self.pos.to(device))


class FakeAtomicData:
    @staticmethod
    def from_ase(atoms, task_name=None, r_edges=False):
        return FakeBatch(pos=torch.tensor(atoms.get_positions(), dtype=torch.float32))


def fake_ensure_loaded(self, runtime_device):
    if self._backbone is not None:
        self._torch_device = runtime_device
        self._sync_trainable_device(runtime_device)
        return
    model = nn.Module()
    model.backbone = FakeBackbone()
    for param in model.parameters():
        param.requires_grad_(False)
    object.__setattr__(self, "_predictor", None)
    object.__setattr__(self, "_model", model)
    object.__setattr__(self, "_backbone", model.backbone)
    self._AtomicData = FakeAtomicData
    self._data_list_collater = lambda items, otf_graph=True: items[0]
    self._torch_device = runtime_device
    self._sync_trainable_device(runtime_device)


UMAEncoderWrap._ensure_loaded = fake_ensure_loaded

ENCODER_KW = dict(
    num_targets=384, node_dim=CHANNELS, node_feature_dim=384,
    representation="l0_l1_l2", device="cpu",
)


def check_encoder():
    enc = FineTunableUMAEncoder(trainable_blocks=2, **ENCODER_KW)
    backbone = enc._backbone
    assert backbone.regress_config.forces is False and backbone.regress_config.stress is False
    assert all(
        m.activation_checkpoint_chunk_size is None
        for m in backbone.modules() if hasattr(m, "activation_checkpoint_chunk_size")
    )
    trainable = {n for n, p in backbone.named_parameters() if p.requires_grad}
    assert trainable == {
        "blocks.2.lin.weight", "blocks.2.lin.bias", "blocks.3.lin.weight",
        "blocks.3.lin.bias", "norm.weight", "norm.bias",
    }, trainable
    keys = set(enc.state_dict())
    assert any(k.startswith("uma_trainable.") for k in keys)
    assert not any("embed" in k for k in keys)
    try:
        FineTunableUMAEncoder(trainable_blocks=5, **ENCODER_KW)
    except ValueError:
        pass
    else:
        raise AssertionError("trainable_blocks > num blocks must fail")


def decoder_inputs(num_atoms):
    b = num_atoms.shape[0]
    total = int(num_atoms.sum())
    lattice = torch.diag_embed(torch.tensor([[8.0, 9.0, 10.0]] * b))
    return dict(
        t=torch.randn(b, 256),
        atom_types=torch.randint(1, 30, (total,)),
        frac_coords=torch.rand(total, 3),
        lattices_rep=torch.randn(b, 6),
        num_atoms=num_atoms,
        node2graph=torch.repeat_interleave(torch.arange(b), num_atoms),
        lattices_mat=lattice,
        cemb=torch.randn(b, 384),
    )


def check_decoder():
    dec = FineTunableUMAVelocityDecoder(
        uma_trainable_blocks=2, uma_device="cpu", latent_dim=256, cemb_dim=384,
        type_out_dim=28,
    )
    num_atoms = torch.tensor([4, 6])
    lattice, coord, types = dec(**decoder_inputs(num_atoms))
    assert dec.last_node_features.shape == (10, 384)
    assert bool(dec.last_node_valid.all())
    (lattice.sum() + coord.sum() + types.sum()).backward()
    blocks = dec.uma._backbone.blocks
    assert blocks[3].lin.weight.grad is not None and blocks[3].lin.weight.grad.abs().sum() > 0
    assert blocks[0].lin.weight.grad is None

    dec.zero_grad(set_to_none=True)
    dec.uma_grad_enabled = False
    lattice, coord, types = dec(**decoder_inputs(num_atoms))
    (lattice.sum() + coord.sum() + types.sum()).backward()
    assert blocks[3].lin.weight.grad is None
    assert dec.coord_out.weight.grad is not None


def check_vector_head():
    head = L1VectorCoordHead(384, CHANNELS)
    fused = torch.randn(5, 384)
    l1 = torch.randn(5, 3, CHANNELS)
    cell = torch.tensor([[8.0, 0.0, 0.0], [2.0, 9.0, 0.0], [1.0, 3.0, 10.0]])
    head.l1, head.cell_inv = l1, torch.linalg.inv(cell).expand(5, 3, 3)
    v_frac = head(fused)
    v_cart = torch.einsum("nmc,nc->nm", l1, head.gate(fused))
    assert torch.allclose(v_frac @ cell, v_cart, atol=1e-4)

    # Rotating the l=1 vectors and the cell together leaves v_frac unchanged.
    q, _ = torch.linalg.qr(torch.randn(3, 3))
    head.l1 = torch.einsum("ij,njc->nic", q, l1)
    head.cell_inv = torch.linalg.inv(cell @ q.T).expand(5, 3, 3)
    assert torch.allclose(head(fused), v_frac, atol=1e-4)

    # xyz[m] = sign[m] * l1[order[m]]
    head = L1VectorCoordHead(384, CHANNELS, axis_order=(2, 0, 1), axis_sign=(1.0, -1.0, 1.0))
    head.l1, head.cell_inv = l1, torch.eye(3).expand(5, 3, 3)
    w = head.gate(fused)
    expect = torch.stack(
        [
            torch.einsum("nc,nc->n", l1[:, 2], w),
            -torch.einsum("nc,nc->n", l1[:, 0], w),
            torch.einsum("nc,nc->n", l1[:, 1], w),
        ],
        dim=-1,
    )
    assert torch.allclose(head(fused), expect, atol=1e-4)

    dec = FineTunableUMAVelocityDecoder(
        uma_trainable_blocks=2, uma_device="cpu", latent_dim=256, cemb_dim=384,
        type_out_dim=28, coord_head="vector",
    )
    num_atoms = torch.tensor([4, 6])
    inputs = decoder_inputs(num_atoms)
    lattice, coord, types = dec(**inputs)
    assert coord.shape == (10, 3)
    assert dec.coord_out.l1.shape == (10, 3, CHANNELS)
    # lattices_mat is diag(8, 9, 10): the ASE cell UMA sees is the same.
    assert torch.allclose(
        dec.coord_out.cell_inv[0], torch.diag(1.0 / torch.tensor([8.0, 9.0, 10.0])), atol=1e-5
    )
    coord.square().sum().backward()
    assert dec.coord_out.gate.weight.grad is not None
    assert dec.uma._backbone.blocks[3].lin.weight.grad.abs().sum() > 0


def check_flow(coord_head="scalar"):
    batch, scaler = _batch()
    prior = make_prior(scaler)
    seq_flow.load_prior_run = lambda run_dir, device: (prior, None, "stub.ckpt")
    flow_cfg = OmegaConf.create(
        {
            "_target_": "diffcsp.pl_modules.flow.CSPFlow",
            "time_dim": 256, "latent_dim": 0, "latent_cemb_dim": 384,
            "cost_type": 1.0, "cost_coord": 10.0, "cost_lattice": 1.0,
            "max_neighbors": 20, "radius": 7.0, "timesteps": 1000,
            "source_mode": "live", "lattice_polar": True, "lattice_polar_sigma": 0.1,
            "type_encoding": "table", "ot": False,
            "decoder": {
                "_target_": "after_break.uma_finetune.FineTunableUMAVelocityDecoder",
                "uma_trainable_blocks": 2, "uma_device": "cpu", "node_dim": 384,
                "cemb_dim": 384, "type_out_dim": 28, "pred_type": True,
                "coord_head": coord_head,
            },
            "beta_scheduler": {
                "_target_": "diffcsp.pl_modules.diff_utils.BetaScheduler",
                "timesteps": 1000, "scheduler_mode": "cosine",
            },
            "sigma_scheduler": {
                "_target_": "diffcsp.pl_modules.diff_utils.SigmaScheduler",
                "timesteps": 1000, "sigma_begin": 0.005, "sigma_end": 0.5,
            },
        }
    )
    model = seq_flow.UMASequentialFlow(
        flow=flow_cfg, prior_run_dir="unused", optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}), repa_weight=1.0, uma_lr=1e-5,
        uma_freeze_epochs=0,
    )
    model.train()
    model.log_dict = lambda *args, **kwargs: None
    model.on_train_epoch_start()
    loss = model._shared_step(batch, "train")
    loss.backward()
    blocks = model.flow.decoder.uma._backbone.blocks
    assert blocks[2].lin.weight.grad is not None
    assert model.repa_head[0].weight.grad is not None

    groups = model.configure_optimizers().param_groups
    assert len(groups) == 2 and groups[1]["lr"] == 1e-5
    uma_ids = {id(p) for p in groups[1]["params"]}
    assert id(blocks[2].lin.weight) in uma_ids and id(blocks[0].lin.weight) not in uma_ids

    frozen = seq_flow.UMASequentialFlow(
        flow=flow_cfg, prior_run_dir="unused", optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}), uma_freeze_epochs=2,
    )
    frozen.on_train_epoch_start()
    assert frozen.flow.decoder.uma_grad_enabled is False


def main():
    torch.manual_seed(0)
    check_encoder()
    check_decoder()
    check_vector_head()
    check_flow()
    check_flow(coord_head="vector")
    print("fine-tunable UMA decoder checks passed")


if __name__ == "__main__":
    main()
