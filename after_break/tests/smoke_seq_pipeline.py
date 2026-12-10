"""CPU smoke checks for the sequential Part A / Part B pipeline (no UMA)."""

from __future__ import annotations

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data
from torch_scatter import scatter

import after_break.seq_flow as seq_flow
from after_break.coord_init import min_distance_frac_coords
from after_break.seq_prior import METAL_INDICES, UMAGlobalPrior
from after_break.type_align import align_types_to_target
from diffcsp.common.data_utils import (
    StandardScalerTorch,
    lattice_params_to_matrix_torch,
    lattice_polar_decompose_torch,
)

OPTIM = OmegaConf.create(
    {
        "use_lr_scheduler": False,
        "optimizer": {"_target_": "torch.optim.Adam", "lr": 1e-3},
    }
)
DATA = OmegaConf.create({"lattice_scale_method": "scale_length"})


def _batch():
    items = []
    for types, lengths in (
        ([6, 8, 8, 1], [6.0, 6.2, 6.4]),
        ([30, 8, 6, 6, 1, 1], [7.0, 7.5, 8.0]),
        ([14, 8, 8], [5.0, 5.0, 5.2]),
    ):
        n = len(types)
        lengths_t = torch.tensor([lengths])
        angles_t = torch.tensor([[90.0, 95.0, 88.0]])
        lattice = lattice_params_to_matrix_torch(lengths_t, angles_t)
        items.append(
            Data(
                atom_types=torch.tensor(types),
                frac_coords=torch.rand(n, 3),
                lengths=lengths_t,
                angles=angles_t,
                lattice_polar=lattice_polar_decompose_torch(lattice),
                num_atoms=torch.tensor([n]),
                num_nodes=n,
                uma_node_features=torch.randn(n, 384),
            )
        )
    batch = Batch.from_data_list(items)
    target = torch.cat(
        [batch.lengths / batch.num_atoms.view(-1, 1).float().pow(1 / 3), batch.angles],
        dim=-1,
    )
    scaler = StandardScalerTorch()
    scaler.fit(target)
    batch.scaled_lattice = scaler.transform(target)
    return batch, scaler


def check_helpers():
    pred = torch.tensor([8, 8, 6, 1, 6, 6, 6, 1, 1, 1])
    target = torch.tensor([6, 8, 8, 1, 6, 6, 1, 1, 8, 30])
    num_atoms = torch.tensor([4, 6])
    for _ in range(20):
        aligned = align_types_to_target(pred, target, num_atoms)
        for lo, hi in ((0, 4), (4, 10)):
            assert torch.equal(aligned[lo:hi].sort().values, pred[lo:hi].sort().values)
        # crystal 0: same composition → perfect match
        assert torch.equal(aligned[:4], target[:4])
        # crystal 1: overlap = min counts: C 2, H 2 → 4 matches
        assert int((aligned[4:] == target[4:]).sum()) == 4

    lengths = torch.tensor([[10.0, 10.0, 10.0], [4.0, 4.0, 4.0]])
    angles = torch.full((2, 3), 90.0)
    lattice = lattice_params_to_matrix_torch(lengths, angles)
    coords = min_distance_frac_coords(lattice, torch.tensor([20, 200]), d_min=1.5)
    assert coords.shape == (220, 3)
    assert bool(((coords >= 0) & (coords < 1)).all())
    roomy = coords[:20]
    diff = roomy[:, None] - roomy[None]
    diff = diff - torch.round(diff)
    dist = (diff @ lattice[0]).norm(dim=-1) + torch.eye(20) * 1e3
    assert float(dist.min()) >= 1.5, float(dist.min())


def make_prior(scaler):
    prior = UMAGlobalPrior(
        latent_dim=384, n_min=1, n_max=150, optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}),
    )
    prior.lattice_scaler = scaler
    return prior


def check_part_a(batch, scaler):
    prior = make_prior(scaler)
    z, mu, logvar = prior.encode(batch)
    assert z.shape == mu.shape == logvar.shape == (3, 384)
    pooled = scatter(batch.uma_node_features, batch.batch, dim=0, reduce="mean")
    assert torch.allclose(prior.compressor.fc_mu(pooled), mu)
    out = prior.heads(z)
    losses = prior._losses(batch, z, mu, logvar, out, beta=0.01)
    for key in ("loss", "n_loss", "n_nll", "lattice_loss", "composition_loss", "kld_loss"):
        assert torch.isfinite(losses[key]), key
    prior.eval()
    eval_losses = prior._losses(batch, z, mu, logvar, out, beta=0.01)
    prior.train()
    assert torch.allclose(eval_losses["n_loss"], losses["n_loss"])
    raw = UMAGlobalPrior(
        latent_dim=384, n_min=1, n_max=150, optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}), normalize_bit_weights=False,
    )
    raw.lattice_scaler = scaler
    raw.load_state_dict(prior.state_dict())
    raw_losses = raw._losses(batch, z, mu, logvar, out, beta=0.01)
    n_bits = out["n_logits"].shape[-1]
    assert torch.allclose(losses["n_loss"] * (2**n_bits - 1) / n_bits, raw_losses["n_loss"])
    losses["loss"].backward()
    assert prior.n_head is not None
    assert prior.lattice_head[-1].weight.grad is not None
    assert prior.composition_head[-1].weight.grad is not None
    assert prior.compressor.fc_mu.weight.grad is not None
    diag = prior._diagnostics(batch, out)
    assert set(diag) == {"lattice_mae_lengths", "lattice_mae_angles", "composition_exact"}

    counted = UMAGlobalPrior(
        latent_dim=384, n_min=1, n_max=150, optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}), encode_num_atoms=True,
    )
    assert counted.compressor.fc_mu.in_features == 384 + 8 + 1
    feats = counted._count_features(torch.tensor([1, 2, 150]))
    assert feats.shape == (3, 9)
    assert torch.equal(feats[0, :8], -torch.ones(8))
    assert torch.equal(feats[1, :8], torch.tensor([1.0] + [-1.0] * 7))
    assert abs(float(feats[2, 8]) - 1.0) < 1e-6
    _, c_mu, _ = counted.encode(batch)
    pooled = scatter(batch.uma_node_features, batch.batch, dim=0, reduce="mean")
    pooled = torch.cat([pooled, counted._count_features(batch.num_atoms)], dim=-1)
    assert torch.allclose(counted.compressor.fc_mu(pooled), c_mu)

    target_bits = torch.tensor([(36 >> i) & 1 for i in range(8)], dtype=torch.float32)
    confident = (target_bits * 2 - 1) * 10.0
    assert int(counted.predict_num_atoms(confident[None])[0]) == 37
    all_ones = torch.full((1, 8), 10.0)
    assert int(counted.predict_num_atoms(all_ones)[0]) == 128
    counted.hparams.n_decode = "expectation"
    assert int(counted.predict_num_atoms(all_ones)[0]) == 150
    counted.hparams.n_decode = "range_mode"

    hundred = torch.tensor([100])
    comp_logits = torch.full((1, 100), -2.0)
    comp_logits[0, [0, 5, 7]] = torch.tensor([3.0, 3.5, 2.5])
    counted.hparams.composition_metal_mode = "none"
    counts = counted.composition_counts(comp_logits, hundred)
    assert int(counts.sum()) == 100 and set(counts[0].nonzero().view(-1).tolist()) == {0, 5, 7}
    counted.hparams.composition_min_quota = 0.0
    assert int((counted.composition_counts(comp_logits, hundred) > 0).sum()) > 3
    counted.hparams.composition_min_quota = 0.5
    types = counted.composition_to_atom_types(comp_logits.repeat(2, 1), torch.tensor([4, 6]))
    assert types.shape == (10,) and set(types.tolist()) <= {1, 6, 8}

    # Zn / Cu / Co each below half an atom: grouped into one metal, which keeps
    # the combined metal mass instead of being dropped by the quota.
    metal_logits = torch.full((1, 100), -20.0)
    metal_logits[0, [0, 5, 7]] = torch.tensor([3.0, 3.5, 2.5])
    metal_logits[0, [29, 28, 26]] = torch.tensor([-1.3, -1.4, -1.5])
    counts = counted.composition_counts(metal_logits, hundred)[0]
    assert not counts[[29, 28, 26]].any()
    counted.hparams.composition_metal_mode = "top1"
    counts = counted.composition_counts(metal_logits, hundred)[0]
    assert int(counts.sum()) == 100 and counts[29] >= 1 and not counts[[28, 26]].any()
    counted.hparams.composition_metal_mode = "sample"
    counts = counted.composition_counts(metal_logits, hundred)[0]
    assert int((counts[[29, 28, 26]] > 0).sum()) == 1 and int(counts.sum()) == 100
    # A background leak over every metal: pooling all of them inflates the
    # metal count, top-k pooling keeps it at the confident metal's share.
    leak_logits = torch.full((1, 100), -20.0)
    leak_logits[0, [0, 5, 7]] = torch.tensor([3.0, 3.5, 2.5])
    leak_logits[0, METAL_INDICES] = -1.0
    leak_logits[0, 29] = 0.5
    counted.hparams.composition_metal_mode = "top1"
    counted.hparams.composition_metal_topk = 0
    pooled_all = counted.composition_counts(leak_logits, hundred)[0]
    counted.hparams.composition_metal_topk = 1
    pooled_top = counted.composition_counts(leak_logits, hundred)[0]
    assert pooled_top[29] >= 1 and pooled_all[29] > 3 * pooled_top[29]
    counted.hparams.composition_metal_topk = 3

    counted.hparams.composition_metal_mode = "sample"
    counted.hparams.posterior_metal_mode, counted.hparams.posterior_metal_topk = "top1", 1
    counted.hparams.composition_metal_topk = 0
    posterior_counts = counted.composition_counts(leak_logits, hundred, posterior=True)[0]
    assert torch.equal(posterior_counts, pooled_top)
    counted.hparams.composition_metal_topk = 3

    metal_logits[0, [29, 28, 26]] = -20.0
    counts = counted.composition_counts(metal_logits, hundred)[0]
    assert int(counts[METAL_INDICES].sum()) == 1 and int(counts.sum()) == 100

    true_n = prior.predict_sources(z, num_atoms=batch.num_atoms)
    assert torch.equal(true_n["num_atoms"], batch.num_atoms)
    assert true_n["atom_types"].shape == batch.atom_types.shape
    assert true_n["lattice"].lattice_mat.shape == (3, 3, 3)
    assert true_n["lattice"].lattice_polar.shape == (3, 6)
    pred_n = prior.predict_sources(prior.sample_latent(5))
    assert pred_n["atom_types"].numel() == int(pred_n["num_atoms"].sum())
    stats = {"mean": torch.zeros(384), "chol": torch.eye(384)}
    assert prior.sample_latent(4, stats).shape == (4, 384)
    return prior


def check_part_b(batch, prior):
    seq_flow.load_prior_run = lambda run_dir, device: (prior, None, "stub.ckpt")
    flow_cfg = OmegaConf.create(
        {
            "_target_": "diffcsp.pl_modules.flow.CSPFlow",
            "time_dim": 256,
            "latent_dim": 0,
            "latent_cemb_dim": 384,
            "cost_type": 1.0,
            "cost_coord": 10.0,
            "cost_lattice": 1.0,
            "max_neighbors": 20,
            "radius": 7.0,
            "timesteps": 1000,
            "source_mode": "live",
            "lattice_polar": True,
            "lattice_polar_sigma": 0.1,
            "type_encoding": "table",
            "ot": False,
            "decoder": {"_target_": "after_break.tests.stub_decoder.StubDecoder", "pred_type": True},
            "beta_scheduler": {
                "_target_": "diffcsp.pl_modules.diff_utils.BetaScheduler",
                "timesteps": 1000,
                "scheduler_mode": "cosine",
            },
            "sigma_scheduler": {
                "_target_": "diffcsp.pl_modules.diff_utils.SigmaScheduler",
                "timesteps": 1000,
                "sigma_begin": 0.005,
                "sigma_end": 0.5,
            },
        }
    )
    model = seq_flow.UMASequentialFlow(
        flow=flow_cfg, prior_run_dir="unused", optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}),
    )
    model.train()
    assert not model.prior.training
    assert all(not p.requires_grad for p in model.prior.parameters())

    sources, flow_out = model(batch)
    assert sources["frac_coords"].shape == batch.frac_coords.shape
    assert sources["type_features"].shape == (batch.num_nodes, 28)
    assert sources["z"].shape == (3, 384)
    assert torch.isfinite(flow_out["loss"])
    model.zero_grad(set_to_none=True)
    flow_out["loss"].backward()
    assert model.flow.decoder.coord_out.weight.grad is not None
    assert all(p.grad is None for p in model.prior.parameters())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and not any(n.startswith("prior.") for n in trainable)

    model.eval()
    final, _, source = model.sample(4, ode_steps=3)
    total = int(source["num_atoms"].sum())
    assert final["frac_coords"].shape == (total, 3)
    assert final["atom_types"].shape == (total,)
    assert final["lattices"].shape == (4, 3, 3)
    return flow_cfg


def check_repa(batch, prior, flow_cfg):
    seq_flow.load_prior_run = lambda run_dir, device: (prior, None, "stub.ckpt")
    student = torch.randn(10, 16)
    types = torch.tensor([6, 6, 8, 1, 1, 6, 8, 30, 1, 6])
    assert float(seq_flow.repa_alignment_loss(student, student, types, "cosine")) < 1e-5
    aligned = seq_flow.repa_alignment_loss(student, student, types, "ea_nce")
    shuffled = seq_flow.repa_alignment_loss(student, student[torch.randperm(10)], types, "ea_nce")
    assert torch.isfinite(aligned) and float(aligned) < float(shuffled)

    model = seq_flow.UMASequentialFlow(
        flow=flow_cfg, prior_run_dir="unused", optim=OPTIM, data=DATA,
        logging=OmegaConf.create({}), repa_weight=1.0,
    )
    model.train()
    model.log_dict = lambda *args, **kwargs: None
    loss = model._shared_step(batch, "train")
    assert torch.isfinite(loss)
    loss.backward()
    assert model.repa_head[0].weight.grad is not None
    assert model.flow.decoder.node_proj.weight.grad is not None
    groups = model.configure_optimizers().param_groups
    assert len(groups) == 1


def main():
    torch.manual_seed(0)
    check_helpers()
    batch, scaler = _batch()
    prior = check_part_a(batch, scaler)
    flow_cfg = check_part_b(batch, prior)
    check_repa(batch, prior, flow_cfg)
    print("sequential pipeline smoke checks passed")


if __name__ == "__main__":
    main()
