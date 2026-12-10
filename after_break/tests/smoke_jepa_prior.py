"""CPU checks for the neighbor-code Stage 2 prior."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf
from torch_geometric.data import Batch, Data

from after_break.jepa_prior import (
    JEPANeighborPrior,
    NeighborTable,
    assemble_neighbor_table,
    nearest_train_indices,
)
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


def _silence(model: JEPANeighborPrior) -> None:
    model.log = lambda *args, **kwargs: None
    model.log_dict = lambda *args, **kwargs: None


def check_nearest():
    train = torch.tensor([0.0, 5.0, 9.0])
    query = torch.tensor([8.0, 0.0])
    exclude = torch.tensor([2, 0])
    picked = nearest_train_indices(query, train, exclude, chunk=1)
    assert picked.tolist() == [1, 1]

    train_payload = {
        "material_ids": ["a", "b", "c"],
        "energy_total": torch.tensor([0.0, 5.0, 9.0]),
        "num_atoms": torch.tensor([10, 12, 40]),
    }
    val_payload = {
        "material_ids": ["v"],
        "energy_total": torch.tensor([8.5]),
        "num_atoms": torch.tensor([11]),
    }
    test_payload = {
        "material_ids": ["a"],
        "energy_total": torch.tensor([0.0]),
        "num_atoms": torch.tensor([10]),
    }
    embeddings = {key: torch.randn(4, 384) for key in ("a", "b", "c")}
    table = assemble_neighbor_table(train_payload, val_payload, test_payload, embeddings)
    neighbor = {
        material_id: int(index)
        for material_id, index in zip(table["query_ids"], table["query_neighbor"].tolist())
    }
    assert neighbor["a"] != 0
    assert neighbor["v"] == 2
    assert table["train_pool"].shape == (3, 384)
    # Train assignment overwrites the test copy of "a".
    assert neighbor["a"] == nearest_train_indices(
        torch.tensor([0.0]), train_payload["energy_total"], torch.tensor([0])
    ).item()

    # a and a2 are one MOF. The closest energy hit is the other frame.
    # Excluding that MOF leaves the different framework.
    cross_train = {
        "material_ids": ["a", "a2", "b"],
        "energy_total": torch.tensor([0.0, 0.1, 5.0]),
        "num_atoms": torch.tensor([10, 10, 40]),
        "mof_name": ["M1", "M1", "M2"],
    }
    cross_val = {
        "material_ids": ["v"],
        "energy_total": torch.tensor([0.05]),
        "num_atoms": torch.tensor([11]),
        "mof_name": ["M9"],
    }
    cross_test = {
        "material_ids": ["t"],
        "energy_total": torch.tensor([0.02]),
        "num_atoms": torch.tensor([10]),
        "mof_name": ["M8"],
    }
    cross_embeddings = {key: torch.randn(4, 384) for key in ("a", "a2", "b")}
    crossed = assemble_neighbor_table(
        cross_train, cross_val, cross_test, cross_embeddings, exclude_same_mof=True
    )
    crossed_neighbor = {
        material_id: int(index)
        for material_id, index in zip(crossed["query_ids"], crossed["query_neighbor"].tolist())
    }
    assert crossed_neighbor["a"] == 2
    assert crossed_neighbor["a2"] == 2
    assert crossed_neighbor["v"] == 0
    assert crossed_neighbor["t"] == 0
    assert tuple(crossed["train_sum"].shape) == (3, 384)
    assert torch.allclose(crossed["train_sum"][0], cross_embeddings["a"].float().sum(0))
    assert torch.allclose(crossed["train_sum"][2], cross_embeddings["b"].float().sum(0))
    two = torch.ones(2, 384)
    one = torch.ones(1, 384)
    assert float((two.sum(0) - one.sum(0))[0]) == 1.0


def _model(n_loss: str, table_path: str, cost_lattice: float) -> JEPANeighborPrior:
    model = JEPANeighborPrior(
        neighbor_table_path=table_path,
        n_loss=n_loss,
        cost_lattice=cost_lattice,
        cost_composition=1.0,
        cost_natom=1.0,
        cost_latent=1.0,
        beta=0.01,
        latent_dim=384,
        hidden_dim=32,
        fc_num_layers=1,
        optim=OPTIM,
        data=DATA,
    )
    _silence(model)
    return model


def _batch_and_table(path: Path):
    specs = (("m0", 4, -100.0), ("m1", 6, -80.0), ("m2", 3, -40.0))
    items = []
    pools = []
    counts = []
    for material_id, count, energy in specs:
        lengths = torch.tensor([[6.0, 6.2, 6.4]])
        angles = torch.tensor([[90.0, 95.0, 88.0]])
        lattice = lattice_params_to_matrix_torch(lengths, angles)
        items.append(
            Data(
                atom_types=torch.randint(1, 20, (count,)),
                frac_coords=torch.rand(count, 3),
                lengths=lengths,
                angles=angles,
                lattice_polar=lattice_polar_decompose_torch(lattice),
                num_atoms=torch.tensor([count]),
                num_nodes=count,
                uma_node_features=torch.randn(count, 384),
                material_id=material_id,
                energy_total=torch.tensor([energy]),
            )
        )
        pools.append(torch.randn(384))
        counts.append(count + 5)
    batch = Batch.from_data_list(items)
    target = torch.cat(
        [batch.lengths / batch.num_atoms.view(-1, 1).float().pow(1 / 3), batch.angles],
        dim=-1,
    )
    scaler = StandardScalerTorch()
    scaler.fit(target)
    batch.scaled_lattice = scaler.transform(target)
    payload = {
        "train_ids": ["n0", "n1", "n2"],
        "train_pool": torch.stack(pools),
        "train_num_atoms": torch.tensor(counts),
        "query_ids": ["m0", "m1", "m2"],
        "query_neighbor": torch.tensor([0, 1, 2]),
    }
    torch.save(payload, path)
    return batch, scaler


def check_prior():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "neighbors.pt")
        batch, scaler = _batch_and_table(Path(path))
        categorical = _model("categorical", path, cost_lattice=10.0)
        assert categorical.n_head[0].in_features == 384
        assert categorical.anchor_n_head is None
        bitwise = _model("bitwise", path, cost_lattice=0.3)
        categorical.lattice_scaler = scaler
        bitwise.lattice_scaler = scaler

        assert categorical.n_head[-1].out_features == 61
        assert bitwise.hparams.n_loss == "bitwise"
        table = NeighborTable.load(path)
        pool, counts = table.gather(["m0", "m2"])
        assert pool.shape == (2, 384)
        assert counts.tolist() == [9, 8]

        categorical.eval()
        ids_pool, _ = table.gather(["m0", "m1", "m2"])
        mu = categorical.compressor.fc_mu(ids_pool)
        predicted = categorical._predict_code(mu, torch.tensor([-100.0, -80.0, -40.0]))
        assert torch.allclose(predicted, mu)

        raw, clipped, label = categorical._delta_label(
            torch.tensor([14, 6, 3]), torch.tensor([9, 11, 40])
        )
        assert raw.tolist() == [5, -5, -37]
        assert clipped.tolist() == [5, -5, -30]
        assert label.tolist() == [35, 25, 0]

        categorical.train()
        torch.manual_seed(0)
        categorical.hparams.cost_lattice = 10.0
        high = categorical._shared_step(batch, "train")
        torch.manual_seed(0)
        categorical.hparams.cost_lattice = 0.3
        low = categorical._shared_step(batch, "train")
        torch.manual_seed(0)
        categorical.hparams.cost_lattice = 1.0
        categorical.hparams.cost_composition = 0.0
        categorical.hparams.cost_natom = 0.0
        categorical.hparams.cost_latent = 0.0
        categorical.hparams.beta = 0.0
        lattice_only = categorical._shared_step(batch, "train")
        assert float(lattice_only) > 0
        assert torch.allclose(high - low, lattice_only * 9.7, rtol=1e-4, atol=1e-4)

        categorical.hparams.cost_composition = 1.0
        categorical.hparams.cost_natom = 1.0
        categorical.hparams.cost_latent = 1.0
        categorical.hparams.beta = 0.01
        categorical.hparams.cost_lattice = 10.0
        loss = categorical._shared_step(batch, "train")
        loss.backward()
        assert categorical.predictor[-1].weight.grad is not None
        assert categorical.compressor.fc_mu.weight.grad is not None
        assert categorical.n_head[-1].weight.grad is not None

        bitwise.train()
        bit_loss = bitwise._shared_step(batch, "train")
        bit_loss.backward()
        assert bitwise.n_head.out.weight.grad is not None

        counted = JEPANeighborPrior(
            neighbor_table_path=path,
            n_loss="categorical",
            count_sees_neighbor_n=True,
            anchor_absolute_n=True,
            absolute_n_max=150,
            latent_dim=384,
            hidden_dim=32,
            fc_num_layers=1,
            optim=OPTIM,
            data=DATA,
        )
        _silence(counted)
        counted.lattice_scaler = scaler
        assert counted.n_head[0].in_features == 385
        assert counted.anchor_n_head[-1].out_features == 151
        counted.train()
        loss = counted._shared_step(batch, "train")
        loss.backward()
        assert counted.anchor_n_head[-1].weight.grad is not None
        assert counted.n_head[0].weight.grad is not None

        bit_counted = JEPANeighborPrior(
            neighbor_table_path=path,
            n_loss="bitwise",
            count_sees_neighbor_n=True,
            anchor_absolute_n=True,
            absolute_n_max=150,
            latent_dim=384,
            hidden_dim=32,
            fc_num_layers=1,
            optim=OPTIM,
            data=DATA,
        )
        _silence(bit_counted)
        bit_counted.lattice_scaler = scaler
        assert bit_counted.n_head.backbone[0].in_features == 385
        assert bit_counted.anchor_n_head.backbone[0].in_features == 384
        bit_counted.train()
        bit_counted._shared_step(batch, "train").backward()
        assert bit_counted.anchor_n_head.out.weight.grad is not None
        assert bit_counted.n_head.backbone[0].weight.grad is not None

        assert categorical.fc_mu_cat is None
        assert categorical.compressor.fc_mu.in_features == 384
        assert categorical._table().train_sum is None

        sum_path = Path(path).parent / "neighbors_sum.pt"
        saved = torch.load(path, weights_only=False)
        saved["train_sum"] = saved["train_pool"] * 4
        torch.save(saved, sum_path)
        summed = JEPANeighborPrior(
            neighbor_table_path=sum_path,
            n_loss="categorical",
            sum_pool=True,
            cost_lattice=0.3,
            latent_dim=384,
            hidden_dim=32,
            fc_num_layers=1,
            optim=OPTIM,
            data=DATA,
        )
        _silence(summed)
        summed.lattice_scaler = scaler
        assert summed.fc_mu_cat.in_features == 768
        assert summed.compressor.fc_mu.in_features == 384
        summed.train()
        summed._shared_step(batch, "train").backward()
        assert summed.fc_mu_cat.weight.grad is not None
        assert summed.sum_readout.weight.grad is not None
        assert summed.mean_readout.weight.grad is not None
        assert summed.n_head[-1].weight.grad is not None


if __name__ == "__main__":
    check_nearest()
    check_prior()
    print("jepa prior smoke ok")
