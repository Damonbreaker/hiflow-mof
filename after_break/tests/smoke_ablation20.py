"""CPU smoke test for Ablation 20 pieces that do not need the cluster stack.

Heavy modules (lightning, torch_scatter, diffcsp datasets) are stubbed, so
this runs in any env with torch + torch_geometric:

    python -m after_break.tests.smoke_ablation20
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn


def _stub(name: str, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


class _FakeCrystDataset:
    """Enough of CrystDataset for TaggedCrystDataset."""

    def __init__(self, path, prop, rows, **_):
        self.path, self.prop, self.cached_data = path, prop, rows

    def __getitem__(self, i):
        n = self.cached_data[i]["n"]
        return SimpleNamespace(num_atoms=torch.tensor(n))


def _install_stubs():
    for name in ("diffcsp", "diffcsp.pl_data", "aligned_pipeline"):
        if name not in sys.modules:
            _stub(name)
    _stub("diffcsp.pl_data.dataset", CrystDataset=_FakeCrystDataset)
    _stub("aligned_pipeline.lattice_bridge", physical_lattice_to_flow_polar=lambda *a, **k: None)
    _stub("after_break.type_align", align_types_to_target=lambda *a, **k: None)
    _stub("lightning", LightningModule=nn.Module)
    _stub("after_break.checkpoints", load_prior_run=lambda *a, **k: None)
    _stub("after_break.coord_init", min_distance_frac_coords=lambda *a, **k: None)


def test_families():
    from after_break.families import parent_id, variant_kind

    assert parent_id("CAXVOO_0.16_0_mden_20") == "CAXVOO"
    assert parent_id("CAXVOO_0.08_0") == "CAXVOO"
    assert parent_id("WAYMEQ_SL_0.12_0") == "WAYMEQ_SL"
    assert parent_id("jz4002345_si_002") == "jz4002345_si_002"
    assert variant_kind("CAXVOO") == "pristine"
    assert variant_kind("CAXVOO_0.08_0") == "defective"
    assert variant_kind("CAXVOO_0.08_0_nmen_9.5") == "functionalized"
    return parent_id


def _cloud(PropertyCloud):
    names = ["A", "A_0.1_0", "B", "B", "C", "D"]
    ns = [10, 10, 10, 12, 30, 11]
    ys = [1.0, 1.05, 1.2, 1.21, 1.22, 2.0]
    total = sum(ns)
    return PropertyCloud(
        {
            "material_ids": [f"m{i}" for i in range(6)],
            "energy_total": torch.tensor(ys),
            "num_atoms": torch.tensor(ns),
            "lengths": torch.zeros(6, 3),
            "angles": torch.zeros(6, 3),
            "atom_types": torch.ones(total, dtype=torch.long),
            "frac_coords": torch.zeros(total, 3),
            "offsets": torch.tensor([0] + list(torch.tensor(ns).cumsum(0))),
            "mof_name": names,
        }
    )


def test_neighbors(parent_id):
    from after_break.property_cloud import PropertyCloud

    cloud = _cloud(PropertyCloud)
    # old behaviour unchanged
    assert cloud.nearest_diverse(1.0, 2, "A") == [1, 2]
    # parents: A and A_0.1_0 are one family, so querying A skips index 1 too
    hits = cloud.nearest_diverse(1.0, 2, "A", group_fn=parent_id)
    assert hits == [2, 4], hits
    # atom budget window: N=10 +- 1 keeps m0,m1,m2,m5(11)
    hits = cloud.nearest_diverse(1.2, 2, "ZZ", num_atoms=10, n_tol=1, group_fn=parent_id)
    assert all(int(cloud.num_atoms[i]) in (9, 10, 11) for i in hits), hits
    # training-time exclusion: same MOF / same parent never a start
    assert cloud.nearest(1.0, 3, exclude_group="A") == [1, 2, 3]  # A=idx0 dropped
    assert cloud.nearest(1.0, 3, exclude_group="A", group_fn=parent_id) == [2, 3, 4]
    assert cloud.nearest(1.0, 3, num_atoms=10, exclude_group="A", group_fn=parent_id) == [2]
    try:
        cloud.nearest_diverse(1.2, 5, "ZZ", num_atoms=10, n_tol=0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected too-few-neighbours error")


def test_tagged_dataset(tmp: Path):
    import pandas as pd
    from after_break.property_cloud import TaggedCrystDataset

    csv = tmp / "train.csv"
    pd.DataFrame(
        {"material_id": ["a", "b"], "has_label": [1, 0]}
    ).to_csv(csv, index=False)
    rows = [
        {"mp_id": "a", "n": 4, "formation_energy_per_atom": 0.25},
        {"mp_id": "b", "n": 8, "formation_energy_per_atom": 0.5},
    ]
    ds = TaggedCrystDataset(path=str(csv), prop="formation_energy_per_atom", rows=rows)
    a, b = ds[0], ds[1]
    assert abs(float(a.energy_total) - 1.0) < 1e-6 and abs(float(b.energy_total) - 4.0) < 1e-6
    assert bool(a.prop_valid) and not bool(b.prop_valid)
    plain = tmp / "plain.csv"
    pd.DataFrame({"material_id": ["a"]}).to_csv(plain, index=False)
    ds2 = TaggedCrystDataset(path=str(plain), prop="formation_energy_per_atom", rows=rows)
    assert not hasattr(ds2[0], "prop_valid")
    mof_csv = tmp / "mof.csv"
    pd.DataFrame({"material_id": ["a", "b"], "mof_name": ["X", "Y_0.1_0"]}).to_csv(
        mof_csv, index=False
    )
    ds3 = TaggedCrystDataset(path=str(mof_csv), prop="formation_energy_per_atom", rows=rows)
    assert ds3[0].mof_name == "X" and ds3[1].mof_name == "Y_0.1_0"


def test_exclude_kwargs():
    from after_break.seq_flow import UMASequentialFlow

    model = UMASequentialFlow.__new__(UMASequentialFlow)
    nn.Module.__init__(model)
    batch = SimpleNamespace(mof_name=["P_0.1_0", "Q"])
    model.hparams = {"property_exclude": "none"}
    assert model._exclude_kwargs(batch, 0) == {}
    model.hparams = {"property_exclude": "mof"}
    assert model._exclude_kwargs(batch, 0) == {"exclude_group": "P_0.1_0"}
    model.hparams = {"property_exclude": "parent"}
    kw = model._exclude_kwargs(batch, 0)
    assert kw["exclude_group"] == "P_0.1_0" and kw["group_fn"]("P_0.1_0") == "P"
    try:
        model._exclude_kwargs(SimpleNamespace(), 0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError without mof_name")


def test_cfg_mask():
    from after_break.seq_flow import UMASequentialFlow

    model = UMASequentialFlow.__new__(UMASequentialFlow)
    nn.Module.__init__(model)
    model.prior = nn.Identity()
    z = torch.randn(4000, 8)
    model.hparams = {"cond_dropout": 0.0}
    batch = SimpleNamespace()
    assert model._cfg_keep_mask(batch, z) is None  # Ablation 7 behaviour

    model.hparams = {"cond_dropout": 0.25}
    model.train()
    keep = model._cfg_keep_mask(batch, z)
    assert 0.70 < float(keep.mean()) < 0.80, float(keep.mean())
    model.eval()
    assert float(model._cfg_keep_mask(batch, z).min()) == 1.0  # no dropout at eval

    valid = torch.ones(4000, dtype=torch.bool)
    valid[:100] = False
    batch = SimpleNamespace(prop_valid=valid)
    model.train()
    keep = model._cfg_keep_mask(batch, z)
    assert float(keep[:100].max()) == 0.0  # unlabeled always null
    model.eval()
    keep = model._cfg_keep_mask(batch, z)
    assert float(keep[:100].max()) == 0.0 and float(keep[100:].min()) == 1.0


def main() -> None:
    import tempfile

    _install_stubs()
    parent_id = test_families()
    test_neighbors(parent_id)
    with tempfile.TemporaryDirectory() as tmp:
        test_tagged_dataset(Path(tmp))
    test_cfg_mask()
    test_exclude_kwargs()
    print("ablation 20 smoke ok")


if __name__ == "__main__":
    main()
