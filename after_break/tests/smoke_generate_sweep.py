"""CPU smoke test for sweep / polish / reuse plumbing of generate_targeted_graph_flow.py.

No UMA / flow checkpoint needed: the targeter and the Stage-3 decode are mocked.
    python after_break/tests/smoke_generate_sweep.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import types as _types


def _stub(name, **attrs):
    mod = _types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def _lat_to_params(lat):
    lat = lat.double()
    lengths = lat.norm(dim=-1)
    def ang(i, j):
        return torch.rad2deg(torch.acos((lat[:, i] * lat[:, j]).sum(-1) / (lengths[:, i] * lengths[:, j])))
    return lengths.float(), torch.stack([ang(1, 2), ang(0, 2), ang(0, 1)], dim=-1).float()


_stub("torch_geometric")
_stub("torch_geometric.data", Batch=object)
_stub("hydra")
_stub("after_break.checkpoints", load_seq_flow_run=None)
_stub("after_break.property_cloud", PropertyCloud=object, blend_start=None)
_stub("aligned_pipeline.lattice_bridge", physical_lattice_to_flow_polar=lambda l, a: SimpleNamespace(
    lattice_polar=torch.zeros(1, 6)))
_stub("diffcsp.common.data_utils", lattices_to_params_shape=_lat_to_params)
import after_break.scripts.generate_targeted_graph_flow as g  # noqa: E402
from after_break.crystal_graph_utils import cellpar_to_matrix  # noqa: E402

rng = np.random.default_rng(0)


class FakeTargeter:
    checkpoint_used = "fake"

    def evaluate(self, frac, types, cell, need_grads=True):
        # energy grows with volume and with number of atoms of type 8
        vol = abs(np.linalg.det(cell))
        return float(0.01 * vol + 0.5 * np.sum(np.asarray(types) == 8)), None, None

    def encode_l012_nodes(self, frac, types, lengths, angles):
        return torch.zeros(len(types), 384)

    def target_crystal_graph(self, frac, types, lengths, angles, e_query, **kw):
        cell = cellpar_to_matrix(lengths, angles)
        e, _, _ = self.evaluate(frac, types, cell)
        return {
            "frac_coords": np.asarray(frac, dtype=np.float32),
            "lengths": np.asarray(lengths, dtype=np.float32),
            "angles": np.asarray(angles, dtype=np.float32),
            "uma_node_features": None,
            "e_uma_start": e, "e_uma_end": e,
            "abs_err_start": abs(e - e_query), "abs_err_end": abs(e - e_query) * 0.5,
            "dmin_start": 1.5, "dmin_end": 1.5, "n_accepted_steps": 2,
        }


def make_jobs(nq=3, k=2):
    jobs = []
    for q in range(nq):
        for r in range(k):
            jobs.append({"query_id": f"q{q}", "neighbor_id": f"n{q}_{r}", "neighbor_index": q * k + r,
                         "neighbor_n": 4, "query_energy": 10.0 + q})
    return jobs


def make_states(jobs):
    out = []
    for it in jobs:
        out.append({"frac_coords": rng.random((4, 3)).astype(np.float32),
                    "types": np.array([6, 8, 8, 1]), "lengths": np.array([8., 8., 8.], dtype=np.float32),
                    "angles": np.array([90., 90., 90.], dtype=np.float32),
                    "uma_node_features": torch.zeros(4, 384),
                    "e_uma_start": 20.0, "e_uma_end": 12.0, "abs_err_start": 10.0, "abs_err_end": 2.0,
                    "dmin_start": 1.2, "dmin_end": 1.2, "n_accepted_steps": 3})
    return out


# 1. sweep parser
assert g._parse_sweep("", 0.6, 0.6) == [(0.6, 0.6)]
assert g._parse_sweep("1.0:1.0, 0.8:0.6,0.5", 0.6, 0.6) == [(1.0, 1.0), (0.8, 0.6), (0.5, 0.5)]
try:
    g._parse_sweep("1.2:1", 0.6, 0.6)
    raise AssertionError("should reject weight > 1")
except SystemExit:
    pass

# 2. mocked config run (+ polish + freeze) and reuse round trip
jobs = make_jobs()
states = make_states(jobs)
for it, st in zip(jobs, states):
    g._apply_target_fields(it, st)


class FakeDS:
    def __getitem__(self, i):
        class D:
            material_id = f"n{i // 2}_{i % 2}"
            def clone(self_inner):
                return SimpleNamespace(**{"frac_coords": None, "lengths": None, "angles": None})
        return D()


def fake_decode(model, data_list, **kw):
    n = len(data_list)
    lat = torch.stack([torch.eye(3) * 8.5 for _ in range(n)])
    return {
        "num_atoms": torch.full((n,), 4, dtype=torch.long),
        "atom_types": torch.tensor([6, 8, 1, 1] * n),  # differs from states in site 2
        "frac_coords": torch.rand(4 * n, 3),
        "lattices": lat,
    }, torch.full((n,), 4)


g._decode_targeted_chunk = fake_decode
args = Namespace(batch_size=2, ode_steps=3, num_queries=3, neighbors=2, pool=8, diversity_weight=0.65,
                 target_steps=4, target_tol_eV=0.2, freeze_types=True, polish_steps=3, reuse_pre_flow="")
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    summ = g._run_one_config(
        cw=1.0, tw=1.0, suffix="_c1_t1", jobs=jobs, states=states, psi_all=torch.zeros(len(jobs), 8),
        model=None, train_dataset=FakeDS(), args=args, ascent_bundle=None, targeter=FakeTargeter(),
        results_root=root, k_tag="k2_q3", ckpt="fake", mean_non_anchor_cos=0.5, t_steer=1.0)
    assert abs(summ["median_type_change_frac"] - 0.25) < 1e-9, summ["median_type_change_frac"]
    for name in ["graph_target_flow_k2_q3_c1_t1", "graph_target_flow_top1_uma_q3_c1_t1",
                 "graph_target_flow_polished_k2_q3_c1_t1", "graph_target_flow_polished_top1_q3_c1_t1"]:
        d = torch.load(root / name / "eval_gen.pt", weights_only=False)
        assert d["frac_coords"].shape[1] == 3
        assert int(d["num_atoms"].sum()) == d["atom_types"].numel() == d["frac_coords"].shape[0]
    top1 = torch.load(root / "graph_target_flow_top1_uma_q3_c1_t1" / "eval_gen.pt", weights_only=False)
    assert top1["num_atoms"].numel() == 3, "one crystal per query"
    # freeze_types: saved types equal the targeted ones
    flow = torch.load(root / "graph_target_flow_k2_q3_c1_t1" / "eval_gen.pt", weights_only=False)
    assert (flow["atom_types"].view(-1, 4)[0] == torch.tensor([6, 8, 8, 1])).all()
    assert summ["mae_uma_polished_all_eV"] <= summ["mae_uma_post_flow_all_k5_eV"] + 1e-9

    # 3. reuse round trip: save as a pre-flow dir, rebuild states, compare
    pre_crystals = [{"frac": s["frac_coords"], "types": s["types"], "lengths": s["lengths"],
                     "angles": s["angles"]} for s in states]
    pre = root / "targeted_pre_flow_k2_q3"
    g._save_crystals(pre / "eval_gen.pt", {"rule": "x"}, pre_crystals, 1.0)
    (pre / "queries.json").write_text(json.dumps(jobs))
    re_states = g._states_from_pre_flow(pre, jobs[:4], FakeTargeter())  # subset of queries
    assert len(re_states) == 4
    assert np.allclose(re_states[1]["frac_coords"], states[1]["frac_coords"])
    assert re_states[2]["uma_node_features"].shape == (4, 384)
    bad = [dict(jobs[0], neighbor_id="nope")]
    try:
        g._states_from_pre_flow(pre, bad, FakeTargeter())
        raise AssertionError("should fail on unknown neighbor")
    except SystemExit:
        pass

print("smoke_generate_sweep OK")
