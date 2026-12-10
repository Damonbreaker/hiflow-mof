"""Smoke test for block_energy.py: exact pair identity, CO2 drop, planted-driver recovery.

    python after_break/ablation_23_block_energy/tests/smoke_ablation23.py
"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE.parent))
import block_energy as be  # noqa: E402

rng = np.random.default_rng(0)
METALS = [30, 29, 27, 40]          # Zn Cu Co Zr
EPS = {1: -1.0, 6: -9.0, 7: -8.0, 8: -5.0, 30: -1.2, 29: -3.0, 27: -7.0, 40: -8.5}


def make(metal: int, linker: str, n_nodes: int, co2: bool, topo: int):
    Z, sbu, kind = [], [], []
    for _ in range(n_nodes):
        s = len(kind)
        kind.append(0)
        Z += [metal, 8, 8]
        sbu += [s] * 3
        for _ in range(2):
            s = len(kind)
            kind.append(1)
            n_c = {"A": 8, "B": 12, "C": 6}[linker]
            Z += [6] * n_c + [1] * 4 + ([7] * 2 if linker == "C" else [8] * 4)
            sbu += [s] * (n_c + 4 + (2 if linker == "C" else 4))
    if co2:
        s = len(kind)
        kind.append(1)
        Z += [6, 8, 8]
        sbu += [s] * 3
    m = len(kind)
    src = np.array([i for i in range(m - int(co2)) for _ in range(2)], dtype=np.int32)
    dst = np.array([(i + 1 + k + topo) % (m - int(co2)) for i in range(m - int(co2)) for k in range(2)], dtype=np.int32)
    return {"Z": np.array(Z, dtype=np.int16), "sbu": np.array(sbu, dtype=np.int32), "kind": np.array(kind, dtype=np.int8),
            "cell": np.eye(3, dtype=np.float32) * 12.0, "b_src": src, "b_dst": dst}


def energy(rec, topo):
    c = np.bincount(rec["Z"], minlength=119)
    e = sum(EPS[z] * c[z] for z in EPS)
    return e + (0.8 * (topo % 2)) + rng.normal(0, 0.05)  # planted tiny topology effect


def split(n, tag, co2_frac, parents):
    recs, E, names, formulas = [], [], [], []
    for i in range(n):
        p = int(rng.integers(parents))
        pr = np.random.default_rng(1000 * (tag == "train") + p)
        metal, linker = METALS[int(pr.integers(4))], "ABC"[int(pr.integers(3))]
        nn, topo = int(pr.integers(2, 5)), int(pr.integers(0, 4))
        co2 = bool(rng.random() < co2_frac)
        rec = make(metal, linker, nn, co2, topo)
        recs.append(rec)
        E.append(energy(rec, topo))
        names.append(f"{tag}P{p}")
        formulas.append("X")
    return {"records": recs, "material_id": [str(i) for i in range(n)], "mof_name": names,
            "energy_total": E, "formula": formulas, "natoms": [len(r["Z"]) for r in recs]}


with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    sizes = {"train": 400, "val": 120, "test": 120}
    for s, n in sizes.items():
        torch.save(split(n, s if s == "train" else "heldout", 0.05, 40), d / f"cg_{s}.pt")
    drop = be.Table(d / "cg_train.pt", ["CO2"])
    keep = be.Table(d / "cg_train.pt", [])
    assert drop.n_dropped > 0 and keep.n_dropped == 0 and len(drop) == len(keep) - drop.n_dropped, "CO2 drop"
    assert not any(be.has_molecule(x, ["CO2"]) for x in drop.d)

    tr = drop
    ev = be.concat(be.Table(d / "cg_val.pt", ["CO2"]), be.Table(d / "cg_test.pt", ["CO2"]))
    eps = be.fit_epsilon(tr)
    unseen = np.array([p not in set(tr.parent.tolist()) for p in ev.parent])
    assert unseen.all(), "heldout parents must be unseen"
    j = be.nearest(ev.E, ev.parent, tr.E, tr.parent, "other", np.random.default_rng(0))
    qi = np.arange(len(ev))
    t = be.pair_terms(ev, tr, j, eps, qi)
    total = t["metal"] + t["linker"] + t["other"] + t["residual"]
    assert np.allclose(total, t["dE"], atol=1e-6), "terms must add up to dE"
    s = be.summarize_terms(t)
    assert abs(sum(s[f"share_{k}"] for k in ("metal", "linker", "other", "residual")) - 1.0) < 1e-6

    pe = be.explanatory(tr, ev, eps, unseen, ["ridge"], 50, 10000, 0)
    e = pe["epa/ridge"]
    assert e["unique"]["METAL"]["delta"] > 0.05 and e["unique"]["LINKER"]["delta"] > 0.05, e["unique"]
    rec = be.recoverability(tr, ev, unseen, 30)
    assert "primary_metal" in rec and "topology" in rec
    print("composition R2", be.r2(tr.E, tr.counts.sum(1) @ eps))
    print({g: round(e["unique"][g]["delta"], 3) for g in be.GROUPS})
print("smoke_ablation23 OK")
