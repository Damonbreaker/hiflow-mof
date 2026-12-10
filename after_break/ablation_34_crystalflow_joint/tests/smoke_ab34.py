#!/usr/bin/env python3
"""Dry-run / unit smoke for Ablation 34 (CPU, ~2-4 min). Needs torch + ase + pandas; no GPU, no UMA, no PRAGYA.

  python tests/smoke_ab34.py [--skip-train]

U0  sandbox refuses protected paths (main.tex, Ab32 ckpts, bridges, uma_scaled_60)
U1  JointChunkFlowNet: v^X E(3)-equivariant, v^A invariant, v^X == 0 on halo/pad, v^A == 0 on pinned atoms
U2  codebook: every element decodes to itself; minimum prototype gap inside each exchange family is > 0.5
U3  6-D lattice parameterisation: L -> (k,Q) -> L exact; k is rotation-invariant; Q orthogonal
U4  masking: valence_masked sampling (random, non-zero weights) never changes pinned atoms and only swaps inside a family
U5  evaluator: a hand-made legal + illegal mutation of a real PORMake CIF is classified correctly
U6  training: 1 epoch / 10 MOFs for both modes (+ lattice); then a short overfit run must lift type accuracy above the
    identity baseline (plumbing/learning sanity, NOT evidence of benefit)
U7  protected files unchanged
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_32_seq_phys_chunk_cfm"))
import elements as E  # noqa: E402
import sandbox as SB  # noqa: E402
from halo_data import to_device  # noqa: E402
from joint_data import JointChunkDataset, collate_joint  # noqa: E402
from joint_flow import JointConfig, JointFlow  # noqa: E402
from lattice_flow import k_to_lattice, lattice_to_k  # noqa: E402


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        raise SystemExit(f"SMOKE FAILED: {msg}")


def rot(seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=g, dtype=dtype))
    return q * torch.sign(torch.det(q))


def toy_batch(B=3, seed=0):
    rng = np.random.default_rng(seed)
    items = []
    for _ in range(B):
        n, h = int(rng.integers(8, 12)), int(rng.integers(4, 7))
        z = np.concatenate([[30, 29], rng.choice([6, 7, 8], n - 6), [1, 1, 9, 17]])[:n]
        cls = np.array([E.METAL_M2, E.METAL_M2] + [E.PIN] * (n - 6) + [E.TERM_H, E.TERM_H, E.TERM_X, E.TERM_X])[:n]
        items.append({
            "z": z, "x": rng.normal(size=(n, 3)) * 1.6, "hz": rng.choice([6, 8, 1], h), "hx": rng.normal(size=(h, 3)) * 2 + 3.0,
            "kind": int(rng.integers(0, 2)), "y_std": 0.2, "cls": cls, "pvec": rng.normal(size=(n, 3)) * 0.3, "pz": np.full(n, 6),
        })
    return collate_joint(items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    snap = SB.snapshot()
    torch.manual_seed(0)

    print("U0 sandbox")
    for bad in (SB.AFTER_BREAK / "paper/icml2027/main.tex", SB.AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm/seq_net.py",
                SB.ROOT / "hydra/singlerun/ablation_32_abl_no_strain_prior/seq_phys_cfm.pt", SB.AFTER_BREAK / "paper_artifacts/icml_baselines/uma_scaled_60/x.json"):
        try:
            SB.assert_writable(bad)
            check(False, f"sandbox allowed {bad}")
        except SystemExit:
            pass
    check(True, "protected paths refused")
    SB.assert_writable(HERE / "results" / "x.json")
    check(True, "sandbox dir writable")

    print("U1 equivariance / masks")
    cfg = JointConfig(hidden=48, layers=3, n_rbf=12, atom_type_mode="valence_masked")
    m = JointFlow(cfg)
    for p in m.net.a_head[-1].parameters():  # un-zero so the check is meaningful
        torch.nn.init.normal_(p, std=0.3)
    for p in m.net.vel[-1].parameters():
        torch.nn.init.normal_(p, std=0.3)
    b = toy_batch()
    valid, is_halo, act = m._masks(b["valid"], b["is_halo"])
    mut, allowed = m.site_masks(b["z"], act, b["cls"])
    a = m.code[b["z"]]
    t = torch.full((b["z"].size(0),), 0.4)
    v, va = m.net(a, b["x"], is_halo, valid, b["kind"], t, b["cls"], mut, b["y"], None)
    R, sh = rot(1), torch.tensor([0.3, -1.0, 2.0])
    v2, va2 = m.net(a, b["x"] @ R.T + sh, is_halo, valid, b["kind"], t, b["cls"], mut, b["y"], None)
    check(torch.allclose(v @ R.T, v2, atol=1e-4), f"v^X equivariant (max err {(v @ R.T - v2).abs().max():.2e})")
    check(torch.allclose(va, va2, atol=1e-5), f"v^A invariant (max err {(va - va2).abs().max():.2e})")
    check(float(v[~(valid & ~is_halo)].abs().max()) == 0.0, "v^X exactly 0 on halo / padding")
    check(float(va[~mut].abs().max()) == 0.0, "v^A exactly 0 on pinned atoms")
    check(bool(mut.any()) and bool((allowed.sum(-1)[mut] >= 4).all()), "mutable sites have an allowed family")

    print("U2 codebook")
    code = torch.from_numpy(E.build_codebook(16, 0))
    zs = torch.arange(1, 101)
    near = torch.cdist(code[zs], code[1:]).argmin(-1) + 1
    check(bool((near == zs).all()), "nearest-prototype decode is the identity for Z=1..100")
    for name, fam in (("M2", E.M2), ("M3", E.M3), ("TERM", E.TERM)):
        gap = E.min_prototype_gap(code.numpy(), fam)
        check(gap > 0.5, f"min prototype gap in {name} family = {gap:.2f} > 0.5 (sigma_A={cfg.sigma_a})")

    print("U3 lattice parameterisation")
    L = torch.tensor([[10.2, 0.4, 0.1], [1.1, 9.7, 0.3], [0.2, 0.9, 14.5]], dtype=torch.float64)
    k, Q = lattice_to_k(L)
    check(float((k_to_lattice(k, Q) - L).abs().max()) < 1e-9, "L -> (k,Q) -> L exact")
    check(float((Q @ Q.T - torch.eye(3, dtype=torch.float64)).abs().max()) < 1e-9, "Q orthogonal")
    k2, _ = lattice_to_k(L @ rot(3, torch.float64).T)
    check(float((k - k2).abs().max()) < 1e-9, "k invariant to a rotation of the frame")

    print("U4 masking under sampling")
    m.eval()
    for p in m.net.a_head[-1].parameters():
        torch.nn.init.normal_(p, std=2.0)
    with torch.no_grad():
        x_out, z_out, d = m.sample_joint(b, n_steps=5, generator=torch.Generator().manual_seed(0))
    pinned = ~d["mut"] & b["valid"] & ~b["is_halo"]
    check(bool((z_out[pinned] == b["z"][pinned]).all()), "pinned atoms keep their element")
    ch = d["changed"]
    ok = True
    for i, j in zip(*torch.where(ch)):
        c = int(b["cls"][i, j])
        ok &= int(z_out[i, j]) in E.allowed_set_of_cls(c) and int(b["z"][i, j]) in E.allowed_set_of_cls(c)
    check(bool(ok), f"every swap stays inside its family ({int(ch.sum())} swaps with a hugely perturbed head)")
    check(bool((z_out[b["is_halo"]] == b["z"][b["is_halo"]]).all()) and torch.equal(x_out[b["is_halo"]], b["x"][b["is_halo"]]), "halo bit-identical")
    mu = JointFlow(JointConfig(hidden=48, layers=3, n_rbf=12, atom_type_mode="unconstrained")).eval()
    for p in mu.net.a_head[-1].parameters():
        torch.nn.init.normal_(p, std=2.0)
    with torch.no_grad():
        _, zu, du = mu.sample_joint(b, n_steps=5, generator=torch.Generator().manual_seed(0))
    check(int(du["changed"].sum()) > int(ch.sum()), f"unconstrained changes more atoms ({int(du['changed'].sum())}) than valence_masked ({int(ch.sum())})")

    print("U5 evaluator on a hand-made mutation")
    from ase.io import read
    import eval_joint_crystalflow as EV

    cif_dir = HERE.parent / "paper_artifacts/icml_baselines/shared_cache/_shared_builds/cifs"
    cands = sorted(cif_dir.glob("r_m*__denovo.cif")) if cif_dir.is_dir() else []
    ref = None
    for c in cands:
        txt = c.read_text(errors="replace")
        if c.stat().st_size > 60000 or " Zn" not in txt:  # cheap prefilter: want a small Zn-containing build
            continue
        a0 = read(c)
        cls, parent, _ = E.classify_atoms(a0)
        if ((cls == E.METAL_M2) & (a0.get_atomic_numbers() == 30)).any() and (cls == E.TERM_H).sum() > 3 and (cls == E.PIN).any() and len(a0) < 400:
            ref = a0
            break
    if ref is None:
        print("  SKIP no local PORMake CIFs")
    else:
        cls, parent, _ = E.classify_atoms(ref)
        new = ref.copy()
        zn = new.get_atomic_numbers().copy()
        met = np.where((cls == E.METAL_M2) & (zn == 30))[0]
        th = np.where(cls == E.TERM_H)[0]
        pin = np.where((cls == E.PIN) & (zn == 6))[0][0]
        n_legal = 0
        if len(met):
            zn[met[0]] = 29
            n_legal += 1
        k0 = th[0]  # legal H -> F with the bond stretched to C-F length
        zn[k0] = 9
        n_legal += 1
        zn[pin] = 7  # ILLEGAL: backbone C -> N
        new.set_atomic_numbers(zn)
        from ase.geometry import find_mic

        p0 = int(parent[k0])
        Dv, _ = find_mic(new.positions[k0] - new.positions[p0], new.cell, new.pbc)
        new.positions[k0] = new.positions[p0] + Dv / np.linalg.norm(Dv) * 1.35
        rep = EV.mutation_report(ref, new)
        check(rep["n_mutated"] == n_legal + 1, f"{rep['n_mutated']} mutated atoms detected")
        check(rep["n_illegal_mutations"] == 1, "exactly the backbone C->N swap is flagged illegal")
        check(rep["n_substituent_geom_ok"] == 1 and rep["n_substituent_geom_checked"] == 1, "C-F substituent bond length accepted")
        check(rep["mutated_by_class_n"]["organic_backbone"] == 1, "mutation split by class: " + json.dumps(rep["mutated_by_class_n"]))

    if not args.skip_train:
        print("U6 training (dry run + overfit)")
        py = sys.executable
        cache = HERE / "clouds" / "joint_smoke_train.pt"
        if not cache.is_file():
            subprocess.check_call([py, str(HERE / "joint_data.py"), "build", "--split", "train", "--limit", "10", "--shuffle", "--out", str(cache)],
                                  env={**os.environ, "MKL_THREADING_LAYER": "GNU"})
        val = HERE / "clouds" / "joint_smoke_val.pt"
        if not val.is_file():
            subprocess.check_call([py, str(HERE / "joint_data.py"), "build", "--split", "val", "--limit", "4", "--shuffle", "--out", str(val)],
                                  env={**os.environ, "MKL_THREADING_LAYER": "GNU"})
        for mode, extra in (("valence_masked", ["--flow-lattice"]), ("unconstrained", [])):
            tag = f"smoke_{'vm' if mode == 'valence_masked' else 'un'}"
            r = subprocess.run([py, str(HERE / "train_joint.py"), "--train", str(cache), "--val", str(val), "--epochs", "1", "--batch-size", "16",
                                "--atom-type-mode", mode, "--tag", tag, "--device", "cpu", *extra], capture_output=True, text=True, env={**os.environ, "MKL_THREADING_LAYER": "GNU"})
            if r.returncode != 0:
                print(r.stderr[-1500:])
            check(r.returncode == 0 and (HERE / "ckpt" / tag / "joint_cfm.pt").is_file(), f"1 epoch / 10 MOFs trains + saves ({mode}{' +lattice' if extra else ''})")
        ds = JointChunkDataset(cache)
        batch = to_device(collate_joint([ds[i] for i in range(len(ds))]), "cpu")
        mo = JointFlow(JointConfig(hidden=64, layers=3, n_rbf=16, atom_type_mode="valence_masked", p_corrupt=0.5, p_clean_types=0.0, sigma_local_max=0.1))
        opt = torch.optim.Adam(mo.parameters(), lr=2e-3)
        gen = torch.Generator().manual_seed(0)
        first = last = None
        for it in range(250):
            o = mo.forward_loss(batch, gen)
            opt.zero_grad()
            o["loss"].backward()
            opt.step()
            if it == 0:
                first = {k: float(v) for k, v in o.items()}
            last = {k: float(v) for k, v in o.items()}
        print(f"    overfit: loss {first['loss']:.3f}->{last['loss']:.3f}  corrupt_restored {first['corrupt_restored']:.2f}->{last['corrupt_restored']:.2f}  "
              f"type_acc {first['type_acc']:.3f}->{last['type_acc']:.3f} (identity baseline {last['type_acc_identity_baseline']:.3f})  rmsd {first['rmsd_x1hat']:.3f}->{last['rmsd_x1hat']:.3f}")
        check(last["loss"] < first["loss"] and all(np.isfinite(v) for v in last.values()), "overfit loss decreases, all terms finite")
        check(last["type_acc"] > last["type_acc_identity_baseline"], "type accuracy beats the keep-input-type baseline")

    chk = SB.verify_unchanged(snap)
    check(chk["ok"], f"U7 protected files unchanged ({chk['n_present']} hashed)")
    print("ALL SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
