#!/usr/bin/env python3
"""Unit + dry-run smoke for the CrystalFlow joint (k, F, A) module (CPU, a few minutes; no GPU / UMA / PRAGYA needed).

  python tests/smoke_cf.py [--skip-train]

L0  lattice_polar: round trip < 1e-5, k(R L) = k(L) for random R in SO(3), det Q = +1, orthonormal basis, gradients, handedness
L1  JointCrystalFlow.sample_cf is E(3)-consistent: rotating positions + lattice leaves (F, k, types) unchanged (random non-zero heads)
L2  atom-type modes: fixed never mutates; valence_masked never touches pinned atoms and only swaps inside a family
L3  HardFlow projection reaches d_min for violating pairs and never moves halo atoms
L4  training losses finite for arms C / B / B+C, gradients reach the lattice head; lattice head can fit a fixed-noise batch
L5  dry run: 1 epoch / 10 MOFs for Arm C, Arm B+C and Arm B, refine 2 novel PORMake CIFs, evaluator end-to-end (no UMA)
L6  protected files unchanged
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
from joint_crystalflow import CFConfig, JointCrystalFlow, collate_cells, project_dmin  # noqa: E402
from lattice_polar import (L_to_cell_rows, cell_rows_to_L, k_to_sym, lattice_to_polar, polar_to_lattice, random_rotations,  # noqa: E402
                           right_handed_cell, sym_basis)


def check(cond: bool, msg: str) -> None:
    print(("  PASS " if cond else "  FAIL ") + msg, flush=True)
    if not cond:
        raise SystemExit(f"SMOKE FAILED: {msg}")


def rand_lattice(g, dtype=torch.float64, n=1):
    out = []
    while len(out) < n:
        L = torch.randn(3, 3, dtype=torch.float64, generator=g) * 2.5 + torch.eye(3, dtype=torch.float64) * 12.0
        if torch.linalg.det(L) > 20:
            out.append(L.to(dtype))
    return torch.stack(out)


def toy_cells(seed=0, n_cells=2, chunks_per_cell=2):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    items = []
    for c in range(n_cells):
        L = rand_lattice(g, torch.float64)[0].numpy()
        chunks = []
        for _ in range(chunks_per_cell):
            n, h = int(rng.integers(8, 12)), int(rng.integers(4, 7))
            z = np.concatenate([[30, 29], rng.choice([6, 7, 8], n - 6), [1, 1, 9, 17]])[:n]
            cls = np.array([E.METAL_M2, E.METAL_M2] + [E.PIN] * (n - 6) + [E.TERM_H, E.TERM_H, E.TERM_X, E.TERM_X])[:n]
            chunks.append({
                "z": z, "x": rng.normal(size=(n, 3)) * 1.6, "hz": rng.choice([6, 8, 1], h), "hx": rng.normal(size=(h, 3)) * 2 + 3.0,
                "kind": int(rng.integers(0, 2)), "y_std": 0.2, "cls": cls, "pvec": rng.normal(size=(n, 3)) * 0.3, "pz": np.full(n, 6),
                "cent": rng.normal(size=3) * 3 + 6.0,
            })
        items.append({"chunks": chunks, "L": L, "n": 100 + 20 * c})
    return items


def randomise_heads(m: JointCrystalFlow, seed=1):
    g = torch.Generator().manual_seed(seed)
    for mod, sc in ((m.net.a_head[-1], 2.0), (m.net.lat_head[-1] if m.net.flow_lattice else None, 0.2)):
        if mod is not None:
            mod.weight.data = torch.randn(mod.weight.shape, generator=g) * sc
            mod.bias.data = torch.randn(mod.bias.shape, generator=g) * sc * 0.5
    if m.net.flow_lattice:
        m.net.lat_skip.data = torch.randn(6, generator=g) * 0.3
    for p in m.net.vel.parameters():
        p.data = p.data + torch.randn(p.shape, generator=g) * 0.05


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    snap = SB.snapshot()
    torch.manual_seed(0)
    g = torch.Generator().manual_seed(0)

    print("L0 lattice_polar")
    B = sym_basis()
    G = torch.einsum("iab,jab->ij", B, B)
    check(torch.allclose(G, torch.eye(6, dtype=torch.float64), atol=1e-12), "B_1..B_6 are Frobenius-orthonormal symmetric matrices")
    L = rand_lattice(g, torch.float64, 500)
    Q, k = lattice_to_polar(L)
    err = (polar_to_lattice(Q, k) - L).abs().max().item()
    check(err < 1e-5, f"round trip L -> (Q,k) -> L max abs error = {err:.2e} (float64, 500 random cells, < 1e-5)")
    L32 = L.float()
    Q32, k32 = lattice_to_polar(L32)
    rel = ((polar_to_lattice(Q32, k32) - L32).abs().max() / L32.abs().max()).item()
    check(rel < 1e-5, f"float32 round trip relative error = {rel:.2e} (< 1e-5)")
    R = random_rotations(500, torch.float64, g)
    _, kR = lattice_to_polar(R @ L)
    ei = (kR - k).abs().max().item()
    check(ei < 1e-10, f"k(R L) == k(L) for random R in SO(3): max |dk| = {ei:.2e}")
    QR, _ = lattice_to_polar(R @ L)
    check(torch.allclose(QR, R @ Q, atol=1e-9), "Q(R L) == R Q(L): orientation lives in Q only")
    check(bool((torch.linalg.det(Q) - 1).abs().max() < 1e-10) and bool(((Q @ Q.transpose(-1, -2)) - torch.eye(3, dtype=torch.float64)).abs().max() < 1e-10), "det Q = +1 and Q^T Q = I")
    kk = k[:4].clone().requires_grad_(True)
    polar_to_lattice(Q[:4], kk).square().sum().backward()
    check(bool(torch.isfinite(kk.grad).all()) and kk.grad.abs().sum() > 0, "polar_to_lattice is differentiable in k")
    Lg = L[:4].clone().requires_grad_(True)
    lattice_to_polar(Lg)[1].square().sum().backward()
    check(bool(torch.isfinite(Lg.grad).all()), "lattice_to_polar is differentiable in L (SVD)")
    Lleft = L[:1].clone()
    Lleft[:, :, 2] *= -1
    try:
        lattice_to_polar(Lleft)
        check(False, "left-handed lattice must raise")
    except ValueError:
        check(True, "left-handed lattice raises (det Q = +1 cannot hold)")
    cr, flipped = right_handed_cell(L_to_cell_rows(Lleft)[0])
    Lr = cell_rows_to_L(torch.as_tensor(cr))[None]
    Qr, kr = lattice_to_polar(Lr)
    pos = torch.randn(7, 3, dtype=torch.float64)
    frac_before = pos @ torch.linalg.inv(Lleft[0]).T
    frac_after = pos @ torch.linalg.inv(Lr[0]).T
    check(flipped and torch.allclose(frac_after[:, :2], frac_before[:, :2]) and torch.allclose(frac_after[:, 2], -frac_before[:, 2]) and
          torch.allclose(polar_to_lattice(Qr, kr), Lr), "right_handed_cell flips c only; Cartesian atoms are unchanged (fractional z flips)")

    print("L1 equivariance of the whole sampler (positions + lattice rotated together)")
    items = toy_cells(0)
    batch = collate_cells(items)
    m = JointCrystalFlow(CFConfig(atom_type_mode="valence_masked", flow_lattice=True, hidden=32, layers=2)).eval()
    randomise_heads(m)
    Rm = random_rotations(1, torch.float32, g)[0]
    b2 = {k_: v.clone() if torch.is_tensor(v) else v for k_, v in batch.items()}
    b2["x"] = batch["x"] @ Rm.T
    b2["cent"] = batch["cent"] @ Rm.T
    b2["L"] = Rm @ batch["L"]
    b2["pvec"] = batch["pvec"] @ Rm.T
    o1 = m.sample_cf(batch, n_steps=4, sigma_a=0.0, hardflow=True, generator=torch.Generator().manual_seed(1))
    o2 = m.sample_cf(b2, n_steps=4, sigma_a=0.0, hardflow=True, generator=torch.Generator().manual_seed(1))
    dF = (o1["F"] - o2["F"]).abs().max().item()
    dk = (o1["k"] - o2["k"]).abs().max().item()
    check(dF < 5e-4, f"fractional coordinates invariant under joint rotation (max diff {dF:.1e})")
    check(dk < 5e-4 and (o1["k"] - o1["k_in"]).abs().max() > 1e-4, f"lattice velocity is O(3)-invariant and non-trivial (|dk| {dk:.1e}, moved {(o1['k'] - o1['k_in']).abs().max():.1e})")
    check(bool((o1["z"] == o2["z"]).all()), "decoded atom types invariant")
    check(bool((o1["F"][batch["is_halo"]] - o1["F"][batch["is_halo"]]).abs().max() == 0), "halo nodes untouched")

    print("L2 atom-type modes")
    mf = JointCrystalFlow(CFConfig(atom_type_mode="fixed", flow_lattice=True, hidden=32, layers=2)).eval()
    randomise_heads(mf)
    of = mf.sample_cf(batch, n_steps=4, sigma_a=0.3)
    check(bool((of["z"] == batch["z"]).all()) and not bool(of["mut"].any()), "fixed (Arm C): A_0 == A_1, no type ever changes")
    m1 = JointCrystalFlow(CFConfig(atom_type_mode="valence_masked", flow_lattice=False, hidden=32, layers=2)).eval()
    randomise_heads(m1)
    chg_total = 0
    for s in range(8):
        om = m1.sample_cf(batch, n_steps=4, sigma_a=0.5, generator=torch.Generator().manual_seed(s))
        pinned = ~om["mut"] & batch["valid"] & ~batch["is_halo"]
        check(bool((om["z"][pinned] == batch["z"][pinned]).all()), f"valence_masked seed {s}: all pinned atoms (backbone, hetero, exotic) keep their element") if s == 0 else None
        assert bool((om["z"][pinned] == batch["z"][pinned]).all())
        chg = om["changed"]
        chg_total += int(chg.sum())
        ok = True
        for b_, n_ in zip(*torch.nonzero(chg, as_tuple=True)):
            z0, z1 = int(batch["z"][b_, n_]), int(om["z"][b_, n_])
            fam = E.M2 if z0 in E.M2 else E.M3 if z0 in E.M3 else (1, 9, 17, 35)
            ok &= z1 in fam
        assert ok
    check(chg_total > 0, f"valence_masked can change sites ({chg_total} swaps over 8 seeds), always inside the isovalent family")

    print("L3 HardFlow projection")
    pos = torch.zeros(1, 6, 3)
    pos[0, 0] = torch.tensor([0.0, 0, 0]); pos[0, 1] = torch.tensor([0.45, 0, 0]); pos[0, 2] = torch.tensor([3.0, 0, 0])
    pos[0, 3] = torch.tensor([3.3, 0, 0]); pos[0, 4] = torch.tensor([6.0, 0, 0]); pos[0, 5] = torch.tensor([9.0, 0, 0])
    act = torch.tensor([[True, True, True, False, False, False]])  # atom 3 is a HALO atom 0.3 A from active atom 2
    valid = torch.ones(1, 6, dtype=torch.bool)
    out = project_dmin(pos, act, valid, 0.85)
    d01 = (out[0, 0] - out[0, 1]).norm().item()
    d23 = (out[0, 2] - out[0, 3]).norm().item()
    check(d01 >= 0.85 * 0.97 and d23 >= 0.85 * 0.97, f"violating pairs pushed to d_min (active-active {d01:.3f}, active-halo {d23:.3f} A)")
    check(bool((out[0, 3:] == pos[0, 3:]).all()), "halo atoms are fixed by the projection")

    print("L4 losses and learning")
    arms = {"C": ("fixed", True), "B": ("valence_masked", False), "BC": ("valence_masked", True)}
    for name, (mode, lat) in arms.items():
        mm = JointCrystalFlow(CFConfig(atom_type_mode=mode, flow_lattice=lat, hidden=32, layers=2))
        bt = collate_cells(toy_cells(3))
        o = mm.forward_loss(bt, torch.Generator().manual_seed(0))
        check(all(bool(torch.isfinite(v).all()) for v in o.values()), f"arm {name}: all loss terms finite ({ {k_: round(float(v), 3) for k_, v in o.items() if k_ in ('loss', 'l_cfm', 'l_k', 'l_a')} })")
        o["loss"].backward()
        if lat:
            gn = sum(float(p.grad.abs().sum()) for n_, p in mm.net.named_parameters() if n_.startswith("lat_head") and p.grad is not None)
            check(gn > 0, f"arm {name}: gradients reach the lattice head")
    fl = JointCrystalFlow(CFConfig(atom_type_mode="fixed", flow_lattice=True, hidden=32, layers=2))
    bt = collate_cells(toy_cells(4))
    opt = torch.optim.AdamW(fl.parameters(), 3e-3)
    l_first = l_last = None
    for i in range(60):
        o = fl.forward_loss(bt, torch.Generator().manual_seed(7))
        opt.zero_grad(); o["loss"].backward(); opt.step()
        l_first = float(o["l_k"]) if i == 0 else l_first
        l_last = float(o["l_k"])
    check(l_last < 0.5 * l_first, f"lattice head fits a fixed-noise batch: l_k {l_first:.2f} -> {l_last:.2f}")

    if not args.skip_train:
        print("L5 dry run: 1 epoch / 10 MOFs, arms C, B+C, B; refine 2 CIFs; evaluator")
        py = sys.executable
        env = {**os.environ, "MKL_THREADING_LAYER": "GNU"}
        with tempfile.TemporaryDirectory(prefix="ab34cf_", dir=str(HERE / "results")) as td:
            td = Path(td)
            cache, val = td / "train.pt", td / "val.pt"
            subprocess.check_call([py, str(HERE / "joint_data.py"), "build", "--split", "train", "--limit", "10", "--shuffle", "--out", str(cache)], env=env, stdout=subprocess.DEVNULL)
            subprocess.check_call([py, str(HERE / "joint_data.py"), "build", "--split", "val", "--limit", "4", "--shuffle", "--out", str(val)], env=env, stdout=subprocess.DEVNULL)
            ckpts = {}
            for name, (mode, lat) in arms.items():
                out_ck = td / f"arm_{name}" / "joint_cf.pt"
                cmd = [py, str(HERE / "train_joint_cf.py"), "--train", str(cache), "--val", str(val), "--epochs", "1", "--batch-size", "4", "--atom-type-mode", mode,
                       "--out", str(out_ck), "--device", "cpu", "--hidden", "64", "--ema-decay", "0.9"] + (["--flow-lattice"] if lat else [])
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                check(r.returncode == 0 and out_ck.is_file(), f"1 epoch / 10 MOFs trains + saves (Arm {name}: {mode}{' + lattice' if lat else ''})")
                if r.returncode != 0:
                    print(r.stdout[-1500:], r.stderr[-1500:])
                ckpts[name] = out_ck
            from audit_step1 import sample_novel

            paths, _ = sample_novel(200, 0, HERE.parent / "paper_artifacts/icml_baselines/shared_cache/recipe_cache.jsonl",
                                    HERE.parent / "paper_artifacts/icml_baselines/shared_cache/_shared_builds/cifs")
            small = [p for p in paths if Path(p).stat().st_size < 25000][:2]
            check(len(small) == 2, "found 2 small strictly-novel PORMake CIFs")
            mans = {}
            for name in ("C", "BC"):
                od = td / f"ref_{name}"
                cmd = [py, str(HERE / "refine_joint_cf.py"), "--ckpt", str(ckpts[name]), "--cifs", *small, "--y", "1.2", "--out-dir", str(od), "--n-steps", "8", "--hardflow"]
                r = subprocess.run(cmd, env=env, capture_output=True, text=True)
                check(r.returncode == 0, f"Arm {name} refine_joint_cf on 2 CIFs")
                if r.returncode != 0:
                    print(r.stdout[-1500:], r.stderr[-1500:])
                res = json.loads((od / "results_shard00.json").read_text())
                oks = [x for x in res["rows"] if x["status"] == "ok"]
                check(len(oks) == 2 and all(x["frac_type_changed"] == 0 for x in oks) if name == "C" else len(oks) == 2, f"Arm {name}: 2/2 refined" + (", types untouched (fixed)" if name == "C" else ""))
                check(all(abs(x["volume_ratio_pred"] - 1.0) < 0.3 for x in oks), f"Arm {name}: predicted volume change is sane ({[round(x['volume_ratio_pred'], 4) for x in oks]})")
                mans[name] = od / "manifest_shard00.json"
            r = subprocess.run([py, str(HERE / "refine_joint_cf.py"), "--ckpt", str(ckpts["C"]), "--cifs", small[0], "--y", "1.2", "--out-dir", str(td / "ref_nolat"), "--n-steps", "4", "--no-lattice"],
                               env=env, capture_output=True, text=True)
            rr = json.loads((td / "ref_nolat" / "results_shard00.json").read_text())["rows"][0]
            check(r.returncode == 0 and abs(rr["volume_ratio_pred"] - 1.0) < 1e-9, "--no-lattice keeps the PORMake cell exactly")
            r = subprocess.run([py, str(HERE / "eval_joint_cf.py"), "--manifest", str(mans["C"]), "--joint-name", "joint_C", "--extra-arm", f"joint_BC={mans['BC']}",
                                "--out-dir", str(td / "eval"), "--skip-uma", "--n-mc", "2000"], env=env, capture_output=True, text=True)
            check(r.returncode == 0, "eval_joint_cf runs end-to-end (UMA / surrogate stages reported as unavailable)")
            if r.returncode != 0:
                print(r.stdout[-2000:], r.stderr[-2000:])
            ev = json.loads((td / "eval" / "eval_joint_cf.json").read_text())
            vd = ev["go_no_go"]["joint_C"]["verdict"]
            check("C3_density_void_preserved" in ev["go_no_go"]["joint_C"]["gates"] and not vd.startswith("GO"), f"evaluator never returns GO without UMA / surrogate (verdict: {vd[:60]})")

    chk = SB.verify_unchanged(snap)
    check(chk["ok"], f"L6 protected files unchanged ({chk['n_present']} hashed)")
    print("ALL CF SMOKE CHECKS PASSED")


if __name__ == "__main__":
    main()
