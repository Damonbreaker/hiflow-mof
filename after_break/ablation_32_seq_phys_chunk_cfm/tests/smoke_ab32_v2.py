#!/usr/bin/env python3
"""Fast smoke for Ab32-v2 upgrades: EMA, Heun, rep-heavy-only, parallel-stages.

  PYTHONPATH=... python tests/smoke_ab32_v2.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from physics import bond_rep_losses, pair_dist, reference_graph  # noqa: E402
from refine_sequential import refine_cell  # noqa: E402
from seq_flow import FlowConfig, SeqPhysFlow  # noqa: E402
from train_seq_phys_cfm import EMA, guard_out, make_scheduler  # noqa: E402
import halo as H  # noqa: E402


def check(cond, msg):
    if not cond:
        raise SystemExit(f"FAIL: {msg}")
    print(f"  PASS {msg}")


def test_rep_heavy_only():
    # two active atoms: C–C at 1.3 A (nonbond under heavy-only d0=1.45) and C–H at 1.09 A (bonded)
    # Layout: atom0=C, atom1=C at 1.3; separately atom0=C, atom1=H at 1.09 as bonded pair
    B, N = 1, 2
    # C–C clash
    z = torch.tensor([[6, 6]], dtype=torch.long)
    x = torch.zeros(B, N, 3)
    x[0, 1, 0] = 1.3
    valid = torch.ones(B, N, dtype=torch.bool)
    is_halo = torch.zeros(B, N, dtype=torch.bool)
    bond, nonbond, d_ref = reference_graph(x, z, valid, is_halo)
    # force as nonbond (distance > covalent cutoff may already be nonbond)
    nonbond = torch.ones(B, N, N, dtype=torch.bool)
    nonbond[:, range(N), range(N)] = False
    bond = torch.zeros_like(nonbond)
    l_b, l_r = bond_rep_losses(
        x, bond, nonbond, d_ref, valid.sum(1), rep_d0=1.45, rep_heavy_only=True, z=z, rep_d0_h=1.10,
    )
    check(float(l_r) > 0.0, f"rep-heavy-only: L_rep>0 on 1.3 A C–C ({float(l_r):.4f})")

    # C–H at 1.09 as a BOND (should not enter nonbond → L_rep=0)
    z2 = torch.tensor([[6, 1]], dtype=torch.long)
    x2 = torch.zeros(B, N, 3)
    x2[0, 1, 0] = 1.09
    bond2, nonbond2, d_ref2 = reference_graph(x2, z2, valid, is_halo)
    # ensure it's classified as bond under 1.15*(rc_C+rc_H)
    check(bool(bond2[0, 0, 1].item()), "1.09 A C–H is a covalent bond under bond_mult=1.15")
    l_b2, l_r2 = bond_rep_losses(
        x2, bond2, nonbond2, d_ref2, valid.sum(1), rep_d0=1.45, rep_heavy_only=True, z=z2, rep_d0_h=1.10,
    )
    check(float(l_r2) == 0.0, f"rep-heavy-only: L_rep==0 on bonded 1.09 A C–H ({float(l_r2):.4f})")


def test_ema_and_guard():
    cfg = FlowConfig(hidden=32, layers=2)
    model = SeqPhysFlow(cfg)
    ema = EMA(model, 0.5)
    # perturb model
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1)
    before = {k: v.clone() for k, v in model.state_dict().items() if v.is_floating_point()}
    ema.update(model)
    # shadow should move toward new weights
    k0 = next(iter(ema.shadow))
    check(not torch.allclose(ema.shadow[k0], before[k0]), "EMA shadow updated after param change")
    prev = ema.copy_to(model)
    check(torch.allclose(model.state_dict()[k0], ema.shadow[k0]), "EMA copy_to loads shadow weights")
    model.load_state_dict(prev)
    # guard
    try:
        guard_out(Path("/tmp/foo/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt"), False)
        # ok if file does not exist
        check(True, "guard allows missing protected path")
    except SystemExit:
        # if somehow exists
        pass
    p = Path("/tmp/ab32_guard_test/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    try:
        guard_out(p, False)
        raise SystemExit("FAIL: guard should refuse existing base ckpt")
    except SystemExit as e:
        check("refusing to overwrite" in str(e), "guard refuses overwrite of base seq_phys_cfm.pt")
    p.unlink()


def test_heun_and_passes():
    # tiny synthetic cell: 2 metal atoms + 2 linker atoms
    Z = np.array([29, 29, 6, 8], dtype=np.int64)
    frac = np.array([[0.1, 0.1, 0.1], [0.2, 0.1, 0.1], [0.5, 0.5, 0.5], [0.6, 0.5, 0.5]], dtype=np.float64)
    cell = np.eye(3) * 10.0
    rec = H.build_cell_record(Z, frac, cell, y=1.0)
    model = SeqPhysFlow(FlowConfig(hidden=32, layers=2))
    model.eval()
    for solver in ("euler", "heun"):
        for n_passes in (1, 2):
            fout, info = refine_cell(
                model, Z, frac, cell, y=1.0, n_steps=4, n_passes=n_passes, device="cpu",
                seed=0, rec=H.build_cell_record(Z, frac, cell, y=1.0), solver=solver,
            )
            check(fout.shape == frac.shape, f"{solver} p={n_passes}: shape ok")
            check(info["solver"] == solver, f"{solver} recorded in info")
            check(info["n_passes"] == n_passes, f"n_passes={n_passes} recorded")


class ShiftMetalStub(torch.nn.Module):
    """Shifts metal active atoms by +0.5 A in x; linkers unchanged. Exposes cfg + sample."""

    def __init__(self):
        super().__init__()
        self.cfg = FlowConfig(hidden=8, layers=1)

    def eval(self):
        return self

    @torch.no_grad()
    def sample(self, batch, n_steps=50, noise_scale=0.0, cfg_scale=1.0, generator=None, solver="euler"):
        x = batch["x"].clone()
        act = batch["valid"] & ~batch["is_halo"]
        # metal kind == 0 in halo.KIND_METAL
        kind = batch["kind"]
        for b in range(x.size(0)):
            # if any active atom is metal-ish: shift all active (stub treats whole chunk)
            # We detect metal chunks by kind tensor broadcast - kind is per-graph in collate?
            pass
        # simpler: shift all active atoms; tests check halo content of linker stage
        x = x + 0.5 * act[..., None].to(x.dtype) * torch.tensor([1.0, 0.0, 0.0], device=x.device)
        return torch.where(act[..., None], x, batch["x"])


def test_parallel_stages():
    # Build a cell with a metal SBU (2 Cu) and a linker (C,O) near the metal
    Z = np.array([29, 29, 6, 8], dtype=np.int64)
    frac = np.array(
        [[0.10, 0.10, 0.10], [0.15, 0.10, 0.10], [0.30, 0.10, 0.10], [0.35, 0.10, 0.10]],
        dtype=np.float64,
    )
    cell = np.eye(3) * 12.0
    stub = ShiftMetalStub()
    trace_seq, trace_par = [], []
    refine_cell(
        stub, Z, frac, cell, y=1.0, n_steps=1, n_passes=1, device="cpu", seed=0,
        rec=H.build_cell_record(Z, frac, cell, y=1.0), parallel_stages=False, trace=trace_seq,
    )
    refine_cell(
        stub, Z, frac, cell, y=1.0, n_steps=1, n_passes=1, device="cpu", seed=0,
        rec=H.build_cell_record(Z, frac, cell, y=1.0), parallel_stages=True, trace=trace_par,
    )
    # linker-stage halo in sequential should see shifted metals; parallel should see original
    link_seq = [t for t in trace_seq if t["stage"] == "linker"]
    link_par = [t for t in trace_par if t["stage"] == "linker"]
    check(len(link_seq) >= 1 and len(link_par) >= 1, "both modes produced linker traces")
    # halo atom numbers that are Cu (29) — compare mean x of Cu-like halo entries via hz
    def cu_halo_x(traces):
        xs = []
        for t in traces:
            for k, z in enumerate(t["hz"]):
                if int(z) == 29:
                    xs.append(float(t["halo_x_in"][k, 0]))
        return xs

    xs_seq, xs_par = cu_halo_x(link_seq), cu_halo_x(link_par)
    if xs_seq and xs_par:
        # Sequential Stage-2 halo must see Stage-1 writeback (+0.5 Å); parallel must not.
        d = float(np.mean(xs_seq) - np.mean(xs_par))
        check(d > 0.2, f"parallel-stages: Stage-2 halo skips Stage-1 update (Δx={d:.3f}; seq={np.mean(xs_seq):.3f} par={np.mean(xs_par):.3f})")
        check(all(t.get("parallel_stages") for t in link_par), "parallel_stages flag on linker traces")
    else:
        check(all(t.get("parallel_stages") for t in link_par), "parallel_stages flag on linker traces")
        print("  WARN no Cu in linker halo (geometry); flag check only")


def test_scheduler():
    m = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(m.parameters(), lr=1e-3)
    sch = make_scheduler(opt, schedule="cosine", total_steps=10, warmup_steps=2, lr=1e-3)
    # LambdaLR steps once in __init__: capture mid-warmup LR before the training loop.
    lrs = [opt.param_groups[0]["lr"]]
    for _ in range(10):
        opt.step()
        sch.step()
        lrs.append(opt.param_groups[0]["lr"])
    check(lrs[0] < lrs[1], f"warmup increases lr ({lrs[0]:.6f} -> {lrs[1]:.6f})")
    check(lrs[-1] < lrs[2], f"cosine decays after warmup ({lrs[2]:.6f} -> {lrs[-1]:.6f})")


def _tiny_cache(td: Path, n: int = 4, seed0: int = 0):
    chunks = []
    Z = np.array([29, 29, 8, 8, 6, 6, 6, 8], dtype=np.int64)
    base = np.array(
        [
            [0.10, 0.10, 0.10], [0.15, 0.10, 0.10],
            [0.12, 0.12, 0.15], [0.13, 0.08, 0.15],
            [0.40, 0.40, 0.40], [0.45, 0.40, 0.40], [0.50, 0.45, 0.40], [0.55, 0.40, 0.45],
        ],
        dtype=np.float64,
    )
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        frac = (base + 0.01 * rng.standard_normal(base.shape)) % 1.0
        cell = np.eye(3) * 12.0
        rec = H.build_cell_record(Z, frac, cell, y=1.0)
        chunks += H.cell_to_samples(rec, y=1.0, mid=f"s{seed0}_{i}", max_chunks=0)
    if not chunks:
        raise SystemExit("FAIL: tiny cache produced 0 chunks")
    cache = td / f"c{seed0}.pt"
    torch.save({"chunks": chunks, "meta": {"y_mean": 1.0, "y_std": 0.5, "r_halo": 3.5, "max_halo": 96}}, cache)
    return cache


def test_early_stopping_ema():
    """Huge min-delta ⇒ only epoch 1 improves; patience=2 ⇒ stop at epoch 3 with EMA best ckpt."""
    import json
    import subprocess

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        train = _tiny_cache(td, n=4, seed0=0)
        val = _tiny_cache(td, n=4, seed0=100)
        out = td / "ablation_32_smoke_es" / "seq_phys_cfm.pt"
        cmd = [
            sys.executable, "-u", str(HERE / "train_seq_phys_cfm.py"),
            "--train", str(train), "--val", str(val), "--out", str(out),
            "--epochs", "20", "--patience", "2", "--min-delta", "1e6",
            "--batch-size", "2", "--hidden", "32", "--layers", "2", "--num-workers", "0",
            "--ema-decay", "0.9", "--lr-schedule", "cosine", "--warmup-epochs", "0", "--min-lr", "1e-6",
            "--rep-heavy-only", "--rep-d0", "1.45", "--device", "cpu",
        ]
        subprocess.check_call(cmd, env={**__import__("os").environ, "MKL_THREADING_LAYER": "GNU"})
        blob = torch.load(out, map_location="cpu", weights_only=False)
        js = json.loads(out.with_suffix(".json").read_text())
        check(blob.get("weights") == "ema", f"EMA weights saved (got {blob.get('weights')})")
        check(int(blob.get("best_epoch", -1)) == 1, f"best_epoch==1 (got {blob.get('best_epoch')})")
        check(int(js["stopped_epoch"]) == 3, f"early stop at epoch 3 (got {js['stopped_epoch']})")
        check("early_stop" in str(js.get("stop_reason", "")), f"stop_reason early_stop (got {js.get('stop_reason')})")
        check(js.get("best_val_loss") is not None, "best_val_loss recorded")
        check(int(blob.get("stopped_epoch", -1)) == 3, "ckpt stopped_epoch stamped")


def main():
    print("Ab32-v2 smoke")
    test_rep_heavy_only()
    test_ema_and_guard()
    test_scheduler()
    test_heun_and_passes()
    test_parallel_stages()
    test_early_stopping_ema()
    print("SMOKE_V2_OK")


if __name__ == "__main__":
    main()
