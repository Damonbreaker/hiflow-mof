#!/usr/bin/env python3
"""Train the CrystalFlow-style joint (lattice k, fractional F, atom type A) refiner (Ablation 34, ``joint_crystalflow.py``).
Sandboxed: writes only inside this directory (or ``hydra/singlerun/ablation_34_*``); can WARM-START from an Ab32 SHCF
checkpoint but only READS it. One batch element = one CELL (all its cached halo chunks), so the lattice head pools per cell.

  Arm C   (fixed types + lattice):             --atom-type-mode fixed          --flow-lattice
  Arm B   (valence-masked types, no lattice):  --atom-type-mode valence_masked
  Arm B+C (both):                              --atom-type-mode valence_masked --flow-lattice
  diagnostic only:                             --atom-type-mode unconstrained

  # dry run (1 epoch, 10 MOFs) - local
  python joint_data.py build --split train --limit 10 --out clouds/cf_smoke_train.pt
  python train_joint_cf.py --train clouds/cf_smoke_train.pt --epochs 1 --atom-type-mode fixed --flow-lattice --tag smoke_C
  # PRAGYA (NOT submitted): pragya/run_train_arm_{c,b,bc}.pbs
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
A32 = HERE.parent / "ablation_32_seq_phys_chunk_cfm"
for _p in (A32, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import sandbox as SB  # noqa: E402
from halo_data import to_device  # noqa: E402
from joint_crystalflow import CF_MODES, CFConfig, CellGroupDataset, JointCrystalFlow, collate_cells, fit_bond_reference  # noqa: E402
from train_joint import EMA, make_sched  # noqa: E402


def run_eval(model, loader, device):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(123)
    acc, n = {}, 0
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model.forward_loss(batch, gen)
            b = batch["z"].size(0)
            for k, v in out.items():
                acc[k] = acc.get(k, 0.0) + float(v) * b
            n += b
    return {k: v / n for k, v in acc.items()} if n else {"loss": float("inf")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--tag", default="ablation_34_cf")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--atom-type-mode", choices=list(CF_MODES), default="fixed")
    ap.add_argument("--flow-lattice", action="store_true", help="CrystalFlow 6-D polar-decomposition lattice flow (k in R^6)")
    ap.add_argument("--sigma-k", type=float, default=0.04, help="lattice strain prior; calibrate with audit_lattice_strain.py")
    ap.add_argument("--w-k", type=float, default=1.0)
    ap.add_argument("--init-from-shcf", type=Path, default=None, help="READ-ONLY Ab32 seq_phys_cfm.pt to warm-start shared layers")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--limit-cells", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--min-delta", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=8, help="CELLS per batch (each carries <= ~12 cached chunks)")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n-rbf", type=int, default=24)
    ap.add_argument("--r-cut", type=float, default=4.5)
    ap.add_argument("--d-a", type=int, default=16)
    ap.add_argument("--sigma-a", type=float, default=0.15)
    ap.add_argument("--p-corrupt", type=float, default=0.30)
    ap.add_argument("--p-clean-types", type=float, default=0.20)
    ap.add_argument("--w-a", type=float, default=1.0)
    ap.add_argument("--w-ce", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=0.5)
    # coordinate side: defaults == the paper SHCF recipe (ablation_32_abl_no_strain_prior)
    ap.add_argument("--sigma-local-max", type=float, default=0.12)
    ap.add_argument("--p-clean-internal", type=float, default=0.0)
    ap.add_argument("--max-rot-deg", type=float, default=0.0)
    ap.add_argument("--shift-sigma", type=float, default=0.0)
    ap.add_argument("--center-cfm", dest="center_cfm", action="store_true", default=True)
    ap.add_argument("--no-center-cfm", dest="center_cfm", action="store_false")
    ap.add_argument("--halo-noise", type=float, default=0.04)
    ap.add_argument("--p-uncond", type=float, default=0.1)
    ap.add_argument("--w-bond", type=float, default=20.0)
    ap.add_argument("--w-rep", type=float, default=5.0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = SB.assert_writable(args.out if args.out else HERE / "ckpt" / args.tag / "joint_cf.pt")
    snap = SB.snapshot(tuple(p for p in [args.init_from_shcf] if p))
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL: --device cuda but CUDA unavailable (use a GPU node or --device cpu)")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ds = CellGroupDataset(args.train, limit_cells=args.limit_cells)
    meta = ds.meta
    cfg = CFConfig(
        hidden=args.hidden, layers=args.layers, n_rbf=args.n_rbf, r_cut=args.r_cut, r_halo=float(meta.get("r_halo", 3.5)),
        max_halo=int(meta.get("max_halo", 96)), sigma_local_max=args.sigma_local_max, p_clean_internal=args.p_clean_internal,
        max_rot_deg=args.max_rot_deg, shift_sigma=args.shift_sigma, center_cfm=args.center_cfm, halo_noise=args.halo_noise,
        p_uncond=args.p_uncond, w_bond=args.w_bond, w_rep=args.w_rep, d_a=args.d_a, atom_type_mode=args.atom_type_mode,
        sigma_a=args.sigma_a, p_corrupt=args.p_corrupt, p_clean_types=args.p_clean_types, w_a=args.w_a, w_ce=args.w_ce, tau=args.tau,
        flow_lattice=bool(args.flow_lattice), sigma_k=args.sigma_k, w_k=args.w_k,
    )
    model = JointCrystalFlow(cfg).to(device)
    warm = None
    if args.init_from_shcf is not None:
        warm = model.warm_start_from_shcf(str(args.init_from_shcf))
        print(f"warm-started from {args.init_from_shcf}: loaded={warm['loaded']} skipped={len(warm['skipped'])}", flush=True)
    if args.flow_lattice:  # per-element-pair reference bond length used by the lattice head's least-squares strain estimate
        tab = fit_bond_reference([c for it in ds.items for c in it["chunks"]])
        model.net.set_bond_ref(tab.to(device))
        print(f"fitted bond-length reference table from {sum(len(it['chunks']) for it in ds.items)} chunks", flush=True)
    params = list(model.parameters())
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=len(ds) > args.batch_size, collate_fn=collate_cells, num_workers=args.num_workers)
    vloader = None
    if args.val and Path(args.val).is_file():
        vds = CellGroupDataset(args.val, y_mean=ds.y_mean, y_std=ds.y_std, limit_cells=args.limit_cells)
        vloader = DataLoader(vds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_cells)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = max(args.epochs * max(len(loader), 1), 1)
    sched = make_sched(opt, total, int(round(args.warmup_epochs * max(len(loader), 1))), args.lr, args.min_lr)
    print(
        f"out={out} mode={args.atom_type_mode} lattice={'on' if args.flow_lattice else 'off'} sigma_k={args.sigma_k} cells={len(ds)} "
        f"batches/ep={len(loader)} params={sum(p.numel() for p in model.parameters())} device={device} y_mean={ds.y_mean:.4f} y_std={ds.y_std:.4f}",
        flush=True,
    )

    def save(epoch, best, step, tag_weights):
        blob = model.bundle()
        if ema is not None:
            prev = ema.copy_to(model)
            blob = model.bundle()
            model.load_state_dict(prev)
        blob.update(
            y_mean=ds.y_mean, y_std=ds.y_std, atom_type_mode=args.atom_type_mode, flow_lattice=bool(args.flow_lattice), best_epoch=int(epoch),
            best_val_loss=float(best), step=step, weights=tag_weights, train_cache=str(args.train),
            init_from_shcf=str(args.init_from_shcf) if args.init_from_shcf else None,
            note="Ab34 CrystalFlow-style joint (k, F, A) refiner; sandbox checkpoint (never overwrites Flagship/Ab32 files)",
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, out)

    t0 = time.time()
    step, best, best_ep, bad = 0, float("inf"), 0, 0
    hist, stop = [], ""
    for epoch in range(1, args.epochs + 1):
        model.train()
        acc, ns, te, hit = {}, 0, time.time(), False
        for batch in loader:
            batch = to_device(batch, device)
            o = model.forward_loss(batch)
            opt.zero_grad(set_to_none=True)
            o["loss"].backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            sched.step()
            step += 1
            b = batch["z"].size(0)
            for k, v in o.items():
                acc[k] = acc.get(k, 0.0) + float(v.detach()) * b
            ns += b
            if args.max_steps and step >= args.max_steps:
                hit, stop = True, f"max_steps={args.max_steps}"
                break
            if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
                hit, stop = True, f"max_minutes={args.max_minutes}"
                break
        tr = {k: v / max(ns, 1) for k, v in acc.items()}
        rec = {"epoch": epoch, "step": step, "sec": round(time.time() - te, 1), **{f"train_{k}": v for k, v in tr.items()}}
        mon = tr["loss"]
        if vloader is not None:
            prev = ema.copy_to(model) if ema is not None else None
            ev = run_eval(model, vloader, device)
            if prev is not None:
                model.load_state_dict(prev)
            rec.update({f"val_{k}": v for k, v in ev.items()})
            mon = ev["loss"]
        hist.append(rec)
        print(f"epoch {epoch:3d} step {step} " + " ".join(f"{k}={v:.4f}" for k, v in rec.items() if isinstance(v, float) and k != "sec"), flush=True)
        if mon < best - args.min_delta or best_ep == 0:
            best, best_ep, bad = float(mon), epoch, 0
            save(epoch, best, step, "ema" if ema is not None else "raw")
            print(f"  saved {out} (best={best:.5f} @ep{best_ep})", flush=True)
        else:
            bad += 1
        if hit:
            break
        if args.patience and bad >= args.patience:
            stop = f"early_stop patience={args.patience}"
            break
    summary = {
        "out": str(out), "atom_type_mode": args.atom_type_mode, "flow_lattice": bool(args.flow_lattice), "sigma_k": args.sigma_k, "steps": step,
        "best_epoch": best_ep, "best_val_loss": best if math.isfinite(best) else None, "stop_reason": stop or "epochs_complete",
        "history": hist, "cfg": cfg.__dict__, "warm_start": warm, "protected_files_check": SB.verify_unchanged(snap),
    }
    SB.write_json(out.with_suffix(".json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("history", "cfg")}, indent=2, default=str))


if __name__ == "__main__":
    main()
