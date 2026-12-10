#!/usr/bin/env python3
"""Train the CrystalFlow-style joint (A, X) refiner (Ablation 34). Sandboxed: writes only inside this directory
(or ``hydra/singlerun/ablation_34_*``); can WARM-START from an Ab32 SHCF checkpoint but only READS it.

  # dry run (1 epoch, 10 MOFs) - local
  python train_joint.py --train clouds/joint_smoke_train.pt --val clouds/joint_smoke_val.pt --epochs 1 \
      --atom-type-mode valence_masked --tag smoke_vm --device cpu
  # PRAGYA (NOT submitted by this script): see pragya/train_ab34.pbs
"""
from __future__ import annotations

import argparse
import copy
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
from joint_data import JointChunkDataset, collate_joint  # noqa: E402
from joint_flow import JointConfig, JointFlow  # noqa: E402
from lattice_flow import LatticeCellDataset, LatticeFlowNet, collate_lattice, lattice_loss  # noqa: E402


class EMA:
    def __init__(self, model, decay):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)

    def copy_to(self, model):
        prev = copy.deepcopy(model.state_dict())
        cur = model.state_dict()
        for k, v in self.shadow.items():
            cur[k].copy_(v)
        return prev


def make_sched(opt, total, warm, lr, eta_min):
    def f(step):
        s = step + 1
        if warm > 0 and s <= warm:
            return max(s / warm, 1e-8)
        p = min(max((s - warm) / max(total - warm, 1), 0.0), 1.0)
        floor = eta_min / max(lr, 1e-12)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))

    return torch.optim.lr_scheduler.LambdaLR(opt, f)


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
    ap.add_argument("--tag", default="ablation_34_joint", help="checkpoint dir name under ablation_34_crystalflow_joint/ckpt/")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--atom-type-mode", choices=["unconstrained", "valence_masked"], default="valence_masked")
    ap.add_argument("--flow-lattice", action="store_true", help="also train the 6-D polar-decomposition lattice flow (comparison arm)")
    ap.add_argument("--init-from-shcf", type=Path, default=None, help="READ-ONLY Ab32 seq_phys_cfm.pt to warm-start shared layers")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--limit-chunks", type=int, default=0)
    ap.add_argument("--patience", type=int, default=0)
    ap.add_argument("--min-delta", type=float, default=1e-5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--warmup-epochs", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.0)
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
    ap.add_argument("--sigma-k", type=float, default=0.04)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = SB.assert_writable(args.out if args.out else HERE / "ckpt" / args.tag / "joint_cfm.pt")
    snap = SB.snapshot(tuple(p for p in [args.init_from_shcf] if p))
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL: --device cuda but CUDA unavailable (use a GPU node or --device cpu)")
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ds = JointChunkDataset(args.train, limit=args.limit_chunks)
    meta = ds.meta
    cfg = JointConfig(
        hidden=args.hidden, layers=args.layers, n_rbf=args.n_rbf, r_cut=args.r_cut, r_halo=float(meta.get("r_halo", 3.5)),
        max_halo=int(meta.get("max_halo", 96)), sigma_local_max=args.sigma_local_max, p_clean_internal=args.p_clean_internal,
        max_rot_deg=args.max_rot_deg, shift_sigma=args.shift_sigma, center_cfm=args.center_cfm, halo_noise=args.halo_noise,
        p_uncond=args.p_uncond, w_bond=args.w_bond, w_rep=args.w_rep, d_a=args.d_a, atom_type_mode=args.atom_type_mode,
        sigma_a=args.sigma_a, p_corrupt=args.p_corrupt, p_clean_types=args.p_clean_types, w_a=args.w_a, w_ce=args.w_ce, tau=args.tau,
    )
    model = JointFlow(cfg).to(device)
    warm = None
    if args.init_from_shcf is not None:
        warm = model.warm_start_from_shcf(str(args.init_from_shcf))
        print(f"warm-started from {args.init_from_shcf}: loaded={warm['loaded']} skipped={len(warm['skipped'])}", flush=True)
    lat_net = lat_loader = None
    params = list(model.parameters())
    if args.flow_lattice:
        cells = meta.get("cells") or []
        if not cells:
            raise SystemExit("--flow-lattice needs meta['cells'] in the cache (rebuild with joint_data.py build)")
        lat_ds = LatticeCellDataset(cells, ds.y_mean, ds.y_std)
        lat_loader = DataLoader(lat_ds, batch_size=min(args.batch_size, max(len(lat_ds), 1)), shuffle=True, collate_fn=collate_lattice, drop_last=False)
        lat_net = LatticeFlowNet(hidden=args.hidden, sigma_k=args.sigma_k).to(device)
        params += list(lat_net.parameters())
    ema = EMA(model, args.ema_decay) if args.ema_decay > 0 else None
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=len(ds) > args.batch_size, collate_fn=collate_joint, num_workers=args.num_workers)
    vloader = None
    if args.val and Path(args.val).is_file():
        vds = JointChunkDataset(args.val, y_mean=ds.y_mean, y_std=ds.y_std, limit=args.limit_chunks)
        vloader = DataLoader(vds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_joint)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = max(args.epochs * max(len(loader), 1), 1)
    sched = make_sched(opt, total, int(round(args.warmup_epochs * max(len(loader), 1))), args.lr, args.min_lr)
    print(
        f"out={out} mode={args.atom_type_mode} chunks={len(ds)} batches/ep={len(loader)} params={sum(p.numel() for p in model.parameters())} "
        f"lattice={'on' if lat_net else 'off'} device={device} y_mean={ds.y_mean:.4f} y_std={ds.y_std:.4f}", flush=True,
    )

    def save(epoch, best, step, tag_weights):
        blob = model.bundle()
        if ema is not None:
            prev = ema.copy_to(model)
            blob = model.bundle()
            model.load_state_dict(prev)
        blob.update(
            y_mean=ds.y_mean, y_std=ds.y_std, atom_type_mode=args.atom_type_mode, best_epoch=int(epoch), best_val_loss=float(best),
            step=step, weights=tag_weights, train_cache=str(args.train), init_from_shcf=str(args.init_from_shcf) if args.init_from_shcf else None,
            note="Ab34 CrystalFlow-style joint (A,X) refiner; sandbox checkpoint (never overwrites Flagship/Ab32 files)",
        )
        if lat_net is not None:
            blob["lattice"] = {"state_dict": lat_net.state_dict(), "hidden": args.hidden, "sigma_k": args.sigma_k}
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(blob, out)

    t0 = time.time()
    step, best, best_ep, bad = 0, float("inf"), 0, 0
    hist, stop = [], ""
    lat_iter = iter(lat_loader) if lat_loader else None
    for epoch in range(1, args.epochs + 1):
        model.train()
        acc, ns, te, hit = {}, 0, time.time(), False
        for batch in loader:
            batch = to_device(batch, device)
            o = model.forward_loss(batch)
            loss = o["loss"]
            if lat_net is not None:
                try:
                    lb = next(lat_iter)
                except StopIteration:
                    lat_iter = iter(lat_loader)
                    lb = next(lat_iter)
                lo = lattice_loss(lat_net, to_device(lb, device))
                loss = loss + lo["loss"]
                o = {**o, "l_k": lo["l_k"]}
            opt.zero_grad(set_to_none=True)
            loss.backward()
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
        "out": str(out), "atom_type_mode": args.atom_type_mode, "flow_lattice": bool(lat_net), "steps": step, "best_epoch": best_ep,
        "best_val_loss": best if math.isfinite(best) else None, "stop_reason": stop or "epochs_complete", "history": hist,
        "cfg": cfg.__dict__, "warm_start": warm, "protected_files_check": SB.verify_unchanged(snap),
    }
    SB.write_json(out.with_suffix(".json"), summary)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("history", "cfg")}, indent=2, default=str))


if __name__ == "__main__":
    main()
