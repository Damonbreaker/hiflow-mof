#!/usr/bin/env python3
"""Train the Ab32 physics-informed halo chunk CFM.

  python train_seq_phys_cfm.py --train clouds/halo_train_co2_wc.pt --val clouds/halo_val_co2_wc.pt \
      --out hydra/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt --epochs 12 --device cpu

  # Ab32-v2 (own directory; never overwrites the base ckpt):
  python train_seq_phys_cfm.py ... --tag ablation_32_co2_wc_seq_phys_v2 --epochs 150 --patience 12 \
      --ema-decay 0.999 --lr-schedule cosine --warmup-epochs 3 --min-lr 1e-6 \
      --rep-heavy-only --rep-d0 1.45

Never writes to any Ab30/Ab31 checkpoint path (refuses chunk_cfm.pt / ablation_31_*).
Refuses to overwrite the frozen base ``ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt`` unless
``--allow-overwrite-base`` is set.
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
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from hiflow_mof.stage3_shcf.halo_data import HaloChunkDataset, collate_halo, to_device  # noqa: E402
from hiflow_mof.stage3_shcf.seq_flow import FlowConfig, SeqPhysFlow  # noqa: E402

PROTECTED_BASE = "ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt"


class EMA:
    """Exponential moving average of model parameters (shadow copy)."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k not in self.shadow or not v.is_floating_point():
                continue
            self.shadow[k].mul_(d).add_(v.detach(), alpha=1.0 - d)

    def copy_to(self, model: torch.nn.Module) -> dict:
        """Load EMA weights into ``model``; return the previous state_dict for restore."""
        prev = copy.deepcopy(model.state_dict())
        cur = model.state_dict()
        for k, v in self.shadow.items():
            if k in cur and cur[k].shape == v.shape:
                cur[k].copy_(v)
        return prev


def make_scheduler(
    opt,
    *,
    schedule: str,
    total_steps: int,
    warmup_steps: int,
    lr: float,
    eta_min: float = 1e-6,
):
    """Linear warmup then cosine decay to ``eta_min`` (CosineAnnealingLR-equivalent via LambdaLR)."""
    schedule = (schedule or "cosine").lower()
    if schedule in ("none", "const", "constant"):
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
    if schedule != "cosine":
        raise SystemExit(f"unknown --lr-schedule {schedule}; use cosine|none")
    warm = max(int(warmup_steps), 0)
    total = max(int(total_steps), 1)

    def lr_lambda(step: int) -> float:
        # LambdaLR multiplies the base lr; step is 0-indexed after each opt.step().
        s = step + 1
        if warm > 0 and s <= warm:
            return max(s / float(warm), 1e-8)
        progress = (s - warm) / max(total - warm, 1)
        progress = min(max(progress, 0.0), 1.0)
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        floor = eta_min / max(lr, 1e-12)
        return floor + (1.0 - floor) * cos

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)


def run_eval(model, loader, device, seed=123) -> dict:
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    acc: dict[str, float] = {}
    n = 0
    with torch.no_grad():
        for batch in loader:
            batch = to_device(batch, device)
            out = model.forward_loss(batch, gen)
            b = batch["z"].size(0)
            for k, v in out.items():
                acc[k] = acc.get(k, 0.0) + float(v) * b
            n += b
    if n == 0:
        return {"loss": float("inf")}
    return {k: v / n for k, v in acc.items()}


def resolve_out(args) -> Path:
    if args.out is not None and args.tag:
        raise SystemExit("pass only one of --out or --tag")
    if args.out is not None:
        out = Path(args.out)
    else:
        tag = args.tag or "ablation_32_co2_wc_seq_phys"
        base = Path(args.out_dir) if args.out_dir else (ROOT / "hydra" / "singlerun" / tag)
        out = base / "seq_phys_cfm.pt"
    out = out.resolve() if out.is_absolute() else (Path.cwd() / out).resolve()
    return out


def guard_out(out: Path, allow_overwrite_base: bool) -> None:
    s = str(out)
    if out.name == "chunk_cfm.pt" or "/ablation_31_" in s or s.endswith("/ablation_31_chunk_cfm"):
        raise SystemExit(f"FATAL: refusing Ab31 path {out}")
    if PROTECTED_BASE in s.replace("\\", "/") and not allow_overwrite_base:
        if out.is_file():
            raise SystemExit(
                f"FATAL: refusing to overwrite protected base checkpoint {out}\n"
                f"  Use --tag ablation_32_co2_wc_seq_phys_v2 (or another tag) / --out-dir, "
                f"or pass --allow-overwrite-base only if you really mean it."
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="explicit checkpoint path (mutually exclusive with --tag)")
    ap.add_argument("--tag", type=str, default="", help="hydra/singlerun/<tag>/seq_phys_cfm.pt")
    ap.add_argument("--out-dir", type=Path, default=None, help="directory for seq_phys_cfm.pt (with or without --tag)")
    ap.add_argument("--allow-overwrite-base", action="store_true")
    ap.add_argument("--epochs", type=int, default=12, help="epoch ceiling; early stopping may halt sooner")
    ap.add_argument("--patience", type=int, default=0, help="epochs without val improvement before stop (0=disabled)")
    ap.add_argument("--min-delta", type=float, default=1e-5, help="minimum val_loss improvement to reset patience")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many optimiser steps (smoke test)")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop cleanly after this budget (best ckpt already saved)")
    ap.add_argument("--limit-chunks", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--min-lr", type=float, default=1e-6, help="cosine floor (eta_min)")
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--lr-schedule", default="cosine", choices=["cosine", "none"])
    ap.add_argument("--warmup-epochs", type=float, default=0.0)
    ap.add_argument("--ema-decay", type=float, default=0.0, help="0 = off (backward compatible); v2 uses 0.999")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--n-rbf", type=int, default=24)
    ap.add_argument("--r-cut", type=float, default=4.5)
    ap.add_argument("--r-halo", type=float, default=None, help="override cache r_halo; 0 implies --no-halo")
    ap.add_argument("--sigma-local-max", type=float, default=0.08, help="per-chunk jitter sigma ~ U(0, this) (A)")
    ap.add_argument("--p-clean-internal", type=float, default=0.25, help="fraction of chunks with zero internal jitter")
    ap.add_argument("--max-rot-deg", type=float, default=5.0)
    ap.add_argument("--p-uncond", type=float, default=0.1)
    ap.add_argument("--w-bond", type=float, default=20.0)
    ap.add_argument("--w-rep", type=float, default=5.0)
    ap.add_argument("--rep-d0", type=float, default=1.2)
    ap.add_argument("--rep-d0-h", type=float, default=1.10)
    ap.add_argument("--rep-heavy-only", action="store_true")
    ap.add_argument("--shift-sigma", type=float, default=0.15, help="rigid translation of the active chunk in x0 (A per axis)")
    ap.add_argument("--halo-noise", type=float, default=0.04, help="A; noise on the halo coordinates the net sees in training (never targets)")
    ap.add_argument("--center-cfm", action="store_true", help="OLD behaviour: centred L_cfm (cannot learn rigid translation)")
    ap.add_argument("--phys-t-power", type=float, default=2.0, help="L_bond / L_rep are multiplied by t**this")
    ap.add_argument("--w-mean", type=float, default=0.0, help="extra weight on the mean-velocity term (redundant if L_cfm uncentred)")
    ap.add_argument("--no-halo", action="store_true", help="ablation: drop halo atoms from the graph")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prop", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    out = resolve_out(args)
    guard_out(out, args.allow_overwrite_base)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "FATAL train_seq_phys_cfm.py: --device cuda but torch.cuda.is_available() is False "
            "(run on a PBS GPU node via qsub, not a login node; or pass --device cpu)"
        )
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    ds = HaloChunkDataset(args.train, limit=args.limit_chunks)
    meta = ds.meta
    r_halo = float(meta.get("r_halo", 3.5)) if args.r_halo is None else float(args.r_halo)
    no_halo = bool(args.no_halo) or r_halo <= 0.0
    if no_halo:
        r_halo = 0.0
    cfg = FlowConfig(
        hidden=args.hidden,
        layers=args.layers,
        n_rbf=args.n_rbf,
        r_cut=args.r_cut,
        r_halo=r_halo,
        max_halo=int(meta.get("max_halo", 96)),
        sigma_local_max=args.sigma_local_max,
        p_clean_internal=args.p_clean_internal,
        max_rot_deg=args.max_rot_deg,
        p_uncond=args.p_uncond,
        w_bond=args.w_bond,
        w_rep=args.w_rep,
        rep_d0=args.rep_d0,
        rep_d0_h=args.rep_d0_h,
        rep_heavy_only=args.rep_heavy_only,
        shift_sigma=args.shift_sigma,
        halo_noise=0.0 if no_halo else args.halo_noise,
        center_cfm=args.center_cfm,
        phys_t_power=args.phys_t_power,
        w_mean=args.w_mean,
        no_halo=no_halo,
    )
    model = SeqPhysFlow(cfg).to(device)
    ema = EMA(model, args.ema_decay) if args.ema_decay and args.ema_decay > 0 else None
    nw = max(int(args.num_workers), 0)
    kw = dict(num_workers=nw, collate_fn=collate_halo, pin_memory=str(device).startswith("cuda"))
    if nw > 0:
        kw.update(persistent_workers=True, prefetch_factor=2)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, drop_last=len(ds) > args.batch_size, **kw)
    vloader = None
    if args.val and Path(args.val).is_file():
        vds = HaloChunkDataset(args.val, y_mean=ds.y_mean, y_std=ds.y_std, limit=args.limit_chunks)
        vloader = DataLoader(vds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_halo)
    if args.patience > 0 and vloader is None:
        print("WARN: --patience>0 but no --val; early stopping will monitor train_loss", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = max(args.epochs * max(len(loader), 1), 1)
    warmup_steps = int(round(float(args.warmup_epochs) * max(len(loader), 1)))
    sched = make_scheduler(
        opt,
        schedule=args.lr_schedule,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        lr=args.lr,
        eta_min=float(args.min_lr),
    )
    n_par = sum(p.numel() for p in model.parameters())
    print(
        f"out={out} chunks={len(ds)} batches/epoch={len(loader)} params={n_par} device={device} "
        f"y_mean={ds.y_mean:.4f} y_std={ds.y_std:.4f} r_halo={cfg.r_halo} "
        f"sigma_local~U(0,{cfg.sigma_local_max}) (clean {cfg.p_clean_internal:.0%}) rot<={cfg.max_rot_deg}deg shift_sigma={cfg.shift_sigma} "
        f"halo_noise={cfg.halo_noise} cfm={'CENTRED' if cfg.center_cfm else 'uncentred'} "
        f"w_bond={cfg.w_bond} w_rep={cfg.w_rep} rep_d0={cfg.rep_d0}"
        f"{'(heavy-only H=' + str(cfg.rep_d0_h) + ')' if cfg.rep_heavy_only else ''} "
        f"(x t^{cfg.phys_t_power:g}) p_uncond={cfg.p_uncond} ema={args.ema_decay} "
        f"lr_schedule={args.lr_schedule} warmup_epochs={args.warmup_epochs} min_lr={args.min_lr} "
        f"patience={args.patience} min_delta={args.min_delta} no_halo={cfg.no_halo}",
        flush=True,
    )

    def save_best(epoch: int, best_val: float, step_i: int) -> str:
        if ema is not None:
            prev = ema.copy_to(model)
            blob = model.bundle()
            model.load_state_dict(prev)
            blob["ema_decay"] = float(args.ema_decay)
            blob["weights"] = "ema"
        else:
            blob = model.bundle()
            blob["weights"] = "raw"
        blob.update(
            y_mean=ds.y_mean,
            y_std=ds.y_std,
            prop=args.prop,
            train_cache=str(args.train),
            note="Ab32 physics-informed sequential halo chunk CFM; coords only (types fixed); lattice inherited",
            step=step_i,
            best_epoch=int(epoch),
            best_val_loss=float(best_val),
            stopped_epoch=None,  # filled on exit
            tag=args.tag or "",
            patience=int(args.patience),
            min_delta=float(args.min_delta),
        )
        torch.save(blob, out)
        return str(blob["weights"])

    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = 0
    best = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []
    stop_reason = ""
    stopped_epoch = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        acc: dict[str, float] = {}
        nseen = 0
        te = time.time()
        budget_hit = False
        for batch in loader:
            batch = to_device(batch, device)
            out_loss = model.forward_loss(batch)
            opt.zero_grad(set_to_none=True)
            out_loss["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            if ema is not None:
                ema.update(model)
            sched.step()
            step += 1
            b = batch["z"].size(0)
            for k, v in out_loss.items():
                acc[k] = acc.get(k, 0.0) + float(v.detach()) * b
            nseen += b
            if args.max_steps and step >= args.max_steps:
                budget_hit = True
                stop_reason = f"max_steps={args.max_steps}"
                break
            if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
                budget_hit = True
                stop_reason = f"max_minutes={args.max_minutes}"
                print(f"time budget {args.max_minutes} min reached at step {step}", flush=True)
                break
        tr = {k: v / max(nseen, 1) for k, v in acc.items()}
        rec = {"epoch": epoch, "step": step, "sec": round(time.time() - te, 1),
               "lr": float(opt.param_groups[0]["lr"]),
               **{f"train_{k}": v for k, v in tr.items()}}
        # evaluate with EMA weights when enabled
        restored = None
        if ema is not None:
            restored = ema.copy_to(model)
        monitor = tr["loss"]
        if vloader is not None:
            ev = run_eval(model, vloader, device)
            rec.update({f"val_{k}": v for k, v in ev.items()})
            monitor = ev["loss"]
        if restored is not None:
            model.load_state_dict(restored)
        history.append(rec)
        print(
            f"epoch {epoch:3d} step {step} "
            + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items() if k not in ("epoch", "step", "sec"))
            + f" ({rec['sec']}s)",
            flush=True,
        )

        improved = monitor < (best - float(args.min_delta))
        if improved or best_epoch == 0:
            best = float(monitor)
            best_epoch = int(epoch)
            bad_epochs = 0
            w = save_best(best_epoch, best, step)
            print(f"  saved {out} (best_val_loss={best:.6f}, best_epoch={best_epoch}, weights={w})", flush=True)
        else:
            bad_epochs += 1
            print(f"  no improve ({bad_epochs}/{args.patience if args.patience > 0 else '∞'}; best={best:.6f} @ ep{best_epoch})", flush=True)

        stopped_epoch = epoch
        if budget_hit:
            break
        if args.patience > 0 and bad_epochs >= int(args.patience):
            stop_reason = f"early_stop patience={args.patience}"
            print(f"early stopping at epoch {epoch} (best_epoch={best_epoch}, best_val_loss={best:.6f})", flush=True)
            break

    if not stop_reason:
        stop_reason = "epochs_complete"
    if best_epoch == 0:
        # degenerate: never saved (empty loader) — write something
        w = save_best(0, best if math.isfinite(best) else float("nan"), step)
        print(f"  saved fallback {out} weights={w}", flush=True)

    # stamp stopped_epoch onto the best checkpoint metadata
    if out.is_file():
        blob = torch.load(out, map_location="cpu", weights_only=False)
        blob["stopped_epoch"] = int(stopped_epoch)
        blob["best_epoch"] = int(best_epoch)
        blob["best_val_loss"] = float(best) if math.isfinite(best) else None
        blob["stop_reason"] = stop_reason
        torch.save(blob, out)

    summary = {
        "out": str(out),
        "best_val_loss": float(best) if math.isfinite(best) else None,
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "stop_reason": stop_reason,
        "steps": step,
        "history": history,
        "cfg": cfg.__dict__,
        "ema_decay": float(args.ema_decay),
        "lr_schedule": args.lr_schedule,
        "warmup_epochs": args.warmup_epochs,
        "min_lr": float(args.min_lr),
        "patience": int(args.patience),
        "min_delta": float(args.min_delta),
        "tag": args.tag or "",
    }
    out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
