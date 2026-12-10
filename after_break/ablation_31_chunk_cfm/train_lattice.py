#!/usr/bin/env python3
"""Train cell-level lattice head (separate from chunk CFM).

  python train_lattice.py --train labels/lattice_pairs_train.pt --out clouds/lattice_head.pt --amp
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset_cfm import LatticePairDataset
from lattice_head import CellLatticeHead


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--residual", action="store_true", default=True)
    ap.add_argument("--absolute", action="store_true", help="predict absolute params (not Δ)")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    residual = not args.absolute
    use_amp = bool(args.amp) and str(args.device).startswith("cuda")

    blob = torch.load(args.train, map_location="cpu", weights_only=False)
    y = torch.as_tensor(blob["y"], dtype=torch.float32)
    y_mean = float(y.mean())
    y_std = float(y.std()) or 1.0
    target = torch.as_tensor(blob["target_params"], dtype=torch.float32)
    p_mean = target.mean(0)
    p_std = target.std(0).clamp_min(1e-3)

    train_ds = LatticePairDataset(args.train, y_mean=y_mean, y_std=y_std)
    nw = max(int(args.num_workers), 0)
    loader_kw = dict(
        num_workers=nw,
        pin_memory=str(args.device).startswith("cuda"),
        persistent_workers=nw > 0,
    )
    if nw == 0:
        loader_kw.pop("persistent_workers", None)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, **loader_kw
    )
    val_loader = None
    if args.val and args.val.is_file():
        val_ds = LatticePairDataset(args.val, y_mean=y_mean, y_std=y_std)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, **loader_kw)

    device = torch.device(args.device)
    model = CellLatticeHead(hidden=args.hidden, residual=residual).to(device)
    model.p_mean.copy_(p_mean.to(device))
    model.p_std.copy_(p_std.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print(
        f"lattice pairs={len(train_ds)} residual={residual} amp={use_amp} bs={args.batch_size}",
        flush=True,
    )
    best = float("inf")
    bad = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        n = 0
        for batch in train_loader:
            yb = batch["y"].to(device, non_blocking=True)
            nb = batch["neigh_params"].to(device, non_blocking=True)
            tb = batch["target_params"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model.loss(yb, nb, tb)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr += float(loss.detach()) * yb.size(0)
            n += yb.size(0)
        tr /= max(n, 1)
        sched.step()
        monitor = tr
        if val_loader is not None:
            model.eval()
            s = 0.0
            nv = 0
            with torch.no_grad():
                for batch in val_loader:
                    yb = batch["y"].to(device, non_blocking=True)
                    nb = batch["neigh_params"].to(device, non_blocking=True)
                    tb = batch["target_params"].to(device, non_blocking=True)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        out = model.loss(yb, nb, tb)
                    s += float(out["loss"].detach()) * yb.size(0)
                    nv += yb.size(0)
            monitor = s / max(nv, 1)
            print(f"epoch {epoch:3d} train={tr:.4f} val={monitor:.4f}", flush=True)
        else:
            print(f"epoch {epoch:3d} train={tr:.4f}", flush=True)
        if monitor < best - 1e-6:
            best = monitor
            bad = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "residual": residual,
                    "y_bins": model.y_bins,
                    "mlp_hidden": args.hidden,
                    "hidden": args.hidden,
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "p_mean": p_mean.tolist(),
                    "p_std": p_std.tolist(),
                },
                args.out,
            )
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break
    print(json.dumps({"out": str(args.out), "best": best}, indent=2))


if __name__ == "__main__":
    main()
