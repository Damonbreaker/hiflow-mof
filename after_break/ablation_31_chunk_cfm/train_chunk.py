#!/usr/bin/env python3
"""Train chunk CFM (CrystalFlow minus lattice; neighbour-start; coords+types).

Property-conditional by default (cond_dim=1), like CrystalFlow.

  python train_chunk.py \\
    --train ../ablation_27_chunk_flow/clouds/chunks_train_*.pt \\
    --out clouds/chunk_cfm.pt --train-start neighbour --amp --num-workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from chunk_flow import ChunkFlow, FlowConfig  # noqa: E402
from dataset_cfm import NeighbourStartChunkDataset, collate_cfm  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--start-noise", type=float, default=0.5)
    ap.add_argument("--train-start", choices=["noise", "neighbour"], default="neighbour")
    ap.add_argument("--predict-types", action="store_true", default=True)
    ap.add_argument("--no-predict-types", action="store_true")
    ap.add_argument("--type-loss-weight", type=float, default=0.5)
    ap.add_argument(
        "--cond-dim",
        type=int,
        default=1,
        help="property conditioning dim (1=CrystalFlow-style y; 0=unconditional)",
    )
    ap.add_argument("--freeze-frac", type=float, default=0.2)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="CUDA autocast + GradScaler")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prop", type=str, default="", help="property tag stored in ckpt (e.g. co2_wc_mean)")
    args = ap.parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "FATAL train_chunk.py: --device cuda but CUDA is unavailable (run on a PBS GPU node, not login02)"
        )
    predict_types = args.predict_types and not args.no_predict_types
    use_amp = bool(args.amp) and str(args.device).startswith("cuda")

    torch.manual_seed(args.seed)
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    meta = torch.load(args.train, map_location="cpu", weights_only=False).get("meta", {})
    y_mean = float(meta.get("y_mean", 0.0))
    y_std = float(meta.get("y_std", 1.0)) or 1.0

    train_ds = NeighbourStartChunkDataset(
        args.train,
        y_mean=y_mean,
        y_std=y_std,
        freeze_frac=args.freeze_frac,
        start_noise=args.start_noise,
    )
    nw = max(int(args.num_workers), 0)
    loader_kw = dict(
        num_workers=nw,
        pin_memory=use_amp or str(args.device).startswith("cuda"),
        persistent_workers=nw > 0,
        prefetch_factor=2 if nw > 0 else None,
    )
    if nw == 0:
        loader_kw.pop("persistent_workers", None)
        loader_kw.pop("prefetch_factor", None)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_cfm,
        drop_last=len(train_ds) > args.batch_size,
        **loader_kw,
    )
    val_loader = None
    if args.val and args.val.is_file():
        val_ds = NeighbourStartChunkDataset(
            args.val,
            y_mean=y_mean,
            y_std=y_std,
            freeze_frac=args.freeze_frac,
            start_noise=args.start_noise,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate_cfm,
            **loader_kw,
        )

    cfg = FlowConfig(
        hidden=args.hidden,
        layers=args.layers,
        sigma=args.sigma,
        lr=args.lr,
        predict_types=predict_types,
        type_loss_weight=args.type_loss_weight,
        train_start=args.train_start,
        cond_dim=int(args.cond_dim),
    )
    device = torch.device(args.device)
    model = ChunkFlow(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    print(
        f"chunks={len(train_ds)} train_start={args.train_start} "
        f"types={predict_types} cond_dim={args.cond_dim} amp={use_amp} "
        f"bs={args.batch_size} workers={nw} (NO lattice in chunk net)",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    bad = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        n = 0
        t0 = time.time()
        for batch in train_loader:
            batch = {
                k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                for k, v in batch.items()
            }
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                out = model.forward_loss(batch)
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            tr += float(loss.detach()) * batch["num_atoms"].size(0)
            n += batch["num_atoms"].size(0)
        tr /= max(n, 1)
        sched.step()
        metrics = {"epoch": epoch, "train_loss": tr, "sec": time.time() - t0}
        monitor = tr
        if val_loader is not None:
            model.eval()
            s = 0.0
            nv = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {
                        k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                        for k, v in batch.items()
                    }
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        out = model.forward_loss(batch)
                    s += float(out["loss"].detach()) * batch["num_atoms"].size(0)
                    nv += batch["num_atoms"].size(0)
            monitor = s / max(nv, 1)
            metrics["val_loss"] = monitor
            print(
                f"epoch {epoch:3d} train={tr:.4f} val={monitor:.4f} ({metrics['sec']:.1f}s)",
                flush=True,
            )
        else:
            print(f"epoch {epoch:3d} train={tr:.4f} ({metrics['sec']:.1f}s)", flush=True)
        history.append(metrics)
        if monitor < best - 1e-5:
            best = monitor
            bad = 0
            blob = model.state_dict_bundle()
            blob["y_mean"] = y_mean
            blob["y_std"] = y_std
            blob["prop"] = str(args.prop)
            blob["train_cache"] = str(args.train)
            blob["note"] = "chunk CFM: coords+types only; lattice excluded; property-cond"
            torch.save(blob, args.out)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    summary = {
        "out": str(args.out),
        "best": best,
        "train_start": args.train_start,
        "cond_dim": args.cond_dim,
        "amp": use_amp,
        "batch_size": args.batch_size,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
