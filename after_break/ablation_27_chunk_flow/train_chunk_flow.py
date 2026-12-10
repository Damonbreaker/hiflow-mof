#!/usr/bin/env python3
"""Train ChunkFlow (local CrystalFlow-style CFM on SBU chunks).

  python train_chunk_flow.py \\
    --train clouds/chunks_train_h2o.pt --val clouds/chunks_val_h2o.pt \\
    --out checkpoints/chunk_flow_h2o.pt --epochs 200 --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ChunkDataset, collate_chunks  # noqa: E402
from local_flow import ChunkFlow, FlowConfig  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=1.0)
    ap.add_argument("--cond-dim", type=int, default=1)
    ap.add_argument("--freeze-frac", type=float, default=0.0)
    ap.add_argument("--patience", type=int, default=40)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train_meta = torch.load(args.train, map_location="cpu", weights_only=False).get("meta", {})
    y_mean = float(train_meta.get("y_mean", 0.0))
    y_std = float(train_meta.get("y_std", 1.0)) or 1.0

    train_ds = ChunkDataset(
        args.train, y_mean=y_mean, y_std=y_std, freeze_frac=args.freeze_frac
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_chunks,
        drop_last=len(train_ds) > args.batch_size,
    )
    val_loader = None
    if args.val and args.val.is_file():
        val_ds = ChunkDataset(
            args.val, y_mean=y_mean, y_std=y_std, freeze_frac=args.freeze_frac
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_chunks,
        )

    cfg = FlowConfig(
        hidden=args.hidden,
        layers=args.layers,
        sigma=args.sigma,
        lr=args.lr,
        cond_dim=args.cond_dim,
    )
    device = torch.device(args.device)
    model = ChunkFlow(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=cfg.weight_decay)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    bad = 0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        for batch in train_loader:
            batch = {
                k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
            }
            out = model.forward_loss(batch)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tr_loss += float(out["loss"].item()) * batch["num_atoms"].size(0)
            n_tr += int(batch["num_atoms"].size(0))
        tr_loss /= max(n_tr, 1)

        va_loss = None
        if val_loader is not None:
            model.eval()
            s = 0.0
            n = 0
            with torch.no_grad():
                for batch in val_loader:
                    batch = {
                        k: (v.to(device) if torch.is_tensor(v) else v)
                        for k, v in batch.items()
                    }
                    out = model.forward_loss(batch)
                    s += float(out["loss"].item()) * batch["num_atoms"].size(0)
                    n += int(batch["num_atoms"].size(0))
            va_loss = s / max(n, 1)
            monitor = va_loss
        else:
            monitor = tr_loss

        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss})
        print(
            f"epoch {epoch:4d}  train={tr_loss:.5f}"
            + (f"  val={va_loss:.5f}" if va_loss is not None else "")
            + f"  best={best:.5f}"
        )

        if monitor < best - 1e-5:
            best = monitor
            bad = 0
            torch.save(
                {
                    **model.state_dict_bundle(),
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "epoch": epoch,
                    "best": best,
                    "train_meta": train_meta,
                },
                args.out,
            )
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at epoch {epoch}")
                break

    summary = {
        "out": str(args.out),
        "best": best,
        "epochs_ran": len(history),
        "seconds": time.time() - t0,
        "n_train_chunks": len(train_ds),
        "y_mean": y_mean,
        "y_std": y_std,
        "cfg": cfg.__dict__,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    (args.out.parent / (args.out.stem + "_history.json")).write_text(
        json.dumps(history, indent=2)
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
