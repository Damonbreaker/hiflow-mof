#!/usr/bin/env python3
"""Stage C — Combined: ẑ(Goal1) → bridge → Goal2 heads (init Goal2, TRAINABLE).

Goal1 frozen by default (stable ẑ). Goal2 decode(+enc) + bridge train so heads
adapt from true-z distribution to predicted-ẑ.

  python train_finetune_inv.py \\
    --goal1 clouds/goal1.pt --goal2 clouds/goal2.pt \\
    --pairs ... --val-pairs ... --out clouds/combined.pt --amp
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from staged_common import class_weights, pretokenize_pairs  # noqa: E402
from staged_models import CombinedInverse, Goal1JEPA, Goal2Decoder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal1", type=Path, required=True)
    ap.add_argument("--goal2", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-goal1", type=float, default=1e-5, help="only if --unfreeze-goal1")
    ap.add_argument("--w-inv", type=float, default=1.0)
    ap.add_argument("--w-keep", type=float, default=0.35)
    ap.add_argument("--w-align", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--freeze-goal1", action="store_true", default=True)
    ap.add_argument("--unfreeze-goal1", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    freeze_g1 = not args.unfreeze_goal1
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")

    device = torch.device(args.device)
    g1 = Goal1JEPA.load(args.goal1, map_location=device)
    g2 = Goal2Decoder.load(args.goal2, map_location=device)
    # vocab must match — prefer goal2
    assert g1.vocab.n_linker == g2.vocab.n_linker, "vocab mismatch goal1/goal2 — rebuild with shared vocab"
    g1.vocab = g2.vocab
    model = CombinedInverse(g1, g2, freeze_goal1=freeze_g1).to(device)

    train_df = pd.read_csv(args.pairs)
    metal_ids = [g2.vocab.encode_field(g2.vocab.metal, str(x)) for x in train_df["true_metal"]]
    linker_ids = [g2.vocab.encode_field(g2.vocab.linker, str(x)) for x in train_df["true_linker"]]
    topo_ids = [g2.vocab.encode_field(g2.vocab.topo, str(x)) for x in train_df["true_topo"]]
    w_m = class_weights(metal_ids, g2.vocab.n_metal).to(device)
    w_l = class_weights(linker_ids, g2.vocab.n_linker, max_w=80.0).to(device)
    w_t = class_weights(topo_ids, g2.vocab.n_topo).to(device)

    tok = g1.ctx.tokenizer
    L = g1.ctx.max_length
    train_ds = pretokenize_pairs(train_df, g2.vocab, tok, L)
    val_ds = None
    if args.val_pairs and args.val_pairs.is_file():
        val_ds = pretokenize_pairs(pd.read_csv(args.val_pairs), g2.vocab, tok, L)

    nw = args.num_workers if str(args.device).startswith("cuda") else 0
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=nw, pin_memory=use_amp
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=nw)
        if val_ds is not None
        else None
    )

    if freeze_g1:
        opt = torch.optim.AdamW(model.trainable_params(), lr=args.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(
            [
                {"params": list(model.bridge.parameters()) + list(model.goal2.parameters()), "lr": args.lr},
                {
                    "params": [p for p in model.goal1.parameters() if p.requires_grad],
                    "lr": args.lr_goal1,
                },
            ],
            weight_decay=1e-4,
        )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)

    print(
        f"FINETUNE freeze_goal1={freeze_g1} pairs={len(train_ds)} "
        f"w_inv={args.w_inv} w_keep={args.w_keep} w_align={args.w_align}",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    bad = 0
    vocab = g2.vocab

    for epoch in range(1, args.epochs + 1):
        model.train()
        if freeze_g1:
            model.goal1.eval()
        tr = 0.0
        n = 0
        t0 = time.time()
        for neigh, true, y, mt, lt, tt in train_loader:
            neigh = neigh.to(device, non_blocking=True)
            true = true.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mt = mt.to(device, non_blocking=True)
            lt = lt.to(device, non_blocking=True)
            tt = tt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                out = model.forward_loss(
                    neigh,
                    true,
                    y,
                    mt,
                    lt,
                    tt,
                    w_m,
                    w_l,
                    w_t,
                    w_inv=args.w_inv,
                    w_keep=args.w_keep,
                    w_align=args.w_align,
                )
                loss = out["loss"]
            if not torch.isfinite(loss):
                print(f"  skip nan epoch {epoch}", flush=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.trainable_params(), 1.0)
            scaler.step(opt)
            scaler.update()
            tr += float(loss.detach()) * y.size(0)
            n += y.size(0)
        tr /= max(n, 1)
        sched.step()

        exact_inv = 0.0
        nv = 0
        if val_loader is not None:
            model.eval()
            with torch.no_grad():
                for neigh, true, y, mt, lt, tt in val_loader:
                    neigh = neigh.to(device)
                    y = y.to(device)
                    mt, lt, tt = mt.to(device), lt.to(device), tt.to(device)
                    preds = model.predict_recipe(neigh, y)
                    for i, p in enumerate(preds):
                        ok = (
                            p["metal_key"] == vocab.decode_field(vocab.metal, int(mt[i]))
                            and p["linker_set"] == vocab.decode_field(vocab.linker, int(lt[i]))
                            and p["topology"] == vocab.decode_field(vocab.topo, int(tt[i]))
                        )
                        exact_inv += float(ok)
                    nv += y.size(0)
            exact_inv /= max(nv, 1)
            print(
                f"epoch {epoch:3d} loss={tr:.4f} exact_inv={exact_inv:.3f} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            improved = exact_inv > best + 1e-5
            if improved:
                best = exact_inv
        else:
            print(f"epoch {epoch:3d} loss={tr:.4f} ({time.time()-t0:.1f}s)", flush=True)
            improved = True

        if improved:
            bad = 0
            torch.save(model.bundle(), args.out)
            print(f"  saved {args.out} exact_inv={best:.4f}", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    summary = {"out": str(args.out), "best_exact_inv": best, "freeze_goal1": freeze_g1}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
