#!/usr/bin/env python3
"""Stage B — Goal1 complete: I-JEPA + property head (+ optional CDVAE refine at eval).

Train is fast: no refine in the train loop; JEPA + F(z) only.
At end: report val_cos / val_jepa with and without refine_z — enough to conclude Goal1.

  python train_goal1.py --pairs ... --vocab clouds/vocab.json --out clouds/goal1.pt --amp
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
from staged_common import (  # noqa: E402
    DEFAULT_PRETRAIN,
    build_vocab_from_pairs,
    load_vocab,
    pretokenize_pairs,
    save_vocab,
)
from staged_models import Goal1JEPA  # noqa: E402


def run_epoch(model, loader, device, *, train: bool, opt, scaler, use_amp, args, global_step, total_steps):
    if train:
        model.train()
    else:
        model.eval()

    tot = {"loss": 0.0, "jepa": 0.0, "prop": 0.0, "cos": 0.0, "zh": 0.0, "zt": 0.0, "pmae": 0.0}
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for neigh, true, y, *_rest in loader:
            neigh = neigh.to(device, non_blocking=True)
            true = true.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            if train:
                opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                out = model.forward_loss(
                    neigh,
                    true,
                    y,
                    y_noise=args.y_noise if train else 0.0,
                    w_prop=args.w_prop,
                    refine_steps=0,  # never refine in epoch loop (speed)
                )
                loss = out["loss"]
            if not torch.isfinite(loss):
                continue
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                m = args.ema_start + (args.ema_end - args.ema_start) * (
                    global_step[0] / max(total_steps - 1, 1)
                )
                model.update_teacher(m)
                global_step[0] += 1

            bs = y.size(0)
            tot["loss"] += float(loss.detach()) * bs
            tot["jepa"] += float(out["loss_jepa"]) * bs
            tot["prop"] += float(out["loss_prop"]) * bs
            tot["cos"] += float(out["cos"]) * bs
            tot["zh"] += float(out["z_hat_norm"]) * bs
            tot["zt"] += float(out["z_t_norm"]) * bs
            tot["pmae"] += float(out["prop_mae"]) * bs
            n += bs
    if n == 0:
        return {k: float("nan") for k in tot}
    return {k: v / n for k, v in tot.items()}


def eval_with_refine(model, loader, device, use_amp, *, steps, lr, trust):
    """Val JEPA metrics ± CDVAE refine vs teacher LN target."""
    model.eval()
    s_cos = s_l1 = s_cos_r = s_l1_r = 0.0
    n = 0
    for neigh, true, y, *_rest in loader:
        neigh = neigh.to(device)
        true = true.to(device)
        y = y.to(device)
        with torch.no_grad(), autocast(enabled=use_amp):
            y_std = model.standardize_y(y)
            y_emb = model.y_cond(y_std)
            z_n = model.ctx.forward_tokens(neigh)
            z_t_raw = model.teacher.forward_tokens(true)
            z_t = torch.nn.functional.layer_norm(z_t_raw, (z_t_raw.size(-1),))
            z_hat = model.predictor(z_n, y_emb)
        if steps > 0:
            with torch.enable_grad():
                z_r = model.refine_z(z_n, y_std, steps=steps, lr=lr, trust=trust)
            with torch.no_grad(), autocast(enabled=use_amp):
                z_hat_r = model.predictor(z_r, y_emb)
        else:
            z_hat_r = z_hat
        bs = y.size(0)
        s_l1 += float(torch.nn.functional.smooth_l1_loss(z_hat.float(), z_t.float())) * bs
        s_cos += float(
            torch.nn.functional.cosine_similarity(z_hat.float(), z_t.float(), dim=-1).mean()
        ) * bs
        s_l1_r += float(torch.nn.functional.smooth_l1_loss(z_hat_r.float(), z_t.float())) * bs
        s_cos_r += float(
            torch.nn.functional.cosine_similarity(z_hat_r.float(), z_t.float(), dim=-1).mean()
        ) * bs
        n += bs
    n = max(n, 1)
    return {
        "val_jepa": s_l1 / n,
        "val_cos": s_cos / n,
        "val_jepa_refine": s_l1_r / n,
        "val_cos_refine": s_cos_r / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    # Fast-complete defaults
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-ctx", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=48)
    ap.add_argument("--ema-start", type=float, default=0.996)
    ap.add_argument("--ema-end", type=float, default=1.0)
    ap.add_argument("--y-noise", type=float, default=0.08)
    ap.add_argument("--w-prop", type=float, default=0.25)
    ap.add_argument("--pred-hidden", type=int, default=768)
    ap.add_argument("--pred-dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-delta-cos", type=float, default=0.002, help="early-stop on val_cos")
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0, help="subsample train rows (0=all)")
    ap.add_argument("--refine-steps", type=int, default=20, help="CDVAE refine at final eval")
    ap.add_argument("--refine-lr", type=float, default=0.05)
    ap.add_argument("--refine-trust", type=float, default=0.25)
    ap.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAIN)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--ema", type=float, default=None)
    args = ap.parse_args()
    if args.ema is not None:
        args.ema_start = args.ema
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")

    train_df = pd.read_csv(args.pairs)
    if args.max_train and args.max_train > 0:
        train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=0).reset_index(
            drop=True
        )
    if args.vocab and args.vocab.is_file():
        vocab = load_vocab(args.vocab)
        vocab.y_mean = float(train_df["y"].mean())
        vocab.y_std = float(train_df["y"].std()) or 1.0
    else:
        vocab = build_vocab_from_pairs(train_df, min_count=args.min_count)
        save_vocab(vocab, args.out.with_name("vocab.json"))

    pre = None if args.no_pretrained else (args.pretrained if args.pretrained.is_file() else None)
    device = torch.device(args.device)
    model = Goal1JEPA(
        vocab,
        max_length=args.max_length,
        ema=args.ema_start,
        pred_hidden=args.pred_hidden,
        pred_dropout=args.pred_dropout,
        pretrained=pre,
    ).to(device)

    train_ds = pretokenize_pairs(train_df, vocab, model.ctx.tokenizer, args.max_length)
    val_ds = None
    if args.val_pairs and args.val_pairs.is_file():
        val_ds = pretokenize_pairs(
            pd.read_csv(args.val_pairs), vocab, model.ctx.tokenizer, args.max_length
        )

    nw = args.num_workers if str(args.device).startswith("cuda") else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=use_amp,
        persistent_workers=nw > 0,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=nw,
            persistent_workers=nw > 0,
        )
        if val_ds is not None
        else None
    )

    opt = torch.optim.AdamW(
        model.param_groups(args.lr_ctx, args.lr, weight_decay=args.weight_decay)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)

    steps_per_epoch = max(len(train_loader), 1)
    total_steps = max(steps_per_epoch * args.epochs, 1)
    global_step = [0]

    print(
        f"GOAL1-COMPLETE pairs={len(train_ds)} amp={use_amp} "
        f"lr_pred={args.lr} lr_ctx={args.lr_ctx} w_prop={args.w_prop} "
        f"ema={args.ema_start}→{args.ema_end} y_noise={args.y_noise} "
        f"epochs={args.epochs} bs={args.batch_size}",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)

    best_cos = -1.0
    best_jepa = float("inf")
    bad = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(
            model,
            train_loader,
            device,
            train=True,
            opt=opt,
            scaler=scaler,
            use_amp=use_amp,
            args=args,
            global_step=global_step,
            total_steps=total_steps,
        )
        sched.step()

        if val_loader is not None:
            va = run_epoch(
                model,
                val_loader,
                device,
                train=False,
                opt=opt,
                scaler=scaler,
                use_amp=use_amp,
                args=args,
                global_step=global_step,
                total_steps=total_steps,
            )
        else:
            va = tr

        row = {
            "epoch": epoch,
            "train_loss": tr["loss"],
            "train_jepa": tr["jepa"],
            "train_cos": tr["cos"],
            "train_prop_mae": tr["pmae"],
            "val_loss": va["loss"],
            "val_jepa": va["jepa"],
            "val_cos": va["cos"],
            "val_prop_mae": va["pmae"],
            "ema": model.ema,
            "sec": time.time() - t0,
        }
        history.append(row)
        print(
            f"epoch {epoch:3d} train_jepa={tr['jepa']:.4f} val_jepa={va['jepa']:.4f} "
            f"train_cos={tr['cos']:.3f} val_cos={va['cos']:.3f} "
            f"prop_mae={va['pmae']:.3f} |ẑ|={va['zh']:.1f} |z*|={va['zt']:.1f} "
            f"ema={model.ema:.5f} ({row['sec']:.1f}s)",
            flush=True,
        )

        # conclude Goal1 on val cosine (primary) + jepa (tie-break)
        improved = (va["cos"] > best_cos + args.min_delta_cos) or (
            abs(va["cos"] - best_cos) <= args.min_delta_cos and va["jepa"] < best_jepa - 1e-5
        )
        if improved:
            best_cos = float(va["cos"])
            best_jepa = float(va["jepa"])
            bad = 0
            torch.save(model.bundle(), args.out)
            print(
                f"  saved {args.out} val_cos={best_cos:.3f} val_jepa={best_jepa:.4f}",
                flush=True,
            )
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    # reload best for refine eval
    if args.out.is_file():
        model = Goal1JEPA.load(args.out, map_location=device).to(device)

    refine_metrics = {}
    if val_loader is not None and args.refine_steps > 0:
        print(
            f"final refine eval steps={args.refine_steps} lr={args.refine_lr} trust={args.refine_trust}",
            flush=True,
        )
        refine_metrics = eval_with_refine(
            model,
            val_loader,
            device,
            use_amp,
            steps=args.refine_steps,
            lr=args.refine_lr,
            trust=args.refine_trust,
        )
        print(
            f"  no_refine  val_jepa={refine_metrics['val_jepa']:.4f} val_cos={refine_metrics['val_cos']:.3f}\n"
            f"  +refine    val_jepa={refine_metrics['val_jepa_refine']:.4f} "
            f"val_cos={refine_metrics['val_cos_refine']:.3f}",
            flush=True,
        )

    # Goal1 verdict: cos tracks, refine does not collapse
    val_cos = refine_metrics.get("val_cos", best_cos)
    val_cos_r = refine_metrics.get("val_cos_refine", val_cos)
    gap = abs(
        (history[-1]["train_cos"] if history else 0.0) - float(val_cos)
    )
    pass_cos = float(val_cos) >= 0.35
    pass_gap = gap <= 0.25
    pass_refine = float(val_cos_r) + 1e-6 >= float(val_cos) - 0.05
    verdict = "PASS" if (pass_cos and pass_gap) else "FAIL"
    if pass_cos and pass_gap and not pass_refine:
        verdict = "PASS_WEAK_REFINE"

    summary = {
        "out": str(args.out),
        "verdict": verdict,
        "best_val_cos": best_cos,
        "best_val_jepa": best_jepa,
        "train_val_cos_gap": gap,
        "refine": refine_metrics,
        "criteria": {
            "val_cos>=0.35": pass_cos,
            "train_val_cos_gap<=0.25": pass_gap,
            "refine_not_hurt": pass_refine,
        },
        "hparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lr_ctx": args.lr_ctx,
            "w_prop": args.w_prop,
            "y_noise": args.y_noise,
            "ema_start": args.ema_start,
            "ema_end": args.ema_end,
            "refine_steps": args.refine_steps,
        },
        "history": history,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2),
        flush=True,
    )
    print(f"GOAL1 VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
