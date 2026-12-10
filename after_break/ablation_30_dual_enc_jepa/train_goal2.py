#!/usr/bin/env python3
"""Stage A — Goal2 AR (MOFGPT-style): z → LEMO MOFid string (metal;;linker;;topo).

  python train_goal2.py --pairs ... --val-pairs ... --out clouds/goal2.pt --amp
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
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A29))
from staged_common import (  # noqa: E402
    RecipeTokenizer,
    build_vocab_from_pairs,
    save_vocab,
)
from staged_models import Goal2AR  # noqa: E402


def pretokenize_recipes(df: pd.DataFrame, vocab, rtok: RecipeTokenizer) -> TensorDataset:
    sub = df[["true_metal", "true_linker", "true_topo"]].drop_duplicates()
    n = len(sub)
    L = rtok.max_length
    true = torch.empty((n, L), dtype=torch.long)
    metal = torch.empty(n, dtype=torch.long)
    linker = torch.empty(n, dtype=torch.long)
    topo = torch.empty(n, dtype=torch.long)
    tm = sub["true_metal"].astype(str).tolist()
    tl = sub["true_linker"].astype(str).tolist()
    tt = sub["true_topo"].astype(str).tolist()
    for i in range(n):
        true[i] = torch.tensor(rtok.encode_recipe(tm[i], tl[i], tt[i]), dtype=torch.long)
        metal[i] = vocab.encode_field(vocab.metal, tm[i])
        linker[i] = vocab.encode_field(vocab.linker, tl[i])
        topo[i] = vocab.encode_field(vocab.topo, tt[i])
    print(f"  goal2-ar unique recipes n={n} rtok_v={rtok.vocab_size}", flush=True)
    return TensorDataset(true, metal, linker, topo)


def eval_exact(model, loader, device, use_amp, vocab, rtok):
    model.eval()
    n_str = n_rec = n_m = n_l = n_t = 0
    n = 0
    with torch.no_grad():
        for true, mt, lt, tt in loader:
            true = true.to(device)
            with autocast(enabled=use_amp):
                preds = model.predict(true)
            for i, p in enumerate(preds):
                gt_m = vocab.decode_field(vocab.metal, int(mt[i]))
                gt_l = vocab.decode_field(vocab.linker, int(lt[i]))
                gt_t = vocab.decode_field(vocab.topo, int(tt[i]))
                gt_s = rtok.recipe_string(gt_m, gt_l, gt_t)
                n_str += float(p["mofid"] == gt_s)
                n_m += float(p["metal_key"] == gt_m)
                n_l += float(p["linker_set"] == gt_l)
                n_t += float(p["topology"] == gt_t)
                n_rec += float(
                    p["metal_key"] == gt_m and p["linker_set"] == gt_l and p["topology"] == gt_t
                )
            n += true.size(0)
    n = max(n, 1)
    return {
        "exact_str": n_str / n,
        "exact_recipe": n_rec / n,
        "exact_metal": n_m / n,
        "exact_linker": n_l / n,
        "exact_topo": n_t / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vocab-out", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-enc", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-length", type=int, default=32)
    ap.add_argument("--nlayers-enc", type=int, default=3)
    ap.add_argument("--nlayers-dec", type=int, default=4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--freeze-enc", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    # compat no-ops
    ap.add_argument("--pretrained", type=Path, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    args = ap.parse_args()
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    train_df = pd.read_csv(args.pairs)
    vocab = build_vocab_from_pairs(train_df, min_count=args.min_count)
    vocab_path = args.vocab_out or args.out.with_name("vocab.json")
    save_vocab(vocab, vocab_path)

    # recipe tokenizer from train (+val metals/linkers/topos so val isn't all UNK)
    frames = [train_df]
    if args.val_pairs and args.val_pairs.is_file():
        frames.append(pd.read_csv(args.val_pairs))
    all_df = pd.concat(frames, ignore_index=True)
    rtok = RecipeTokenizer.build_from_recipes(
        all_df["true_metal"].astype(str).tolist() + all_df.get("neigh_metal", pd.Series(dtype=str)).astype(str).tolist(),
        all_df["true_linker"].astype(str).tolist() + all_df.get("neigh_linker", pd.Series(dtype=str)).astype(str).tolist(),
        all_df["true_topo"].astype(str).tolist() + all_df.get("neigh_topo", pd.Series(dtype=str)).astype(str).tolist(),
        max_length=args.max_length,
    )
    # ensure "none" exists
    if "none" not in rtok.token_to_id:
        toks = [rtok.id_to_token[i] for i in range(rtok.vocab_size)] + ["none"]
        rtok = RecipeTokenizer(toks, max_length=args.max_length)

    device = torch.device(args.device)
    model = Goal2AR(
        vocab,
        rtok,
        max_length=args.max_length,
        nlayers_enc=args.nlayers_enc,
        nlayers_dec=args.nlayers_dec,
        freeze_enc=args.freeze_enc,
    ).to(device)

    train_ds = pretokenize_recipes(train_df, vocab, rtok)
    val_ds = None
    if args.val_pairs and args.val_pairs.is_file():
        val_ds = pretokenize_recipes(pd.read_csv(args.val_pairs), vocab, rtok)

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
            batch_size=min(args.batch_size * 2, 512),
            shuffle=False,
            num_workers=nw,
            persistent_workers=nw > 0,
        )
        if val_ds is not None
        else None
    )

    opt = torch.optim.AdamW(
        model.param_groups(args.lr_enc, args.lr, weight_decay=args.weight_decay)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)

    print(
        f"GOAL2-AR recipes={len(train_ds)} amp={use_amp} freeze_enc={args.freeze_enc} "
        f"lr_dec={args.lr} lr_enc={args.lr_enc} bs={args.batch_size} "
        f"rtok={rtok.vocab_size} enc/dec={args.nlayers_enc}/{args.nlayers_dec}",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    bad = 0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = tr_acc = 0.0
        n = 0
        t0 = time.time()
        for true, mt, lt, tt in train_loader:
            true = true.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                out = model.forward_loss(true)
                loss = out["loss"]
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            bs = true.size(0)
            tr += float(loss.detach()) * bs
            tr_acc += float(out["token_acc"]) * bs
            n += bs
        tr /= max(n, 1)
        tr_acc /= max(n, 1)
        sched.step()

        metrics = {
            "exact_str": 0.0,
            "exact_recipe": 0.0,
            "exact_metal": 0.0,
            "exact_linker": 0.0,
            "exact_topo": 0.0,
        }
        if val_loader is not None:
            metrics = eval_exact(model, val_loader, device, use_amp, vocab, rtok)

        row = {
            "epoch": epoch,
            "train_ce": tr,
            "train_token_acc": tr_acc,
            **metrics,
            "sec": time.time() - t0,
        }
        history.append(row)
        print(
            f"epoch {epoch:3d} train_ce={tr:.4f} tok_acc={tr_acc:.3f} "
            f"exact_str={metrics['exact_str']:.3f} exact_recipe={metrics['exact_recipe']:.3f} "
            f"m/l/t={metrics['exact_metal']:.2f}/{metrics['exact_linker']:.2f}/{metrics['exact_topo']:.2f} "
            f"({row['sec']:.1f}s)",
            flush=True,
        )

        score = float(metrics["exact_str"])
        if score > best + 1e-5:
            best = score
            bad = 0
            torch.save(model.bundle(), args.out)
            print(f"  saved {args.out} exact_str={best:.4f}", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    verdict = "PASS" if best >= 0.80 else ("PASS_WEAK" if best >= 0.50 else "FAIL")
    summary = {
        "out": str(args.out),
        "variant": "goal2_ar_mofgpt_recipe",
        "verdict": verdict,
        "best_exact_str": best,
        "vocab": str(vocab_path),
        "recipe_tok_size": rtok.vocab_size,
        "history": history,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)
    print(f"GOAL2 VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
