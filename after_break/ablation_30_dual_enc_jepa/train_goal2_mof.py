#!/usr/bin/env python3
"""Finetune Goal2 AR decoder on LN(Moformer) z — same space as Goal1 teacher / ẑ.

Warm-start from goal2_ar.pt + frozen Goal1 teacher:

  z = LN(Goal1.teacher(Moformer(true)))
  L = CE(CondGPT(z), recipe_tokens)

  python train_goal2_mof.py --goal1 .../goal1.pt --goal2 .../goal2.pt \\
    --pairs ... --val-pairs ... --out .../goal2_mof.pt --amp
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A29))

from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from staged_models import Goal1JEPA, Goal2AR  # noqa: E402


def build_ds(df: pd.DataFrame, g1: Goal1JEPA, g2: Goal2AR) -> TensorDataset:
    mof_tok = g1.ctx.tokenizer
    L = g1.ctx.max_length
    rtok = g2.recipe_tok
    R = rtok.max_length
    # unique true recipes
    sub = df[["true_metal", "true_linker", "true_topo"]].drop_duplicates().reset_index(drop=True)
    n = len(sub)
    mof = torch.empty((n, L), dtype=torch.long)
    recipe = torch.empty((n, R), dtype=torch.long)
    cache: dict[str, tuple[list[int], list[int]]] = {}
    tm = sub["true_metal"].astype(str).tolist()
    tl = sub["true_linker"].astype(str).tolist()
    tt = sub["true_topo"].astype(str).tolist()
    for i in range(n):
        key = f"{tm[i]}|{tl[i]}|{tt[i]}"
        if key not in cache:
            s = recipe_to_moformer_mofid(tm[i], tl[i], tt[i])
            mid = mof_tok.encode(s, max_length=L, truncation=True, padding="max_length")
            rid = rtok.encode_recipe(tm[i], tl[i], tt[i])
            cache[key] = (mid, rid)
        mid, rid = cache[key]
        mof[i] = torch.tensor(mid, dtype=torch.long)
        recipe[i] = torch.tensor(rid, dtype=torch.long)
        if (i + 1) % 20000 == 0:
            print(f"  tokenized {i+1}/{n}", flush=True)
    print(f"  goal2-mof unique n={n} cache={len(cache)}", flush=True)
    return TensorDataset(mof, recipe)


@torch.no_grad()
def eval_exact(g1, g2, loader, device, use_amp):
    g2.eval()
    g1.eval()
    rtok = g2.recipe_tok
    n_str = n_m = n_l = n_t = 0
    n = 0
    for mof, recipe in loader:
        mof = mof.to(device)
        with autocast(enabled=use_amp):
            z = g1.teacher.forward_tokens(mof)
            z = F.layer_norm(z, (z.size(-1),))
            preds = g2.predict_from_z(z)
        for i, p in enumerate(preds):
            gt = rtok.decode_ids(recipe[i].tolist())
            gm, gl, gtopo = rtok.parse_decoded(gt)
            n_str += float(p["mofid"] == gt)
            n_m += float(p["metal_key"] == gm)
            n_l += float(p["linker_set"] == gl)
            n_t += float(p["topology"] == gtopo)
        n += mof.size(0)
    n = max(n, 1)
    return {
        "exact_str": n_str / n,
        "exact_metal": n_m / n,
        "exact_linker": n_l / n,
        "exact_topo": n_t / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal1", type=Path, required=True, help="frozen Moformer teacher source")
    ap.add_argument("--goal2", type=Path, required=True, help="warm-start AR decoder")
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")
    if use_amp:
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    g1 = Goal1JEPA.load(args.goal1, map_location="cpu").to(device)
    g2 = Goal2AR.load(args.goal2, map_location="cpu").to(device)
    for p in g1.parameters():
        p.requires_grad_(False)
    g1.eval()
    # only train decoder (Moformer space); keep recipe enc frozen/unused
    for p in g2.enc.parameters():
        p.requires_grad_(False)

    train_df = pd.read_csv(args.pairs)
    if args.max_train and args.max_train > 0:
        train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=0).reset_index(
            drop=True
        )
    train_ds = build_ds(train_df, g1, g2)
    val_ds = None
    if args.val_pairs and args.val_pairs.is_file():
        val_ds = build_ds(pd.read_csv(args.val_pairs), g1, g2)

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
            batch_size=min(args.batch_size * 2, 256),
            shuffle=False,
            num_workers=nw,
            persistent_workers=nw > 0,
        )
        if val_ds is not None
        else None
    )

    opt = torch.optim.AdamW(
        [p for p in g2.dec.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=0.01,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)

    print(
        f"GOAL2-MOF n={len(train_ds)} amp={use_amp} lr={args.lr} "
        f"warm_from={args.goal2.name} teacher={args.goal1.name}",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    bad = 0
    history: list[dict] = []
    stepped = False

    for epoch in range(1, args.epochs + 1):
        g2.train()
        g2.enc.eval()
        g1.eval()
        tr = tr_acc = 0.0
        n = 0
        t0 = time.time()
        for mof, recipe in train_loader:
            mof = mof.to(device, non_blocking=True)
            recipe = recipe.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                with autocast(enabled=use_amp):
                    z = g1.teacher.forward_tokens(mof)
                    z = F.layer_norm(z.float(), (z.size(-1),))
            with autocast(enabled=use_amp):
                out = g2.forward_loss_from_z(z, recipe)
                loss = out["loss"]
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(g2.dec.parameters(), 1.0)
            scale0 = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if (not use_amp) or scaler.get_scale() >= scale0:
                stepped = True
            bs = mof.size(0)
            tr += float(loss.detach()) * bs
            tr_acc += float(out["token_acc"]) * bs
            n += bs
        tr /= max(n, 1)
        tr_acc /= max(n, 1)
        if stepped:
            sched.step()

        metrics = {"exact_str": 0.0, "exact_metal": 0.0, "exact_linker": 0.0, "exact_topo": 0.0}
        if val_loader is not None:
            metrics = eval_exact(g1, g2, val_loader, device, use_amp)
        row = {
            "epoch": epoch,
            "train_loss": tr,
            "token_acc": tr_acc,
            **metrics,
            "sec": time.time() - t0,
        }
        history.append(row)
        print(
            f"epoch {epoch:3d} loss={tr:.4f} tok_acc={tr_acc:.3f} "
            f"exact_str={metrics['exact_str']:.3f} "
            f"m/l/t={metrics['exact_metal']:.2f}/{metrics['exact_linker']:.2f}/{metrics['exact_topo']:.2f} "
            f"({row['sec']:.1f}s)",
            flush=True,
        )
        score = float(metrics["exact_str"])
        if score > best + 1e-5:
            best = score
            bad = 0
            g2.cond_space = "mof"
            torch.save(g2.bundle(cond_space="mof"), args.out)
            print(f"  saved {args.out} exact_str={best:.4f}", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    verdict = "PASS" if best >= 0.50 else ("PASS_WEAK" if best >= 0.15 else "FAIL")
    summary = {
        "out": str(args.out),
        "variant": "goal2_mof_cond",
        "verdict": verdict,
        "best_exact_str": best,
        "goal1": str(args.goal1),
        "goal2_init": str(args.goal2),
        "history": history,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)
    print(f"GOAL2-MOF VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
