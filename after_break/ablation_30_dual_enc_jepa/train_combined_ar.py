#!/usr/bin/env python3
"""Stage C — Bridge Goal1 JEPA + Goal2 AR:

  neigh + y → Goal1 → ẑ → Bridge → Goal2 CondGPT → metal;;linker;;topo

Init from trained goal1.pt + goal2_ar.pt. Goal1 frozen by default; train bridge + AR decoder.

  python train_combined_ar.py --goal1 .../goal1.pt --goal2 .../goal2.pt \\
    --pairs ... --val-pairs ... --out .../combined_ar.pt --amp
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

from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from staged_models import CombinedInverseAR, Goal2AR, load_goal1  # noqa: E402


def build_pair_recipe_ds(df: pd.DataFrame, model: CombinedInverseAR) -> TensorDataset:
    """neigh/true tokens (recipe or Moformer) + y + recipe AR tokens."""
    recipe_aligned = bool(getattr(model, "recipe_aligned", False))
    rtok = model.recipe_tok
    R = rtok.max_length
    if recipe_aligned:
        L = rtok.max_length
    else:
        g1_tok = model.goal1.ctx.tokenizer
        L = model.goal1.ctx.max_length
    n = len(df)
    neigh = torch.empty((n, L), dtype=torch.long)
    true = torch.empty((n, L), dtype=torch.long)
    y = torch.empty(n, dtype=torch.float32)
    recipe = torch.empty((n, R), dtype=torch.long)
    cache_m: dict[str, list[int]] = {}
    cache_r: dict[str, list[int]] = {}

    def enc_ids(m, l, t):
        key = f"{m}|{l}|{t}"
        if key not in cache_m:
            if recipe_aligned:
                cache_m[key] = rtok.encode_recipe(m, l, t)
            else:
                s = recipe_to_moformer_mofid(m, l, t)
                cache_m[key] = g1_tok.encode(s, max_length=L, truncation=True, padding="max_length")
        return cache_m[key]

    def rec_ids(m, l, t):
        key = f"{m}|{l}|{t}"
        if key not in cache_r:
            cache_r[key] = rtok.encode_recipe(m, l, t)
        return cache_r[key]

    nm = df["neigh_metal"].astype(str).tolist()
    nl = df["neigh_linker"].astype(str).tolist()
    nt = df["neigh_topo"].astype(str).tolist()
    tm = df["true_metal"].astype(str).tolist()
    tl = df["true_linker"].astype(str).tolist()
    tt = df["true_topo"].astype(str).tolist()
    ys = df["y"].astype(float).tolist()
    for i in range(n):
        neigh[i] = torch.tensor(enc_ids(nm[i], nl[i], nt[i]), dtype=torch.long)
        true[i] = torch.tensor(enc_ids(tm[i], tl[i], tt[i]), dtype=torch.long)
        recipe[i] = torch.tensor(rec_ids(tm[i], tl[i], tt[i]), dtype=torch.long)
        y[i] = ys[i]
        if (i + 1) % 50000 == 0:
            print(f"  tokenized {i+1}/{n}", flush=True)
    print(
        f"  combined-ar n={n} aligned={recipe_aligned} enc_cache={len(cache_m)} "
        f"recipe_cache={len(cache_r)}",
        flush=True,
    )
    return TensorDataset(neigh, true, y, recipe)


@torch.no_grad()
def eval_exact(model, loader, device, use_amp):
    model.eval()
    n_str = n_m = n_l = n_t = 0
    n = 0
    rtok = model.recipe_tok
    for neigh, true, y, recipe in loader:
        neigh = neigh.to(device)
        y = y.to(device)
        with autocast(enabled=use_amp):
            preds = model.predict_recipe(neigh, y)
        for i, p in enumerate(preds):
            gt = rtok.decode_ids(recipe[i].tolist())
            gm, gl, gtopo = rtok.parse_decoded(gt)
            n_str += float(p["mofid"] == gt)
            n_m += float(p["metal_key"] == gm)
            n_l += float(p["linker_set"] == gl)
            n_t += float(p["topology"] == gtopo)
        n += y.size(0)
    n = max(n, 1)
    return {
        "exact_str": n_str / n,
        "exact_metal": n_m / n,
        "exact_linker": n_l / n,
        "exact_topo": n_t / n,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal1", type=Path, required=True)
    ap.add_argument("--goal2", type=Path, required=True)
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lr-bridge", type=float, default=1e-3)
    ap.add_argument("--lr-goal1", type=float, default=1e-5)
    ap.add_argument("--w-inv", type=float, default=1.0)
    ap.add_argument("--w-keep", type=float, default=1.0)
    ap.add_argument("--w-align", type=float, default=1.0)
    ap.add_argument("--bridge-warm", type=int, default=3, help="epochs: train bridge only (keep+align)")
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--unfreeze-goal1", action="store_true")
    ap.add_argument("--unfreeze-g2-enc", action="store_true")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--max-val", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")
    if use_amp:
        torch.backends.cudnn.benchmark = True

    device = torch.device(args.device)
    g1 = load_goal1(args.goal1, map_location="cpu").to(device)
    g2 = Goal2AR.load(args.goal2, map_location="cpu").to(device)
    g1.vocab = g2.vocab
    recipe_aligned = str(getattr(g1, "encoder_kind", "")) == "recipe"
    if recipe_aligned:
        # share tokenizer with Goal2 when possible
        if hasattr(g1, "recipe_tok") and g1.recipe_tok.vocab_size == g2.recipe_tok.vocab_size:
            pass
        else:
            print("WARN: Goal1/Goal2 recipe_tok size mismatch — using Goal2 tok for decode", flush=True)
    mof_cond = recipe_aligned or str(getattr(g2, "cond_space", "recipe")) == "mof"
    if mof_cond and not any(
        a in sys.argv for a in ("--w-inv", "--w-keep", "--w-align", "--bridge-warm")
    ):
        args.w_inv = 1.0
        args.w_keep = 0.5
        args.w_align = 0.5
        args.bridge_warm = 1
    model = CombinedInverseAR(
        g1,
        g2,
        freeze_goal1=not args.unfreeze_goal1,
        freeze_g2_enc=not args.unfreeze_g2_enc,
        mof_cond=mof_cond,
    ).to(device)
    print(
        f"  goal1_kind={getattr(g1, 'encoder_kind', 'moformer')} "
        f"recipe_aligned={model.recipe_aligned}",
        flush=True,
    )

    train_df = pd.read_csv(args.pairs)
    if args.max_train and args.max_train > 0:
        train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=0).reset_index(
            drop=True
        )
    train_ds = build_pair_recipe_ds(train_df, model)
    val_ds = None
    if args.val_pairs and args.val_pairs.is_file():
        val_df = pd.read_csv(args.val_pairs)
        if args.max_val and args.max_val > 0:
            val_df = val_df.sample(n=min(args.max_val, len(val_df)), random_state=0).reset_index(
                drop=True
            )
        val_ds = build_pair_recipe_ds(val_df, model)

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

    groups = [
        {"params": list(model.bridge.parameters()), "lr": args.lr_bridge},
        {"params": list(model.goal2.dec.parameters()), "lr": args.lr},
    ]
    if not model.freeze_g2_enc:
        groups.append({"params": list(model.goal2.enc.parameters()), "lr": args.lr * 0.25})
    if args.unfreeze_goal1:
        groups.append(
            {
                "params": [p for p in model.goal1.parameters() if p.requires_grad],
                "lr": args.lr_goal1,
            }
        )
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)

    print(
        f"COMBINED-AR n={len(train_ds)} amp={use_amp} freeze_g1={model.freeze_goal1} "
        f"w_inv/keep/align={args.w_inv}/{args.w_keep}/{args.w_align} "
        f"lr_dec={args.lr} lr_bridge={args.lr_bridge} warm={args.bridge_warm}",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    best_loss = float("inf")
    bad = 0
    history: list[dict] = []
    stepped = False

    for epoch in range(1, args.epochs + 1):
        warming = epoch <= int(args.bridge_warm)
        # warm: map Moformer→recipe via keep+align; freeze decoder grads
        w_inv = 0.0 if warming else args.w_inv
        w_keep = args.w_keep
        w_align = args.w_align
        for p in model.goal2.dec.parameters():
            p.requires_grad_(not warming)

        model.train()
        if model.freeze_goal1:
            model.goal1.eval()
        if model.freeze_g2_enc:
            model.goal2.enc.eval()
        tr = tr_inv = tr_keep = tr_al = 0.0
        n = 0
        t0 = time.time()
        for neigh, true, y, recipe in train_loader:
            neigh = neigh.to(device, non_blocking=True)
            true = true.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            recipe = recipe.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                out = model.forward_loss(
                    neigh,
                    true,
                    y,
                    recipe,
                    w_inv=w_inv,
                    w_keep=w_keep,
                    w_align=w_align,
                )
                loss = out["loss"]
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], 1.0
            )
            scale0 = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if (not use_amp) or scaler.get_scale() >= scale0:
                stepped = True
            bs = y.size(0)
            tr += float(loss.detach()) * bs
            tr_inv += float(out["loss_inv"]) * bs
            tr_keep += float(out["loss_keep"]) * bs
            tr_al += float(out["loss_align"]) * bs
            n += bs
        tr /= max(n, 1)
        tr_inv /= max(n, 1)
        tr_keep /= max(n, 1)
        tr_al /= max(n, 1)
        if stepped:
            sched.step()

        metrics = {"exact_str": 0.0, "exact_metal": 0.0, "exact_linker": 0.0, "exact_topo": 0.0}
        if val_loader is not None and not warming:
            metrics = eval_exact(model, val_loader, device, use_amp)

        row = {
            "epoch": epoch,
            "warm": warming,
            "train_loss": tr,
            "train_inv": tr_inv,
            "train_keep": tr_keep,
            "train_align": tr_al,
            **metrics,
            "sec": time.time() - t0,
        }
        history.append(row)
        tag = "WARM" if warming else "FULL"
        print(
            f"epoch {epoch:3d} [{tag}] loss={tr:.4f} inv={tr_inv:.4f} keep={tr_keep:.4f} align={tr_al:.4f} "
            f"exact_str={metrics['exact_str']:.3f} "
            f"m/l/t={metrics['exact_metal']:.2f}/{metrics['exact_linker']:.2f}/{metrics['exact_topo']:.2f} "
            f"({row['sec']:.1f}s)",
            flush=True,
        )

        score = float(metrics["exact_str"])
        improved = score > best + 1e-5
        # during warm, track loss; after warm prefer exact_str, fallback to loss
        if warming:
            improved = tr < best_loss - 1e-5
            if improved:
                best_loss = tr
        elif score <= 1e-8 and tr < best_loss - 1e-5:
            improved = True
            best_loss = tr
        if improved:
            if not warming:
                best = max(best, score)
            bad = 0
            torch.save(model.bundle(), args.out)
            shown = max(best, 0.0)
            print(f"  saved {args.out} exact_str={shown:.4f} loss={tr:.4f}", flush=True)
        elif not warming:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    for p in model.goal2.dec.parameters():
        p.requires_grad_(True)

    verdict = "PASS" if best >= 0.15 else ("PASS_WEAK" if best >= 0.05 else "FAIL")
    summary = {
        "out": str(args.out),
        "variant": "combined_ar",
        "verdict": verdict,
        "best_exact_str": max(best, 0.0),
        "goal1": str(args.goal1),
        "goal2": str(args.goal2),
        "history": history,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)
    print(f"COMBINED-AR VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
