#!/usr/bin/env python3
"""Goal1 on recipe tokens.

Modes:
  --mode jepa         (legacy) train RecipeEncoder ctx/teacher + predictor
  --mode translator   frozen goal2.enc/dec; train only LatentTranslator
  --mode cfm          frozen goal2.enc/dec; 512-d latent CFM (+ CFG)

  python train_goal1_recipe.py --mode translator --pairs ... --goal2-ckpt goal2.pt \\
      --out goal1_translator.pt --amp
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
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
from hiflow_mof.stage1_lrf.staged_common import (  # noqa: E402
    RecipeTokenizer,
    build_recipe_tok_from_pairs,
    build_vocab_from_pairs,
    load_vocab,
    pretokenize_recipe_pairs,
    save_vocab,
)
from hiflow_mof.stage1_lrf.staged_models import (  # noqa: E402
    Goal1LatentCFM,
    Goal1LatentTranslator,
    Goal1RecipeJEPA,
    Goal2AR,
)


def run_epoch(model, loader, device, *, train: bool, opt, scaler, use_amp, args, global_step, total_steps):
    if train:
        model.train()
    else:
        model.eval()
    tot = {"loss": 0.0, "jepa": 0.0, "prop": 0.0, "cos": 0.0, "zh": 0.0, "zt": 0.0, "pmae": 0.0, "ce": 0.0}
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for neigh, true, y, y_neigh, *_rest in loader:
            neigh = neigh.to(device, non_blocking=True)
            true = true.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            y_neigh = y_neigh.to(device, non_blocking=True)
            if train:
                opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                fl_kw = dict(
                    y_noise=args.y_noise if train else 0.0,
                    w_prop=args.w_prop,
                )
                if args.mode in ("translator", "cfm"):
                    fl_kw["y_neigh"] = y_neigh
                out = model.forward_loss(neigh, true, y, **fl_kw)
                loss = out["loss"]
            if not torch.isfinite(loss):
                continue
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0
                )
                scaler.step(opt)
                scaler.update()
                if hasattr(model, "update_teacher") and args.mode == "jepa":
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
            tot["ce"] += float(out.get("loss_ce", out["loss_prop"])) * bs
            n += bs
    if n == 0:
        return {k: float("nan") for k in tot}
    return {k: v / n for k, v in tot.items()}


@torch.no_grad()
def check_diversity(model, loader, device, use_amp, *, max_batches: int = 8, mode: str = "jepa"):
    """Teacher / ẑ pairwise cos — must be << 0.99 or encodings are collapsed."""
    model.eval()
    zs_t, zs_h = [], []
    for bi, (neigh, true, y, y_neigh, *_r) in enumerate(loader):
        if bi >= max_batches:
            break
        neigh = neigh.to(device)
        true = true.to(device)
        y = y.to(device)
        y_neigh = y_neigh.to(device)
        with autocast(enabled=use_amp):
            if mode in ("translator", "cfm"):
                # raw goal2.enc space — NO LayerNorm
                z_t = model.goal2.enc(true)
                z_h = model.predict_z(neigh, y, y_neigh=y_neigh)
            else:
                z_t = F.layer_norm(model.teacher(true), (model.d_model,))
                z_h = F.layer_norm(model.predict_z(neigh, y), (model.d_model,))
        zs_t.append(F.normalize(z_t.float(), dim=-1))
        zs_h.append(F.normalize(z_h.float(), dim=-1))
    Zt = torch.cat(zs_t, 0)
    Zh = torch.cat(zs_h, 0)

    def offdiag_cos(Z):
        s = Z @ Z.T
        n = s.size(0)
        return float((s.sum() - s.diag().sum()) / max(n * (n - 1), 1))

    return {
        "teacher_offdiag_cos": offdiag_cos(Zt),
        "pred_offdiag_cos": offdiag_cos(Zh),
        "zhat_offdiag_cos": offdiag_cos(Zh),
        "teacher_std": float(Zt.std(0).mean()),
        "zhat_std": float(Zh.std(0).mean()),
        "n": int(Zt.size(0)),
    }


@torch.no_grad()
def eval_exact_str(model, loader, device, use_amp, *, max_batches: int = 0):
    """Decode from z_hat and score exact recipe string match + copy/unique rates."""
    model.eval()
    n_ok = n_tot = n_copy = 0
    preds = []
    for bi, (neigh, true, y, y_neigh, *_r) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        neigh = neigh.to(device)
        true = true.to(device)
        y = y.to(device)
        y_neigh = y_neigh.to(device)
        with autocast(enabled=use_amp):
            z_hat = model.predict_z(neigh, y, y_neigh=y_neigh)
            g2 = model.goal2 if hasattr(model, "goal2") else None
            if g2 is None:
                break
            pred = g2.predict_from_z(z_hat)
            true_dec = [g2.recipe_tok.decode_ids(true[i].tolist()) for i in range(true.size(0))]
            neigh_dec = [g2.recipe_tok.decode_ids(neigh[i].tolist()) for i in range(neigh.size(0))]
        for p, t, n in zip(pred, true_dec, neigh_dec):
            n_tot += 1
            preds.append(p["mofid"])
            if p["mofid"] == t:
                n_ok += 1
            if p["mofid"] == n:
                n_copy += 1
    unique = len(set(preds))
    return {
        "exact_str": n_ok / max(n_tot, 1),
        "copy_neighbour_rate": n_copy / max(n_tot, 1),
        "unique_preds": unique,
        "total": n_tot,
        "unique_preds_over_total": f"{unique}/{n_tot}",
    }


@torch.no_grad()
def oracle_goal2_exact(goal2: Goal2AR, loader, device, use_amp, *, max_batches: int = 0):
    """Confirm goal2.predict_from_z(goal2.enc(true)) still decodes."""
    goal2.eval()
    n_ok = n_tot = 0
    for bi, (_neigh, true, _y, *_r) in enumerate(loader):
        if max_batches and bi >= max_batches:
            break
        true = true.to(device)
        with autocast(enabled=use_amp):
            z = goal2.enc(true)
            pred = goal2.predict_from_z(z)
            true_dec = [goal2.recipe_tok.decode_ids(true[i].tolist()) for i in range(true.size(0))]
        for p, t in zip(pred, true_dec):
            n_tot += 1
            if p["mofid"] == t:
                n_ok += 1
    return {"oracle_exact_str": n_ok / max(n_tot, 1), "n": n_tot}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--mode", choices=("jepa", "translator", "cfm"), default="translator")
    ap.add_argument("--goal2", type=Path, default=None, help="warm RecipeTokenizer / alias for --goal2-ckpt")
    ap.add_argument("--goal2-ckpt", type=Path, default=None, help="frozen Goal2 AR ckpt (required for translator/cfm)")
    ap.add_argument("--vocab", type=Path, default=None)
    ap.add_argument("--recipe-tok", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-ctx", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=32)
    ap.add_argument("--nlayers-enc", type=int, default=3)
    ap.add_argument("--ema-start", type=float, default=0.996)
    ap.add_argument("--ema-end", type=float, default=0.9995)
    ap.add_argument("--y-noise", type=float, default=0.08)
    ap.add_argument("--w-prop", type=float, default=0.25)
    ap.add_argument("--w-ce", type=float, default=1.0)
    ap.add_argument("--w-cos", type=float, default=1.0)
    ap.add_argument("--pred-hidden", type=int, default=768)
    ap.add_argument("--pred-dropout", type=float, default=0.1)
    ap.add_argument("--start-mode", choices=("neighbour", "noise"), default="neighbour")
    ap.add_argument("--noise-sigma", type=float, default=0.3)
    ap.add_argument("--cfg-drop", type=float, default=0.1)
    ap.add_argument("--n-steps", type=int, default=25)
    ap.add_argument("--cfg-scale", type=float, default=1.5)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--min-delta-cos", type=float, default=0.002)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--max-train", type=int, default=0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(
            "FATAL train_goal1_recipe.py: --device cuda but CUDA is unavailable (run on a PBS GPU node, not login02)"
        )
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")

    g2_path = args.goal2_ckpt or args.goal2
    if args.mode in ("translator", "cfm") and (g2_path is None or not Path(g2_path).is_file()):
        raise SystemExit(f"--mode {args.mode} requires --goal2-ckpt (or --goal2) pointing to goal2.pt")

    train_df = pd.read_csv(args.pairs)
    if args.max_train and args.max_train > 0:
        train_df = train_df.sample(n=min(args.max_train, len(train_df)), random_state=0).reset_index(
            drop=True
        )

    device = torch.device(args.device)

    if args.mode == "translator":
        model = Goal1LatentTranslator.from_goal2(
            g2_path,
            map_location="cpu",
            pred_hidden=args.pred_hidden,
            pred_dropout=args.pred_dropout,
            w_ce=args.w_ce,
            w_cos=args.w_cos,
        ).to(device)
        vocab = model.vocab
        vocab.y_mean = float(train_df["y"].mean())
        vocab.y_std = float(train_df["y"].std()) or 1.0
        rtok = model.recipe_tok
        print(
            f"  TRANSLATOR from {g2_path} v={rtok.vocab_size} "
            f"frozen enc+dec trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}",
            flush=True,
        )
    elif args.mode == "cfm":
        if args.pred_hidden < 1024:
            args.pred_hidden = 1024  # CFM default hidden
        model = Goal1LatentCFM.from_goal2(
            g2_path,
            map_location="cpu",
            hidden=args.pred_hidden,
            start_mode=args.start_mode,
            noise_sigma=args.noise_sigma,
            p_uncond=args.cfg_drop,
            w_ce=min(args.w_ce, 0.2) if args.w_ce >= 1.0 else args.w_ce,
            n_steps=args.n_steps,
            cfg_scale=args.cfg_scale,
        ).to(device)
        vocab = model.vocab
        vocab.y_mean = float(train_df["y"].mean())
        vocab.y_std = float(train_df["y"].std()) or 1.0
        rtok = model.recipe_tok
        print(
            f"  CFM from {g2_path} start={args.start_mode} sigma={args.noise_sigma} "
            f"cfg_drop={args.cfg_drop} steps={args.n_steps} "
            f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}",
            flush=True,
        )
    else:
        if args.vocab and args.vocab.is_file():
            vocab = load_vocab(args.vocab)
            vocab.y_mean = float(train_df["y"].mean())
            vocab.y_std = float(train_df["y"].std()) or 1.0
        else:
            vocab = build_vocab_from_pairs(train_df, min_count=args.min_count)
            save_vocab(vocab, args.out.with_name("vocab.json"))

        if g2_path and Path(g2_path).is_file():
            g2 = Goal2AR.load(g2_path, map_location="cpu")
            rtok = g2.recipe_tok
            print(f"  recipe_tok from goal2 v={rtok.vocab_size}", flush=True)
        elif args.recipe_tok and args.recipe_tok.is_file():
            rtok = RecipeTokenizer.from_dict(json.loads(args.recipe_tok.read_text()))
        else:
            rtok = build_recipe_tok_from_pairs(train_df, max_length=args.max_length)
            args.out.with_name("recipe_tok.json").write_text(json.dumps(rtok.to_dict(), indent=2))

        model = Goal1RecipeJEPA(
            vocab,
            rtok,
            ema=args.ema_start,
            pred_hidden=args.pred_hidden,
            pred_dropout=args.pred_dropout,
            nlayers_enc=args.nlayers_enc,
        ).to(device)

    train_ds = pretokenize_recipe_pairs(train_df, vocab, rtok)
    val_ds = None
    if args.val_pairs and args.val_pairs.is_file():
        val_ds = pretokenize_recipe_pairs(pd.read_csv(args.val_pairs), vocab, rtok)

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

    # oracle: frozen goal2 must still decode its own enc(true)
    if args.mode in ("translator", "cfm"):
        oracle = oracle_goal2_exact(
            model.goal2, val_loader or train_loader, device, use_amp, max_batches=8
        )
        print(f"ORACLE goal2.enc→dec {oracle}", flush=True)
        if oracle["oracle_exact_str"] < 0.5:
            print(
                "WARN: oracle exact_str < 0.5 — goal2 ckpt/vocab mismatch or undertrained smoke ckpt",
                flush=True,
            )

    if val_loader is not None:
        div0 = check_diversity(model, val_loader, device, use_amp, mode=args.mode)
        print(f"DIVERSITY@init {div0}", flush=True)
        if div0["teacher_offdiag_cos"] > 0.98:
            raise SystemExit(
                "FATAL: teacher/goal2.enc collapsed at init — check RecipeTokenizer / encode_recipe"
            )

    opt = torch.optim.AdamW(
        model.param_groups(args.lr_ctx, args.lr, weight_decay=args.weight_decay)
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)
    total_steps = max(args.epochs * len(train_loader), 1)
    global_step = [0]

    print(
        f"GOAL1-{args.mode.upper()} n={len(train_ds)} amp={use_amp} lr={args.lr} "
        f"y_noise={args.y_noise} w_ce={args.w_ce} w_cos={args.w_cos}",
        flush=True,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best_cos = -1.0
    best_jepa = float("inf")
    best_exact = -1.0
    bad = 0
    history = []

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
        va = (
            run_epoch(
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
            if val_loader is not None
            else tr
        )
        sched.step()
        div = (
            check_diversity(model, val_loader, device, use_amp, mode=args.mode)
            if val_loader is not None
            else {}
        )
        exact = {}
        if args.mode in ("translator", "cfm") and val_loader is not None:
            exact = eval_exact_str(model, val_loader, device, use_amp)
        row = {
            "epoch": epoch,
            "train_jepa": tr["jepa"],
            "val_jepa": va["jepa"],
            "train_cos": tr["cos"],
            "val_cos": va["cos"],
            "train_ce": tr["ce"],
            "val_ce": va["ce"],
            "train_z_hat_norm": tr["zh"],
            "train_z_t_norm": tr["zt"],
            "val_z_hat_norm": va["zh"],
            "val_z_t_norm": va["zt"],
            "ema": getattr(model, "ema", 1.0),
            **{f"div_{k}": v for k, v in div.items()},
            **exact,
            "sec": time.time() - t0,
        }
        history.append(row)
        print(
            f"epoch {epoch:3d} train_cos={tr['cos']:.3f} val_cos={va['cos']:.3f} "
            f"val_jepa={va['jepa']:.4f} val_ce={va['ce']:.4f} "
            f"exact={exact.get('exact_str', float('nan')):.3f} "
            f"uniq={exact.get('unique_preds_over_total', '-')} "
            f"div_t={div.get('teacher_offdiag_cos', float('nan')):.3f} "
            f"div_h={div.get('pred_offdiag_cos', div.get('zhat_offdiag_cos', float('nan'))):.3f} "
            f"({row['sec']:.1f}s)",
            flush=True,
        )
        if div and div["teacher_offdiag_cos"] > 0.98:
            print("FATAL: teacher collapsed during train — abort", flush=True)
            break
        score_exact = float(exact.get("exact_str", -1.0))
        improved = va["cos"] > best_cos + args.min_delta_cos or (
            abs(va["cos"] - best_cos) <= args.min_delta_cos and va["jepa"] < best_jepa - 1e-4
        ) or (score_exact > best_exact + 0.01)
        if improved:
            best_cos = max(best_cos, va["cos"])
            best_jepa = min(best_jepa, va["jepa"])
            best_exact = max(best_exact, score_exact)
            bad = 0
            torch.save(model.bundle(), args.out)
            print(
                f"  saved {args.out} val_cos={va['cos']:.3f} exact={score_exact:.3f}",
                flush=True,
            )
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    if args.out.is_file() and val_loader is not None:
        if args.mode == "translator":
            model = Goal1LatentTranslator.load(args.out, map_location=device).to(device)
        elif args.mode == "cfm":
            model = Goal1LatentCFM.load(args.out, map_location=device).to(device)
        else:
            model = Goal1RecipeJEPA.load(args.out, map_location=device).to(device)
        div = check_diversity(model, val_loader, device, use_amp, mode=args.mode)
        exact = (
            eval_exact_str(model, val_loader, device, use_amp)
            if args.mode in ("translator", "cfm")
            else {}
        )
    else:
        div, exact = {}, {}

    pass_cos = best_cos >= 0.35
    pass_t = div.get("teacher_offdiag_cos", 1.0) < 0.90
    pass_h = div.get("pred_offdiag_cos", div.get("zhat_offdiag_cos", 1.0)) < 0.97
    pass_div = pass_t and pass_h
    if args.mode in ("translator", "cfm"):
        pass_exact = float(exact.get("exact_str", best_exact)) >= 0.05
        verdict = (
            "PASS"
            if (pass_cos and pass_div and pass_exact)
            else ("PASS_WEAK" if pass_cos and pass_t else "FAIL")
        )
    else:
        verdict = "PASS" if (pass_cos and pass_div) else ("PASS_WEAK" if pass_cos and pass_t else "FAIL")
    _variant = {
        "translator": "latent_translator_frozen_goal2",
        "cfm": "latent_cfm_frozen_goal2",
        "jepa": "goal1_recipe_jepa",
    }[args.mode]
    summary = {
        "out": str(args.out),
        "variant": _variant,
        "mode": args.mode,
        "start_mode": getattr(args, "start_mode", None),
        "goal2_ckpt": str(g2_path) if g2_path else None,
        "verdict": verdict,
        "best_val_cos": best_cos,
        "best_val_jepa": best_jepa,
        "best_exact_str": best_exact,
        "final_exact": exact,
        "diversity": div,
        "checks": {
            "val_cos>=0.35": pass_cos,
            "teacher_not_collapsed": pass_div,
        },
        "history": history,
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2), flush=True)
    print(f"GOAL1-{args.mode.upper()} VERDICT: {verdict}", flush=True)


if __name__ == "__main__":
    main()
