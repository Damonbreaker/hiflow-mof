#!/usr/bin/env python3
"""Train Ablation 30 v2: trainable encoders + direct inverse (MOFGPT/LEMO-style).

Encoders are NOT frozen (only EMA teacher). Primary inverse loss is ``w_direct``:
neighbour MOFormer embedding + y → DecodeHeads.

    python train_dual.py \\
      --pairs ../ablation_29.../labels/jepa_pairs_train_co2_wc.csv \\
      --val-pairs ../ablation_29.../labels/jepa_pairs_val_co2_wc.csv \\
      --out clouds/dual_enc_co2_wc.pt \\
      --w-direct 3 --w-jepa 0.25 --cls-warmup 3 --batch-size 96 --amp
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
ROOT = HERE.parents[1]
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
A27 = HERE.parent / "ablation_27_chunk_flow"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A29))
sys.path.insert(0, str(A27))

from dual_model import DualEncJEPA, build_class_weights  # noqa: E402
from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from mofid_model import build_vocab  # noqa: E402

DEFAULT_PRETRAIN = ROOT / "third_party" / "MOFormer" / "ckpt" / "pretraining" / "model_transformer_14.pth"


def _pretokenize(df: pd.DataFrame, vocab, tokenizer, max_length: int) -> TensorDataset:
    n = len(df)
    L = max_length
    neigh = torch.empty((n, L), dtype=torch.long)
    true = torch.empty((n, L), dtype=torch.long)
    y = torch.empty(n, dtype=torch.float32)
    metal = torch.empty(n, dtype=torch.long)
    linker = torch.empty(n, dtype=torch.long)
    topo = torch.empty(n, dtype=torch.long)
    cache: dict[str, list[int]] = {}

    def tok(m, l, t):
        key = f"{m}|{l}|{t}"
        if key not in cache:
            s = recipe_to_moformer_mofid(m, l, t)
            cache[key] = tokenizer.encode(
                s, max_length=max_length, truncation=True, padding="max_length"
            )
        return cache[key]

    nm = df["neigh_metal"].astype(str).tolist()
    nl = df["neigh_linker"].astype(str).tolist()
    nt = df["neigh_topo"].astype(str).tolist()
    tm = df["true_metal"].astype(str).tolist()
    tl = df["true_linker"].astype(str).tolist()
    tt = df["true_topo"].astype(str).tolist()
    ys = df["y"].astype(float).tolist()
    for i in range(n):
        neigh[i] = torch.tensor(tok(nm[i], nl[i], nt[i]), dtype=torch.long)
        true[i] = torch.tensor(tok(tm[i], tl[i], tt[i]), dtype=torch.long)
        y[i] = ys[i]
        metal[i] = vocab.encode_field(vocab.metal, tm[i])
        linker[i] = vocab.encode_field(vocab.linker, tl[i])
        topo[i] = vocab.encode_field(vocab.topo, tt[i])
        if (i + 1) % 50000 == 0:
            print(f"  tokenized {i+1}/{n}", flush=True)
    print(f"  tokenized n={n} unique={len(cache)}", flush=True)
    return TensorDataset(neigh, true, y, metal, linker, topo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr-jepa", type=float, default=1e-4)
    ap.add_argument("--lr-cls", type=float, default=3e-4)
    ap.add_argument("--lr-bridge", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--nlayers", type=int, default=6)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=48)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--w-jepa", type=float, default=0.25)
    ap.add_argument("--w-ce", type=float, default=2.0, help="CLS decode on true MOFid")
    ap.add_argument("--w-inv", type=float, default=0.5, help="legacy JEPA→bridge decode")
    ap.add_argument("--w-direct", type=float, default=3.0, help="direct neigh+y→decode (main)")
    ap.add_argument("--w-align", type=float, default=0.25)
    ap.add_argument(
        "--cls-warmup",
        type=int,
        default=3,
        help="epochs with only CLS CE before enabling inverse/JEPA",
    )
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAIN)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument(
        "--freeze-encoders",
        action="store_true",
        help="ablation: freeze MOFormer (default OFF — papers train generators)",
    )
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--monitor", choices=["exact_inv", "val_ce", "val_jepa"], default="exact_inv")
    ap.add_argument("--inv-path", choices=["direct", "bridge"], default="direct")
    args = ap.parse_args()
    use_amp = args.amp and not args.no_amp and str(args.device).startswith("cuda")

    torch.manual_seed(args.seed)
    if str(args.device).startswith("cuda") and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_df = pd.read_csv(args.pairs)
    val_df = pd.read_csv(args.val_pairs) if args.val_pairs and args.val_pairs.is_file() else None

    y_mean = float(train_df["y"].mean())
    y_std = float(train_df["y"].std()) or 1.0
    vocab = build_vocab(
        train_df["true_metal"].astype(str).tolist() + train_df["neigh_metal"].astype(str).tolist(),
        train_df["true_linker"].astype(str).tolist() + train_df["neigh_linker"].astype(str).tolist(),
        train_df["true_topo"].astype(str).tolist() + train_df["neigh_topo"].astype(str).tolist(),
        y_mean=y_mean,
        y_std=y_std,
        min_count=args.min_count,
    )
    # class weights from *true* labels in train pairs
    metal_ids = [vocab.encode_field(vocab.metal, str(x)) for x in train_df["true_metal"]]
    linker_ids = [vocab.encode_field(vocab.linker, str(x)) for x in train_df["true_linker"]]
    topo_ids = [vocab.encode_field(vocab.topo, str(x)) for x in train_df["true_topo"]]
    w_m = build_class_weights(metal_ids, vocab.n_metal)
    w_l = build_class_weights(linker_ids, vocab.n_linker, max_w=80.0)
    w_t = build_class_weights(topo_ids, vocab.n_topo)

    print(
        f"vocab m/l/t={vocab.n_metal}/{vocab.n_linker}/{vocab.n_topo} "
        f"pairs={len(train_df)} amp={use_amp} bs={args.batch_size} "
        f"w_ce={args.w_ce} w_direct={args.w_direct} w_inv={args.w_inv} "
        f"freeze_encoders={args.freeze_encoders}",
        flush=True,
    )

    pretrained = None if args.no_pretrained else (
        args.pretrained if args.pretrained.is_file() else None
    )
    print(f"pretrained: {pretrained or 'none'}", flush=True)

    device = torch.device(args.device)
    model = DualEncJEPA(
        vocab,
        d_model=args.d_model,
        nhead=args.nhead,
        nlayers=args.nlayers,
        max_length=args.max_length,
        ema=args.ema,
        pretrained=pretrained,
        freeze_encoders=args.freeze_encoders,
        linker_weight=w_l,
        metal_weight=w_m,
        topo_weight=w_t,
    ).to(device)
    print("trainable:", model.trainable_param_counts(), flush=True)

    print("pretokenize train…", flush=True)
    t0 = time.time()
    # both encoders share tokenizer vocab; use jepa_ctx tokenizer
    train_ds = _pretokenize(train_df, vocab, model.jepa_ctx.tokenizer, args.max_length)
    print(f"pretokenize train {time.time()-t0:.1f}s", flush=True)
    val_ds = None
    if val_df is not None:
        print("pretokenize val…", flush=True)
        t0 = time.time()
        val_ds = _pretokenize(val_df, vocab, model.jepa_ctx.tokenizer, args.max_length)
        print(f"pretokenize val {time.time()-t0:.1f}s", flush=True)

    # three param groups / optimizers so decoder gets higher LR and isn't drowned by JEPA
    opt_jepa = torch.optim.AdamW(
        list(model.jepa_params()), lr=args.lr_jepa, weight_decay=args.weight_decay
    )
    opt_cls = torch.optim.AdamW(
        list(model.cls_params()), lr=args.lr_cls, weight_decay=args.weight_decay
    )
    opt_bridge = torch.optim.AdamW(
        list(model.bridge_params()), lr=args.lr_bridge, weight_decay=args.weight_decay
    )
    sched_j = torch.optim.lr_scheduler.CosineAnnealingLR(opt_jepa, T_max=args.epochs, eta_min=1e-6)
    sched_c = torch.optim.lr_scheduler.CosineAnnealingLR(opt_cls, T_max=args.epochs, eta_min=1e-6)
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bridge, T_max=args.epochs, eta_min=1e-6)
    scaler = GradScaler(enabled=use_amp)

    nw = args.num_workers if str(args.device).startswith("cuda") else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=str(args.device).startswith("cuda"),
        persistent_workers=nw > 0,
    )
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=args.batch_size * 2,
            shuffle=False,
            num_workers=nw,
            pin_memory=str(args.device).startswith("cuda"),
            persistent_workers=nw > 0,
        )
        if val_ds is not None
        else None
    )

    best = -1.0  # maximize exact_inv by default
    best_loss = float("inf")
    bad = 0
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = {"loss": 0.0, "jepa": 0.0, "ce": 0.0, "inv": 0.0, "direct": 0.0}
        n = 0
        t_ep = time.time()
        # staged: CLS warmup then enable direct inverse + light JEPA
        if epoch <= args.cls_warmup:
            w_jepa = w_inv = w_align = w_direct = 0.0
            w_ce = args.w_ce
        else:
            w_jepa, w_ce, w_inv, w_align, w_direct = (
                args.w_jepa,
                args.w_ce,
                args.w_inv,
                args.w_align,
                args.w_direct,
            )

        for neigh, true, y, mt, lt, tt in train_loader:
            neigh = neigh.to(device, non_blocking=True)
            true = true.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mt = mt.to(device, non_blocking=True)
            lt = lt.to(device, non_blocking=True)
            tt = tt.to(device, non_blocking=True)
            opt_jepa.zero_grad(set_to_none=True)
            opt_cls.zero_grad(set_to_none=True)
            opt_bridge.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                out = model.forward_loss(
                    neigh,
                    true,
                    y,
                    mt,
                    lt,
                    tt,
                    w_jepa=w_jepa,
                    w_ce=w_ce,
                    w_inv=w_inv,
                    w_align=w_align,
                    w_direct=w_direct,
                )
                loss = out["loss"]
            if not torch.isfinite(loss):
                print(f"  skip non-finite loss at epoch {epoch}", flush=True)
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt_jepa)
            scaler.unscale_(opt_cls)
            scaler.unscale_(opt_bridge)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt_jepa)
            scaler.step(opt_cls)
            scaler.step(opt_bridge)
            scaler.update()
            if w_jepa > 0:
                model.update_teacher()
            bs = y.size(0)
            tr["loss"] += float(loss.detach()) * bs
            tr["jepa"] += float(out["loss_jepa"]) * bs
            tr["ce"] += float(out["loss_ce"]) * bs
            tr["inv"] += float(out["loss_inv"]) * bs
            tr["direct"] = tr.get("direct", 0.0) + float(out["loss_direct"]) * bs
            n += bs
        for k in list(tr.keys()):
            tr[k] /= max(n, 1)
        sched_j.step()
        sched_c.step()
        sched_b.step()
        dt = time.time() - t_ep

        metrics = {"epoch": epoch, **{f"train_{k}": v for k, v in tr.items()}, "sec": dt}
        # validation
        if val_loader is not None:
            model.eval()
            s_jepa = s_ce = 0.0
            exact_cls = exact_inv = 0.0
            nv = 0
            with torch.no_grad():
                for neigh, true, y, mt, lt, tt in val_loader:
                    neigh = neigh.to(device, non_blocking=True)
                    true = true.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    mt = mt.to(device, non_blocking=True)
                    lt = lt.to(device, non_blocking=True)
                    tt = tt.to(device, non_blocking=True)
                    with autocast(enabled=use_amp):
                        out = model.forward_loss(
                            neigh,
                            true,
                            y,
                            mt,
                            lt,
                            tt,
                            w_jepa=w_jepa,
                            w_ce=w_ce,
                            w_inv=w_inv,
                            w_align=w_align,
                            w_direct=w_direct,
                        )
                        preds_cls = model.classify_tokens(true)
                        _, preds_inv = model.predict_recipe(neigh, y, path=args.inv_path)
                    s_jepa += float(out["loss_jepa"]) * y.size(0)
                    s_ce += float(out["loss_ce"]) * y.size(0)
                    for i, p in enumerate(preds_cls):
                        ok = (
                            p["metal_key"] == vocab.decode_field(vocab.metal, int(mt[i]))
                            and p["linker_set"] == vocab.decode_field(vocab.linker, int(lt[i]))
                            and p["topology"] == vocab.decode_field(vocab.topo, int(tt[i]))
                        )
                        exact_cls += float(ok)
                    for i, p in enumerate(preds_inv):
                        ok = (
                            p["metal_key"] == vocab.decode_field(vocab.metal, int(mt[i]))
                            and p["linker_set"] == vocab.decode_field(vocab.linker, int(lt[i]))
                            and p["topology"] == vocab.decode_field(vocab.topo, int(tt[i]))
                        )
                        exact_inv += float(ok)
                    nv += y.size(0)
            metrics["val_jepa"] = s_jepa / max(nv, 1)
            metrics["val_ce"] = s_ce / max(nv, 1)
            metrics["exact_cls"] = exact_cls / max(nv, 1)
            metrics["exact_inv"] = exact_inv / max(nv, 1)
            print(
                f"epoch {epoch:3d} loss={tr['loss']:.4f} jepa={tr['jepa']:.4f} "
                f"ce={tr['ce']:.4f} direct={tr.get('direct', 0):.4f} inv={tr['inv']:.4f} | "
                f"val_jepa={metrics['val_jepa']:.4f} exact_cls={metrics['exact_cls']:.3f} "
                f"exact_inv={metrics['exact_inv']:.3f} path={args.inv_path} ({dt:.1f}s)",
                flush=True,
            )
            if args.monitor == "exact_inv":
                score = metrics["exact_inv"]
                improved = score > best + 1e-5
                if improved:
                    best = score
            elif args.monitor == "val_ce":
                score = metrics["val_ce"]
                improved = score < best_loss - 1e-5
                if improved:
                    best_loss = score
                    best = metrics["exact_inv"]
            else:
                score = metrics["val_jepa"]
                improved = score < best_loss - 1e-5
                if improved:
                    best_loss = score
                    best = metrics["exact_inv"]
        else:
            print(
                f"epoch {epoch:3d} loss={tr['loss']:.4f} jepa={tr['jepa']:.4f} "
                f"ce={tr['ce']:.4f} direct={tr.get('direct', 0):.4f} inv={tr['inv']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            improved = tr["loss"] < best_loss - 1e-5
            if improved:
                best_loss = tr["loss"]

        history.append(metrics)
        if improved:
            bad = 0
            torch.save(model.state_dict_bundle(), args.out)
            print(f"  saved {args.out} (monitor={args.monitor})", flush=True)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    summary = {
        "out": str(args.out),
        "best_exact_inv": best if best >= 0 else None,
        "n_pairs": len(train_df),
        "batch_size": args.batch_size,
        "w_ce": args.w_ce,
        "w_direct": args.w_direct,
        "w_inv": args.w_inv,
        "w_jepa": args.w_jepa,
        "cls_warmup": args.cls_warmup,
        "freeze_encoders": args.freeze_encoders,
        "inv_path": args.inv_path,
        "lr_jepa": args.lr_jepa,
        "lr_cls": args.lr_cls,
        "lr_bridge": args.lr_bridge,
        "vocab": {"metal": vocab.n_metal, "linker": vocab.n_linker, "topo": vocab.n_topo},
        "trainable": model.trainable_param_counts(),
        "history_tail": history[-5:],
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "history_tail"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
