#!/usr/bin/env python3
"""Train MOFormer-JEPA on ARC-MOF (GPU-efficient: pretokenize + AMP + large batch).

    python train_jepa.py \\
      --pairs labels/jepa_pairs_train_co2_wc.csv \\
      --val-pairs labels/jepa_pairs_val_co2_wc.csv \\
      --out clouds/moformer_jepa_co2_wc.pt \\
      --pretrained third_party/MOFormer/ckpt/pretraining/model_transformer_14.pth \\
      --batch-size 128 --amp --num-workers 4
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from jepa_moformer import MoformerJEPA  # noqa: E402
from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from mofid_model import build_vocab  # noqa: E402

DEFAULT_PRETRAIN = ROOT / "third_party" / "MOFormer" / "ckpt" / "pretraining" / "model_transformer_14.pth"


def _pretokenize(df: pd.DataFrame, vocab, tokenizer, max_length: int) -> TensorDataset:
    """Build GPU-ready tensors once (avoids per-step string tokenize)."""
    n = len(df)
    L = max_length
    neigh = torch.empty((n, L), dtype=torch.long)
    true = torch.empty((n, L), dtype=torch.long)
    y = torch.empty(n, dtype=torch.float32)
    metal = torch.empty(n, dtype=torch.long)
    linker = torch.empty(n, dtype=torch.long)
    topo = torch.empty(n, dtype=torch.long)

    nm = df["neigh_metal"].astype(str).tolist()
    nl = df["neigh_linker"].astype(str).tolist()
    nt = df["neigh_topo"].astype(str).tolist()
    tm = df["true_metal"].astype(str).tolist()
    tl = df["true_linker"].astype(str).tolist()
    tt = df["true_topo"].astype(str).tolist()
    ys = df["y"].astype(float).tolist()

    # unique recipe → token cache
    cache: dict[str, list[int]] = {}

    def tok(m, l, t):
        key = f"{m}|{l}|{t}"
        if key not in cache:
            s = recipe_to_moformer_mofid(m, l, t)
            cache[key] = tokenizer.encode(
                s, max_length=max_length, truncation=True, padding="max_length"
            )
        return cache[key]

    for i in range(n):
        neigh[i] = torch.tensor(tok(nm[i], nl[i], nt[i]), dtype=torch.long)
        true[i] = torch.tensor(tok(tm[i], tl[i], tt[i]), dtype=torch.long)
        y[i] = ys[i]
        metal[i] = vocab.encode_field(vocab.metal, tm[i])
        linker[i] = vocab.encode_field(vocab.linker, tl[i])
        topo[i] = vocab.encode_field(vocab.topo, tt[i])
        if (i + 1) % 50000 == 0:
            print(f"  tokenized {i+1}/{n}  unique_recipes={len(cache)}", flush=True)
    print(f"  tokenized done n={n} unique_recipes={len(cache)}", flush=True)
    return TensorDataset(neigh, true, y, metal, linker, topo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--nlayers", type=int, default=6)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=48)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--decode-weight", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAIN)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--freeze-encoder", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", default=True)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--val-every", type=int, default=1, help="validate every N epochs")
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
    print(
        f"vocab m/l/t={vocab.n_metal}/{vocab.n_linker}/{vocab.n_topo} "
        f"pairs={len(train_df)} y_mean={y_mean:.4f} amp={use_amp} bs={args.batch_size}",
        flush=True,
    )

    pretrained = None if args.no_pretrained else (
        args.pretrained if args.pretrained and args.pretrained.is_file() else None
    )
    print(f"pretrained: {pretrained or 'none'}", flush=True)

    device = torch.device(args.device)
    model = MoformerJEPA(
        vocab,
        d_model=args.d_model,
        nhead=args.nhead,
        nlayers=args.nlayers,
        max_length=args.max_length,
        ema=args.ema,
        pretrained=pretrained,
        freeze_encoder=args.freeze_encoder,
    ).to(device)

    print("pretokenize train…", flush=True)
    t0 = time.time()
    train_ds = _pretokenize(train_df, vocab, model.context.tokenizer, args.max_length)
    print(f"pretokenize train done in {time.time()-t0:.1f}s", flush=True)
    val_ds = None
    if val_df is not None:
        print("pretokenize val…", flush=True)
        t0 = time.time()
        val_ds = _pretokenize(val_df, vocab, model.context.tokenizer, args.max_length)
        print(f"pretokenize val done in {time.time()-t0:.1f}s", flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=1e-5,
    )
    scaler = GradScaler(enabled=use_amp)

    nw = args.num_workers if str(args.device).startswith("cuda") else 0
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=nw,
        pin_memory=str(args.device).startswith("cuda"),
        persistent_workers=nw > 0,
        drop_last=False,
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

    best = float("inf")
    bad = 0
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr = 0.0
        n = 0
        t_ep = time.time()
        for neigh_tok, true_tok, y, mt, lt, tt in train_loader:
            neigh_tok = neigh_tok.to(device, non_blocking=True)
            true_tok = true_tok.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mt = mt.to(device, non_blocking=True)
            lt = lt.to(device, non_blocking=True)
            tt = tt.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                out = model.forward_loss_tokens(
                    neigh_tok, true_tok, y, mt, lt, tt, decode_weight=args.decode_weight
                )
                loss = out["loss"]
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            model.update_teacher()
            tr += float(loss.detach().item()) * y.size(0)
            n += y.size(0)
        tr /= max(n, 1)
        dt = time.time() - t_ep

        metrics = {"epoch": epoch, "train_loss": tr, "sec": dt}
        monitor = tr
        do_val = val_loader is not None and (epoch % max(args.val_every, 1) == 0 or epoch == args.epochs)
        if do_val:
            model.eval()
            s = 0.0
            nv = 0
            exact = 0.0
            with torch.no_grad():
                for neigh_tok, true_tok, y, mt, lt, tt in val_loader:
                    neigh_tok = neigh_tok.to(device, non_blocking=True)
                    true_tok = true_tok.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                    mt = mt.to(device, non_blocking=True)
                    lt = lt.to(device, non_blocking=True)
                    tt = tt.to(device, non_blocking=True)
                    with autocast(enabled=use_amp):
                        out = model.forward_loss_tokens(
                            neigh_tok, true_tok, y, mt, lt, tt, decode_weight=args.decode_weight
                        )
                        _, preds = model.predict_from_neighbour_tokens(neigh_tok, y)
                    s += float(out["loss_jepa"].item()) * y.size(0)
                    for i, p in enumerate(preds):
                        ok = (
                            p["metal_key"] == vocab.decode_field(vocab.metal, int(mt[i]))
                            and p["linker_set"] == vocab.decode_field(vocab.linker, int(lt[i]))
                            and p["topology"] == vocab.decode_field(vocab.topo, int(tt[i]))
                        )
                        exact += float(ok)
                    nv += y.size(0)
            monitor = s / max(nv, 1)
            metrics["val_jepa"] = monitor
            metrics["val_exact"] = exact / max(nv, 1)
            print(
                f"epoch {epoch:3d} train={tr:.4f} val_jepa={monitor:.4f} "
                f"exact={metrics['val_exact']:.3f}  ({dt:.1f}s)",
                flush=True,
            )
        else:
            print(f"epoch {epoch:3d} train={tr:.4f}  ({dt:.1f}s)", flush=True)

        history.append(metrics)
        if monitor < best - 1e-5:
            best = monitor
            bad = 0
            torch.save(model.state_dict_bundle(), args.out)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop", flush=True)
                break

    summary = {
        "out": str(args.out),
        "best": best,
        "n_pairs": len(train_df),
        "batch_size": args.batch_size,
        "amp": use_amp,
        "vocab": {"metal": vocab.n_metal, "linker": vocab.n_linker, "topo": vocab.n_topo},
        "history": history[-5:],
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k != "history"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
