#!/usr/bin/env python3
"""Train LEMO-style inverse MOFid predictor: CO2 uptake y → mofid.

    python train_mofid_predictor.py \\
      --train labels/mofid_train_co2.csv \\
      --val labels/mofid_val_co2.csv \\
      --out checkpoints/mofid_inv_co2.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mofid_model import MofidBundle, Vocab, build_vocab  # noqa: E402


class MofidRows(Dataset):
    def __init__(self, df: pd.DataFrame, vocab: Vocab):
        self.y = torch.tensor(df["y"].astype(float).values, dtype=torch.float32)
        self.metal = torch.tensor(
            [vocab.encode_field(vocab.metal, str(v)) for v in df["metal_key"]],
            dtype=torch.long,
        )
        self.linker = torch.tensor(
            [vocab.encode_field(vocab.linker, str(v)) for v in df["linker_set"]],
            dtype=torch.long,
        )
        self.topo = torch.tensor(
            [vocab.encode_field(vocab.topo, str(v)) for v in df["topology"]],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.y[i], self.metal[i], self.linker[i], self.topo[i]


def load_ok(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df[df["ok"] == 1].dropna(subset=["y", "metal_key", "linker_set", "topology"])
    return df.reset_index(drop=True)


def accuracy(pred: torch.Tensor, tgt: torch.Tensor) -> float:
    return float((pred == tgt).float().mean().item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--forward-weight", type=float, default=0.5, help="0 disables forward surrogate")
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    train_df = load_ok(args.train)
    val_df = load_ok(args.val) if args.val and args.val.is_file() else None

    y_mean = float(train_df["y"].mean())
    y_std = float(train_df["y"].std()) or 1.0
    vocab = build_vocab(
        train_df["metal_key"].astype(str).tolist(),
        train_df["linker_set"].astype(str).tolist(),
        train_df["topology"].astype(str).tolist(),
        y_mean=y_mean,
        y_std=y_std,
        min_count=args.min_count,
    )
    print(
        f"vocab metal={vocab.n_metal} linker={vocab.n_linker} topo={vocab.n_topo} "
        f"train={len(train_df)} y_mean={y_mean:.4f} y_std={y_std:.4f}"
    )

    device = torch.device(args.device)
    model = MofidBundle(vocab, hidden=args.hidden, with_forward=args.forward_weight > 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)

    train_loader = DataLoader(
        MofidRows(train_df, vocab), batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_loader = (
        DataLoader(MofidRows(val_df, vocab), batch_size=args.batch_size, shuffle=False)
        if val_df is not None
        else None
    )

    best = -1.0
    bad = 0
    history = []
    args.out.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        n = 0
        for y, m, l, t in train_loader:
            y, m, l, t = y.to(device), m.to(device), l.to(device), t.to(device)
            y_s = model.standardize_y(y)
            inv = model.inverse.loss(y_s, m, l, t)
            loss = inv["loss"]
            if model.forward_net is not None and args.forward_weight > 0:
                y_hat = model.forward_net(m, l, t)
                loss = loss + args.forward_weight * torch.nn.functional.mse_loss(y_hat, y_s)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * y.size(0)
            n += y.size(0)
        tr_loss /= max(n, 1)

        metrics = {"epoch": epoch, "train_loss": tr_loss}
        monitor = 0.0
        if val_loader is not None:
            model.eval()
            correct = {"metal": 0.0, "linker": 0.0, "topo": 0.0, "exact": 0.0}
            n_v = 0
            with torch.no_grad():
                for y, m, l, t in val_loader:
                    y, m, l, t = y.to(device), m.to(device), l.to(device), t.to(device)
                    pred = model.inverse.predict(model.standardize_y(y))
                    bs = y.size(0)
                    correct["metal"] += accuracy(pred["metal"], m) * bs
                    correct["linker"] += accuracy(pred["linker"], l) * bs
                    correct["topo"] += accuracy(pred["topo"], t) * bs
                    exact = (
                        (pred["metal"] == m) & (pred["linker"] == l) & (pred["topo"] == t)
                    ).float().mean().item()
                    correct["exact"] += exact * bs
                    n_v += bs
            for k in correct:
                correct[k] /= max(n_v, 1)
            metrics.update({f"val_acc_{k}": correct[k] for k in correct})
            monitor = correct["exact"] + 0.2 * (
                correct["metal"] + correct["linker"] + correct["topo"]
            )
            print(
                f"epoch {epoch:3d} loss={tr_loss:.4f} "
                f"acc m/l/t/exact="
                f"{correct['metal']:.3f}/{correct['linker']:.3f}/"
                f"{correct['topo']:.3f}/{correct['exact']:.3f}"
            )
        else:
            monitor = -tr_loss
            print(f"epoch {epoch:3d} loss={tr_loss:.4f}")

        history.append(metrics)
        if monitor > best + 1e-5:
            best = monitor
            bad = 0
            torch.save(model.state_dict_bundle(), args.out)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stop at {epoch}")
                break

    summary = {
        "out": str(args.out),
        "best_monitor": best,
        "n_train": len(train_df),
        "n_val": 0 if val_df is None else len(val_df),
        "vocab_sizes": {
            "metal": vocab.n_metal,
            "linker": vocab.n_linker,
            "topo": vocab.n_topo,
        },
        "y_mean": y_mean,
        "y_std": y_std,
        "history_tail": history[-5:],
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
