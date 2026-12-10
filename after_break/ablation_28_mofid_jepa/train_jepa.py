#!/usr/bin/env python3
"""Train MOFid-JEPA: neighbour context → predict true embedding (+ decode).

    python train_jepa.py \\
      --pairs labels/jepa_pairs_train_co2.csv \\
      --val-pairs labels/jepa_pairs_val_co2.csv \\
      --out clouds/mofid_jepa_co2.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from jepa_mofid import MofidJEPA  # noqa: E402
from mofid_model import build_vocab  # noqa: E402


class PairDS(Dataset):
    def __init__(self, df: pd.DataFrame, vocab):
        self.df = df.reset_index(drop=True)
        self.vocab = vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        v = self.vocab

        def enc(field, val):
            return v.encode_field(field, str(val))

        return (
            torch.tensor(float(r["y"]), dtype=torch.float32),
            torch.tensor(enc(v.metal, r["neigh_metal"]), dtype=torch.long),
            torch.tensor(enc(v.linker, r["neigh_linker"]), dtype=torch.long),
            torch.tensor(enc(v.topo, r["neigh_topo"]), dtype=torch.long),
            torch.tensor(enc(v.metal, r["true_metal"]), dtype=torch.long),
            torch.tensor(enc(v.linker, r["true_linker"]), dtype=torch.long),
            torch.tensor(enc(v.topo, r["true_topo"]), dtype=torch.long),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--val-pairs", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--ema", type=float, default=0.996)
    ap.add_argument("--decode-weight", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min-count", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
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
        f"pairs={len(train_df)} y_mean={y_mean:.4f}"
    )

    device = torch.device(args.device)
    model = MofidJEPA(vocab, d_model=args.d_model, ema=args.ema).to(device)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-5
    )
    train_loader = DataLoader(
        PairDS(train_df, vocab), batch_size=args.batch_size, shuffle=True, drop_last=False
    )
    val_loader = (
        DataLoader(PairDS(val_df, vocab), batch_size=args.batch_size, shuffle=False)
        if val_df is not None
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
        for y, mn, ln, tn, mt, lt, tt in train_loader:
            y = y.to(device)
            mn, ln, tn = mn.to(device), ln.to(device), tn.to(device)
            mt, lt, tt = mt.to(device), lt.to(device), tt.to(device)
            out = model.forward_loss(
                mn, ln, tn, mt, lt, tt, y, decode_weight=args.decode_weight
            )
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            model.update_teacher()
            tr += float(out["loss"].item()) * y.size(0)
            n += y.size(0)
        tr /= max(n, 1)

        metrics = {"epoch": epoch, "train_loss": tr}
        monitor = tr
        if val_loader is not None:
            model.eval()
            s = 0.0
            nv = 0
            exact = 0.0
            with torch.no_grad():
                for y, mn, ln, tn, mt, lt, tt in val_loader:
                    y = y.to(device)
                    mn, ln, tn = mn.to(device), ln.to(device), tn.to(device)
                    mt, lt, tt = mt.to(device), lt.to(device), tt.to(device)
                    out = model.forward_loss(
                        mn, ln, tn, mt, lt, tt, y, decode_weight=args.decode_weight
                    )
                    s += float(out["loss_jepa"].item()) * y.size(0)
                    _, preds = model.predict_from_neighbour(mn, ln, tn, y)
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
                f"exact={metrics['val_exact']:.3f}"
            )
        else:
            print(f"epoch {epoch:3d} train={tr:.4f}")

        history.append(metrics)
        if monitor < best - 1e-5:
            best = monitor
            bad = 0
            torch.save(model.state_dict_bundle(), args.out)
        else:
            bad += 1
            if bad >= args.patience:
                print("early stop")
                break

    summary = {
        "out": str(args.out),
        "best": best,
        "n_pairs": len(train_df),
        "vocab": {"metal": vocab.n_metal, "linker": vocab.n_linker, "topo": vocab.n_topo},
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
