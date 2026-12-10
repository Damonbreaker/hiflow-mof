#!/usr/bin/env python3
"""CPU/GPU micro smoke: Goal2 AR → Goal1 JEPA → Combined AR → generate."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
A30 = HERE.parent
A29 = A30.parent / "ablation_29_arc_moformer_jepa"
ROOT = A30.parents[1]
PY = sys.executable
smoke = A30 / "clouds" / "smoke_staged"
smoke.mkdir(parents=True, exist_ok=True)


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.check_call(cmd, cwd=str(ROOT))


def main():
    src = A29 / "labels" / "jepa_pairs_train_co2_wc.csv"
    val = A29 / "labels" / "jepa_pairs_val_co2_wc.csv"
    assert src.is_file(), "need Ab29 pairs locally"
    tr = pd.read_csv(src).head(600)
    va = pd.read_csv(val).head(150) if val.is_file() else tr.tail(150)
    pairs = smoke / "pairs_train.csv"
    pairs_v = smoke / "pairs_val.csv"
    tr.to_csv(pairs, index=False)
    va.to_csv(pairs_v, index=False)

    g2 = smoke / "goal2_ar.pt"
    g1 = smoke / "goal1_ijepa.pt"
    comb = smoke / "combined_ar.pt"
    vocab = smoke / "vocab_ar.json"
    pre = ROOT / "third_party" / "MOFormer" / "ckpt" / "pretraining" / "model_transformer_14.pth"
    pre_args = ["--pretrained", str(pre)] if pre.is_file() else ["--no-pretrained"]
    device = "cuda" if _cuda() else "cpu"
    amp = ["--amp"] if device == "cuda" else ["--no-amp"]

    run([
        PY, str(A30 / "train_goal2.py"),
        "--pairs", str(pairs), "--val-pairs", str(pairs_v),
        "--out", str(g2), "--vocab-out", str(vocab),
        "--epochs", "2", "--batch-size", "32", "--patience", "2",
        "--device", device, "--num-workers", "0", *pre_args,
    ])
    run([
        PY, str(A30 / "train_goal1.py"),
        "--pairs", str(pairs), "--val-pairs", str(pairs_v),
        "--vocab", str(vocab), "--out", str(g1),
        "--epochs", "2", "--batch-size", "32", "--patience", "2",
        "--device", device, "--num-workers", "0", "--no-amp", *pre_args,
    ])
    run([
        PY, str(A30 / "train_combined_ar.py"),
        "--goal1", str(g1), "--goal2", str(g2),
        "--pairs", str(pairs), "--val-pairs", str(pairs_v),
        "--out", str(comb),
        "--epochs", "4", "--batch-size", "32", "--patience", "4",
        "--bridge-warm", "1",
        "--device", device, "--num-workers", "0", *amp,
    ])
    q = A29 / "labels" / "mofid_arc_co2_wc_test.csv"
    pool = A29 / "labels" / "mofid_arc_co2_wc_train.csv"
    pred = smoke / "pred_combined_ar.csv"
    run([
        PY, str(A30 / "generate_combined_ar.py"),
        "--ckpt", str(comb), "--queries", str(q), "--pool-mofid", str(pool),
        "--limit", "10", "--out", str(pred), "--device", device,
    ])
    print("SMOKE STAGED COMBINED-AR OK", pred)


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    main()
