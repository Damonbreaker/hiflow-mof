#!/usr/bin/env python3
"""Smoke Ab30 dual-enc on tiny Ab29 smoke pairs if present, else build micro set."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
A30 = HERE.parent
A29 = A30.parent / "ablation_29_arc_moformer_jepa"
ROOT = A30.parents[1]
PY = sys.executable


def run(cmd):
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def main():
    smoke = A30 / "clouds" / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    # prefer Ab29 smoke pairs
    pairs = A29 / "clouds" / "smoke" / "jepa_pairs_train.csv"
    val = A29 / "clouds" / "smoke" / "jepa_pairs_val.csv"
    if not pairs.is_file():
        # use first rows of real pairs if smoke missing
        pairs = A29 / "labels" / "jepa_pairs_train_co2_wc.csv"
        val = A29 / "labels" / "jepa_pairs_val_co2_wc.csv"
        assert pairs.is_file(), "need Ab29 pairs"
        import pandas as pd

        tr = pd.read_csv(pairs).head(800)
        va = pd.read_csv(val).head(200) if val.is_file() else tr.tail(200)
        pairs = smoke / "pairs_train.csv"
        val = smoke / "pairs_val.csv"
        tr.to_csv(pairs, index=False)
        va.to_csv(val, index=False)

    ckpt = smoke / "dual_smoke.pt"
    pred = smoke / "pred_smoke.csv"
    pre = ROOT / "third_party" / "MOFormer" / "ckpt" / "pretraining" / "model_transformer_14.pth"
    cmd = [
        PY, str(A30 / "train_dual.py"),
        "--pairs", str(pairs), "--val-pairs", str(val),
        "--out", str(ckpt), "--epochs", "2", "--batch-size", "16",
        "--max-length", "48", "--patience", "2", "--device", "cpu",
        "--num-workers", "0", "--no-amp",
        "--lr-cls", "3e-4", "--w-ce", "2.0", "--w-direct", "3.0",
        "--w-inv", "0.5", "--w-jepa", "0.25", "--cls-warmup", "1",
        "--inv-path", "direct",
    ]
    if pre.is_file():
        cmd += ["--pretrained", str(pre)]
    else:
        cmd += ["--no-pretrained"]
    run(cmd)

    q = A29 / "clouds" / "smoke" / "mofid_arc_co2_smoke_test.csv"
    pool = A29 / "clouds" / "smoke" / "mofid_arc_co2_smoke_train.csv"
    if not q.is_file():
        q = A29 / "labels" / "mofid_arc_co2_wc_test.csv"
        pool = A29 / "labels" / "mofid_arc_co2_wc_train.csv"
    run([
        PY, str(A30 / "generate_dual.py"),
        "--ckpt", str(ckpt), "--queries", str(q), "--pool-mofid", str(pool),
        "--k", "5", "--limit", "20", "--out", str(pred), "--device", "cpu",
    ])
    print("SMOKE OK", pred)


if __name__ == "__main__":
    main()
