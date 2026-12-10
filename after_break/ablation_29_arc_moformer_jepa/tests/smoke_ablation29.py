#!/usr/bin/env python3
"""Smoke Ab29: ARC table → pairs → MOFormer-JEPA → generate MOFid."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
A29 = HERE.parent
ROOT = A29.parents[1]
PY = sys.executable
ARC = A29 / "data_arc"


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    smoke = A29 / "clouds" / "smoke"
    smoke.mkdir(parents=True, exist_ok=True)
    table = smoke / "mofid_arc_co2_smoke.csv"
    pairs_tr = smoke / "jepa_pairs_train.csv"
    pairs_va = smoke / "jepa_pairs_val.csv"
    ckpt = smoke / "moformer_jepa_smoke.pt"
    pred = smoke / "pred_mofid_smoke.csv"

    run(
        [
            PY,
            str(A29 / "build_arc_mofid_table.py"),
            "--arc-root",
            str(ARC),
            "--out",
            str(table),
            "--max-rows",
            "800",
            "--geo-order",
            "--seed",
            "0",
        ]
    )
    train_csv = table.parent / f"{table.stem}_train.csv"
    val_csv = table.parent / f"{table.stem}_val.csv"
    test_csv = table.parent / f"{table.stem}_test.csv"

    run(
        [
            PY,
            str(A29 / "build_jepa_pairs.py"),
            "--mofid-csv",
            str(train_csv),
            "--out",
            str(pairs_tr),
            "--k",
            "5",
            "--max-true",
            "200",
        ]
    )
    run(
        [
            PY,
            str(A29 / "build_jepa_pairs.py"),
            "--mofid-csv",
            str(val_csv),
            "--out",
            str(pairs_va),
            "--k",
            "5",
            "--max-true",
            "80",
        ]
    )

    pretrain = ROOT / "third_party" / "MOFormer" / "ckpt" / "pretraining" / "model_transformer_14.pth"
    train_cmd = [
        PY,
        str(A29 / "train_jepa.py"),
        "--pairs",
        str(pairs_tr),
        "--val-pairs",
        str(pairs_va),
        "--out",
        str(ckpt),
        "--epochs",
        "3",
        "--batch-size",
        "16",
        "--max-length",
        "64",
        "--patience",
        "3",
        "--device",
        "cpu",
        "--lr",
        "1e-4",
    ]
    if pretrain.is_file():
        train_cmd += ["--pretrained", str(pretrain)]
    else:
        train_cmd += ["--no-pretrained"]
    run(train_cmd)

    run(
        [
            PY,
            str(A29 / "generate_mofid.py"),
            "--ckpt",
            str(ckpt),
            "--queries",
            str(test_csv),
            "--pool-mofid",
            str(train_csv),
            "--k",
            "5",
            "--limit",
            "40",
            "--out",
            str(pred),
            "--device",
            "cpu",
        ]
    )
    print("SMOKE OK", pred)


if __name__ == "__main__":
    main()
