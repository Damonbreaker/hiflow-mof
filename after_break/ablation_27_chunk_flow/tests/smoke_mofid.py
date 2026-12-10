#!/usr/bin/env python3
"""Smoke: build tiny MOFid table → train inverse y→mofid → predict.

  python after_break/ablation_27_chunk_flow/tests/smoke_mofid.py
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
ABL = Path(__file__).resolve().parents[1]
PY = sys.executable
DATA = ROOT / "data/odac_nle150_prop_co2_up_mean_fd"
if not (DATA / "train.csv").is_file():
    DATA = ROOT / "baselines/crystalflow/data/odac_nle150"
    PROP_COL = "energy_total"
    LAB = []
else:
    PROP_COL = "prop_y"
    LAB = [
        "--labels",
        str(ROOT / "after_break/ablation_20_property_flow/labels/mof_labels_ext.csv"),
        "--label-prop",
        "co2_up_mean",
    ]


def run(cmd: list[str]) -> None:
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    train_csv = td / "mofid_train.csv"
    val_csv = td / "mofid_val.csv"
    ckpt = td / "mofid.pt"
    pred = td / "pred.csv"

    run(
        [
            PY,
            str(ABL / "build_mofid_table.py"),
            "--csv",
            str(DATA / "train.csv"),
            "--out",
            str(train_csv),
            "--prop-col",
            PROP_COL,
            "--max-rows",
            "40",
            "--workers",
            "2",
            *LAB,
        ]
    )
    run(
        [
            PY,
            str(ABL / "build_mofid_table.py"),
            "--csv",
            str(DATA / ("val.csv" if (DATA / "val.csv").is_file() else "train.csv")),
            "--out",
            str(val_csv),
            "--prop-col",
            PROP_COL,
            "--max-rows",
            "20",
            "--workers",
            "2",
            *LAB,
        ]
    )
    tr = pd.read_csv(train_csv)
    assert int((tr.ok == 1).sum()) >= 5, tr.ok.value_counts().to_dict()
    assert "mofid" in tr.columns

    run(
        [
            PY,
            str(ABL / "train_mofid_predictor.py"),
            "--train",
            str(train_csv),
            "--val",
            str(val_csv),
            "--out",
            str(ckpt),
            "--epochs",
            "15",
            "--batch-size",
            "16",
            "--hidden",
            "64",
            "--min-count",
            "1",
            "--device",
            "cpu",
            "--patience",
            "15",
        ]
    )
    assert ckpt.is_file()
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    assert "inverse" in blob and "vocab" in blob

    qpath = DATA / "queries_test.csv"
    if not qpath.is_file():
        qpath = DATA / "test.csv"
    run(
        [
            PY,
            str(ABL / "predict_mofid.py"),
            "--ckpt",
            str(ckpt),
            "--queries",
            str(qpath),
            "--out",
            str(pred),
            "--prop",
            "co2_up_mean",
            *(
                ["--labels", str(ROOT / "after_break/ablation_20_property_flow/labels/mof_labels_ext.csv")]
                if (ROOT / "after_break/ablation_20_property_flow/labels/mof_labels_ext.csv").is_file()
                else []
            ),
        ]
    )
    pr = pd.read_csv(pred).head(20)
    assert int(pr.ok.sum()) >= 1
    assert pr.loc[pr.ok == 1, "mofid"].astype(str).str.contains(";;").all()
    print(pr[["mof_name", "y", "mofid"]].head(3).to_string())
    print("SMOKE MOFID OK")
