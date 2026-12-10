#!/usr/bin/env python3
"""Smoke Ab28: pairs → JEPA train → generate MOFid (tiny CO2 subset)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
A27 = ROOT / "after_break/ablation_27_chunk_flow"
A28 = ROOT / "after_break/ablation_28_mofid_jepa"
PY = sys.executable
DATA = ROOT / "data/odac_nle150_prop_co2_up_mean_fd"
LAB = ROOT / "after_break/ablation_20_property_flow/labels/mof_labels_ext.csv"


def run(cmd):
    print("+", " ".join(map(str, cmd)))
    subprocess.check_call(cmd)


with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    train_m = td / "mofid_train.csv"
    val_m = td / "mofid_val.csv"
    run(
        [
            PY,
            str(A27 / "build_mofid_table.py"),
            "--csv",
            str(DATA / "train.csv"),
            "--out",
            str(train_m),
            "--prop-col",
            "prop_y",
            "--max-rows",
            "60",
            "--workers",
            "2",
            "--labels",
            str(LAB),
            "--label-prop",
            "co2_up_mean",
        ]
    )
    run(
        [
            PY,
            str(A27 / "build_mofid_table.py"),
            "--csv",
            str(DATA / "val.csv"),
            "--out",
            str(val_m),
            "--prop-col",
            "prop_y",
            "--max-rows",
            "30",
            "--workers",
            "2",
            "--labels",
            str(LAB),
            "--label-prop",
            "co2_up_mean",
        ]
    )
    pairs = td / "pairs.csv"
    run(
        [
            PY,
            str(A28 / "build_jepa_pairs.py"),
            "--mofid-csv",
            str(train_m),
            "--out",
            str(pairs),
            "--k",
            "3",
        ]
    )
    assert len(pd.read_csv(pairs)) >= 10
    ckpt = td / "jepa.pt"
    run(
        [
            PY,
            str(A28 / "train_jepa.py"),
            "--pairs",
            str(pairs),
            "--out",
            str(ckpt),
            "--epochs",
            "8",
            "--batch-size",
            "16",
            "--d-model",
            "64",
            "--min-count",
            "1",
            "--device",
            "cpu",
            "--patience",
            "8",
        ]
    )
    pred = td / "pred.csv"
    run(
        [
            PY,
            str(A28 / "generate_mofid.py"),
            "--ckpt",
            str(ckpt),
            "--queries",
            str(DATA / "queries_test.csv"),
            "--pool-mofid",
            str(train_m),
            "--labels",
            str(LAB),
            "--prop",
            "co2_up_mean",
            "--k",
            "3",
            "--out",
            str(pred),
            "--device",
            "cpu",
        ]
    )
    pr = pd.read_csv(pred)
    assert len(pr) >= 1
    assert pr["pred_mofid"].astype(str).str.contains(";;").all()
    assert pr["assemble_id"].astype(str).str.len().gt(0).any()
    print(pr[["query_mof", "y", "pred_mofid", "assemble_mof"]].head(3).to_string())
    print("SMOKE AB28 OK")
