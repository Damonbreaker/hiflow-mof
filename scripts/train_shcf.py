#!/usr/bin/env python3
"""Train Sequential Halo Chunk Flow (SHCF)."""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/stage3_shcf.yaml")
    ap.add_argument("--halo-cache", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text())
    train = cfg.get("training", {})
    paths = cfg.get("paths", {})
    cache = args.halo_cache or Path(paths.get("halo_cache", "data/halo_train_co2_wc.pt"))
    out = args.out or Path(paths.get("ckpt", "checkpoints/shcf.pt"))
    out.parent.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs or int(train.get("max_epochs", 150))

    cmd = [
        sys.executable, "-m", "hiflow_mof.stage3_shcf.train_seq_phys_cfm",
        "--cache", str(cache),
        "--out", str(out),
        "--epochs", str(epochs),
        "--patience", str(int(train.get("patience", 12))),
        "--device", args.device,
        "--ema", str(float(train.get("ema_decay", 0.999))),
    ]
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


if __name__ == "__main__":
    raise SystemExit(main())
