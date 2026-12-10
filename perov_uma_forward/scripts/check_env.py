"""Verify this pack's Python environment before running the pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import isolate_pack  # noqa: E402

PACK_ROOT = isolate_pack()

print(f"pack root: {PACK_ROOT}")
print(f"python:    {sys.executable}")
print(f"conf:      {(PACK_ROOT / 'conf' / 'config.yaml').is_file()}")
print(f"data:      {(PACK_ROOT / 'data' / 'perov_5' / 'train.csv').is_file()}")

mods = [
    "pandas",
    "hydra",
    "omegaconf",
    "dotenv",
    "torch",
    "torch_geometric",
    "torch_scatter",
    "pymatgen",
    "ase",
    "tqdm",
    "fairchem",
]
missing = []
for name in mods:
    try:
        __import__(name)
        print(f"  OK  {name}")
    except ImportError:
        print(f"  MISSING  {name}")
        missing.append(name)

import cdvae.pl_modules.encoder_uma as enc  # noqa: E402
import diffcsp.common.utils as pack_utils  # noqa: E402

enc_file = Path(enc.__file__).resolve()
utils_file = Path(pack_utils.__file__).resolve()
print(f"encoder:   {enc_file}")
print(f"utils:     {utils_file}")
print(f"PROJECT_ROOT: {pack_utils.PROJECT_ROOT}")

ok = (
    enc_file.is_relative_to(PACK_ROOT)
    and utils_file.is_relative_to(PACK_ROOT)
    and pack_utils.PROJECT_ROOT == PACK_ROOT
    and hasattr(enc, "UMA_CHANNEL_DIM")
)
if not ok:
    print("\nERROR: imports must come from this pack only.")
    print("Sync bootstrap.py and scripts/ from the latest perov_uma_forward/")
    raise SystemExit(1)

if missing:
    print("\nInstall missing packages (see requirements.txt and README.md).")
    raise SystemExit(1)

print("\nEnvironment OK for perov_uma_forward.")
