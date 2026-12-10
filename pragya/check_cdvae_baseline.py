#!/usr/bin/env python3
"""Smoke-test canonical CDVAE baseline imports (isolated from parent repo cdvae/)."""

from __future__ import annotations

import importlib
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CDVAE_ROOT = ROOT / "baselines" / "cdvae"
GNN_FILE = CDVAE_ROOT / "cdvae" / "pl_modules" / "gnn.py"


def isolate_cdvae_path() -> None:
    if not CDVAE_ROOT.is_dir():
        raise SystemExit(f"Missing baseline tree: {CDVAE_ROOT}")
    if not GNN_FILE.is_file():
        raise SystemExit(f"Missing encoder module: {GNN_FILE}")
    # Do not merge with parent-repo cdvae/ (encoder_uma only — no gnn.py).
    sys.path.insert(0, str(CDVAE_ROOT))
    for name in list(sys.modules):
        if name == "cdvae" or name.startswith("cdvae."):
            del sys.modules[name]


def check(mod: str) -> bool:
    try:
        importlib.import_module(mod)
        print(f"  OK  {mod}")
        return True
    except Exception as exc:
        print(f"  FAIL {mod}: {type(exc).__name__}: {exc}")
        return False


def main() -> int:
    print("python:", sys.executable)
    print("CDVAE_ROOT:", CDVAE_ROOT)
    print("gnn.py exists:", GNN_FILE.is_file())
    isolate_cdvae_path()

    print("--- third-party deps ---")
    deps_ok = True
    for mod in [
        "sklearn",
        "sympy",
        "p_tqdm",
        "torch_geometric.nn.models.dimenet",
        "torch_geometric.nn.resolver",
        "torch_sparse",
    ]:
        if not check(mod):
            deps_ok = False

    print("--- cdvae baseline modules ---")
    modules_ok = True
    for mod in [
        "cdvae.common.data_utils",
        "cdvae.pl_modules.gnn",
    ]:
        if not check(mod):
            modules_ok = False

    print("--- DimeNetPlusPlusWrap ---")
    try:
        from cdvae.pl_modules.gnn import DimeNetPlusPlusWrap

        print("  OK  DimeNetPlusPlusWrap", DimeNetPlusPlusWrap)
    except Exception as exc:
        print(f"  FAIL DimeNetPlusPlusWrap: {type(exc).__name__}: {exc}")
        traceback.print_exc()
        return 1

    if not deps_ok:
        print("\nInstall missing deps:")
        print("  bash pragya/install_offline_missing.sh")
        return 1
    if not modules_ok:
        return 1
    print("\nCDVAE baseline import chain OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
