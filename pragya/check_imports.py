#!/usr/bin/env python3
"""Report missing Python packages for smoke + Perov-5 joint training."""

from __future__ import annotations

import importlib
import sys

# (import_name, pip_name, required_for)
CHECKS = [
    ("torch", "torch", "core"),
    ("torch_geometric", "torch-geometric", "core"),
    ("torch_scatter", "torch-scatter", "core"),
    ("fairchem", "fairchem-core", "core"),
    ("lightning", "lightning", "core"),
    ("hydra", "hydra-core", "core"),
    ("omegaconf", "omegaconf", "core"),
    ("numpy", "numpy", "core"),
    ("scipy", "scipy", "core"),
    ("pandas", "pandas", "core"),
    ("networkx", "networkx", "core"),
    ("tqdm", "tqdm", "core"),
    ("ase", "ase", "core"),
    ("gemmi", "gemmi", "data"),
    ("pymatgen", "pymatgen", "data"),
    ("pymatgen.core.structure", "pymatgen-core", "data"),
    ("sklearn", "scikit-learn", "data"),
    ("p_tqdm", "p_tqdm", "data"),
    ("pathos", "pathos", "data"),
    ("pyxtal", "pyxtal", "optional-symmetry"),
    ("monty", "monty", "data"),
    ("spglib", "spglib", "data"),
    ("wandb", "wandb", "logging-optional"),
    ("swanlab", "swanlab", "logging-optional"),
    ("einops", "einops", "core"),
]

# Local package imports that exercise the real call chain.
LOCAL = [
    ("aligned_pipeline.joint_model", "joint"),
    ("diffcsp.common.data_utils", "joint"),
    ("cdvae.pl_modules.encoder_uma", "encoder"),
    ("aligned_pipeline.composition", "joint"),
    # Training entrypoint (must import even if swanlab/wandb missing).
    ("diffcsp.run", "train-entry"),
    # CrystalFlow decoder used by joint model (needs einops).
    ("diffcsp.pl_modules.cspnet", "flow-decoder"),
    ("diffcsp.pl_modules.flow", "flow"),
]


def try_import(name: str) -> tuple[bool, str]:
    try:
        importlib.import_module(name)
        return True, ""
    except Exception as exc:  # noqa: BLE001 - report anything that blocks
        return False, f"{type(exc).__name__}: {exc}"


def main() -> int:
    print("python:", sys.executable)
    print("version:", sys.version.replace("\n", " "))
    missing_required = []
    missing_optional = []
    for mod, pip_name, kind in CHECKS:
        ok, err = try_import(mod)
        status = "OK" if ok else "MISS"
        print(f"[{status}] {kind:18s} {mod}  (pip: {pip_name})")
        if not ok:
            print(f"       -> {err}")
            if kind.endswith("optional") or "optional" in kind:
                missing_optional.append((pip_name, err))
            else:
                missing_required.append((pip_name, err))

    print("--- local imports ---")
    local_fail = False
    for mod, kind in LOCAL:
        ok, err = try_import(mod)
        status = "OK" if ok else "MISS"
        print(f"[{status}] {kind:18s} {mod}")
        if not ok:
            local_fail = True
            print(f"       -> {err}")

    if missing_optional:
        print("\nOptional logging packages missing (training should still run):")
        for pip_name, _ in missing_optional:
            print(f"  - {pip_name}")

    if missing_required:
        print("\nInstall offline (example):")
        pkgs = " ".join(sorted({p for p, _ in missing_required}))
        print(
            f'  "$PY" -m pip install --no-index '
            f'--find-links "$PWD/wheels_offline/pragya_missing" {pkgs}'
        )
        return 1
    if local_fail:
        return 1
    print("\nAll required imports OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
