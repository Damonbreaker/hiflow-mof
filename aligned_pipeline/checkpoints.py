"""Checkpoint loaders shared by preprocessing and end-to-end generation."""

from __future__ import annotations

import os
from pathlib import Path

import hydra
import torch
from hydra import compose, initialize_config_dir


def _latest_checkpoint(run_dir: Path) -> Path:
    checkpoints = list(run_dir.glob("*.ckpt"))
    if not checkpoints:
        raise FileNotFoundError(f"No .ckpt files found in {run_dir}")

    def epoch_key(path: Path) -> tuple[int, float]:
        try:
            epoch = int(path.name.split("-")[0].split("=")[1])
        except (IndexError, ValueError):
            epoch = -1
        return epoch, path.stat().st_mtime

    return max(checkpoints, key=epoch_key)


def _cdvae_project_root() -> Path:
    """Canonical CDVAE clone (GemNet scale JSON lives under this tree)."""
    root = Path(__file__).resolve().parents[1] / "baselines" / "cdvae"
    scale = root / "cdvae" / "pl_modules" / "gemnet" / "gemnet-dT.json"
    if not scale.is_file():
        raise FileNotFoundError(
            f"CDVAE GemNet scale file missing: {scale}. "
            "Expected baselines/cdvae checkout."
        )
    return root


def load_cdvae_run(run_dir: str | Path, device: torch.device):
    """Load CDVAE plus its external lattice/property scalers."""
    # hparams resolve scale_file via ${oc.env:PROJECT_ROOT}/cdvae/.../gemnet-dT.json
    cdvae_root = _cdvae_project_root()
    os.environ["PROJECT_ROOT"] = str(cdvae_root)

    run_dir = Path(run_dir).resolve()
    with initialize_config_dir(
        config_dir=str(run_dir), version_base=None
    ):
        cfg = compose(config_name="hparams")
    model = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )
    checkpoint = _latest_checkpoint(run_dir)
    # PyTorch 2.6+ defaults weights_only=True; PL checkpoints embed PosixPath.
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    model.lattice_scaler = torch.load(
        run_dir / "lattice_scaler.pt",
        map_location=device,
        weights_only=False,
    )
    property_scaler = run_dir / "prop_scaler.pt"
    if property_scaler.exists():
        model.scaler = torch.load(
            property_scaler, map_location=device, weights_only=False
        )
    model.to(device).eval()
    return model, cfg, checkpoint


def load_crystalflow_run(run_dir: str | Path, device: torch.device):
    """Load CrystalFlow/joint model from its full saved Hydra configuration."""
    run_dir = Path(run_dir).resolve()
    with initialize_config_dir(
        config_dir=str(run_dir), version_base="1.3"
    ):
        cfg = compose(config_name="hparams")
    checkpoint = _latest_checkpoint(run_dir)
    model = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    lattice_scaler = run_dir / "lattice_scaler.pt"
    if lattice_scaler.exists():
        model.lattice_scaler = torch.load(
            lattice_scaler, map_location=device, weights_only=False
        )
    model.to(device).eval()
    return model, cfg, checkpoint


def load_joint_run(run_dir: str | Path, device: torch.device):
    """Load and validate a jointly trained UMA/global-head/flow run."""
    model, cfg, checkpoint = load_crystalflow_run(run_dir, device)
    if model.__class__.__name__ != "JointUMAGlobalFlow":
        raise TypeError(
            f"{checkpoint} contains {model.__class__.__name__}, "
            "not JointUMAGlobalFlow"
        )
    if model.lattice_scaler is None:
        raise FileNotFoundError(
            f"lattice_scaler.pt is required beside {checkpoint.name}"
        )
    return model, cfg, checkpoint

