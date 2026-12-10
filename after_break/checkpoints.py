"""Loaders for the sequential (after_break) Part A / Part B runs."""

from __future__ import annotations

from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf

from aligned_pipeline.checkpoints import _latest_checkpoint


def _load_run_from_hparams(run_dir: str | Path, device: torch.device):
    """Instantiate + load the best ``epoch=*.ckpt`` from ``hparams.yaml``.

    Uses ``OmegaConf.load`` rather than Hydra ``compose`` so it also works
    inside a running Hydra app (Part B loads Part A from ``diffcsp/run.py``).
    """
    run_dir = Path(run_dir).resolve()
    hparams = run_dir / "hparams.yaml"
    if not hparams.is_file():
        raise FileNotFoundError(f"{hparams} not found")
    cfg = OmegaConf.load(hparams)
    checkpoint = _latest_checkpoint(run_dir)
    model = hydra.utils.instantiate(
        cfg.model,
        optim=cfg.optim,
        data=cfg.data,
        logging=cfg.logging,
        _recursive_=False,
    )
    # TrainableMPNNPrior / Fairchem encoders build backbone weights only in
    # materialize(). Stage-2 ckpts store those keys; load before materialize
    # raises "Unexpected key(s) ... crystal_encoder.impl.backbone.*".
    if hasattr(model, "crystal_encoder"):
        model.crystal_encoder.materialize(device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    # strict=False: allow joint prior_pool=attn (new AttentionNodePool) and
    # minor encoder buffer renames across fairchem builds.
    incompatible = model.load_state_dict(payload["state_dict"], strict=False)
    missing = list(getattr(incompatible, "missing_keys", []) or [])
    unexpected = list(getattr(incompatible, "unexpected_keys", []) or [])
    if missing or unexpected:
        print(
            f"[load_prior] {checkpoint.name}: "
            f"missing={len(missing)} unexpected={len(unexpected)} "
            f"(strict=False)",
            flush=True,
        )
    lattice_scaler = run_dir / "lattice_scaler.pt"
    if not lattice_scaler.is_file():
        raise FileNotFoundError(f"lattice_scaler.pt is required in {run_dir}")
    model.lattice_scaler = torch.load(
        lattice_scaler, map_location=device, weights_only=False
    )
    model.to(device).eval()
    return model, cfg, checkpoint


def load_prior_run(run_dir: str | Path, device: torch.device):
    """Load a trained sequential Part A prior (``UMAGlobalPrior`` or subclass).

    Ablation-15 ``TrainableMPNNPrior`` subclasses ``UMAGlobalPrior`` and is
    valid for joint Stage-2+3 training.
    """
    from after_break.seq_prior import UMAGlobalPrior

    model, cfg, checkpoint = _load_run_from_hparams(run_dir, device)
    if not isinstance(model, UMAGlobalPrior):
        raise TypeError(
            f"{checkpoint} contains {model.__class__.__name__}, "
            "not a UMAGlobalPrior (or TrainableMPNNPrior) prior"
        )
    return model, cfg, checkpoint


def load_seq_flow_run(run_dir: str | Path, device: torch.device):
    """Load a trained sequential Part B (``UMASequentialFlow``) run."""
    model, cfg, checkpoint = _load_run_from_hparams(run_dir, device)
    if model.__class__.__name__ != "UMASequentialFlow":
        raise TypeError(
            f"{checkpoint} contains {model.__class__.__name__}, "
            "not UMASequentialFlow"
        )
    return model, cfg, checkpoint
