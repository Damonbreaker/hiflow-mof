"""Compact epoch-level reporting for joint UMA--CrystalFlow training."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import torch
from lightning import Callback


class EpochLossSummary(Callback):
    """Print and persist one readable loss summary per completed epoch."""

    _METRICS: tuple[str, ...] = (
        "loss",
        "global_loss",
        "flow_loss",
        "n_loss",
        "lattice_loss",
        "composition_loss",
        "kld_loss",
        "flow_lattice_loss",
        "flow_coord_loss",
        "n_accuracy",
    )

    def __init__(self, metrics: Iterable[str] | None = None) -> None:
        super().__init__()
        self.metrics = tuple(metrics or self._METRICS)
        self._logger = logging.getLogger("metrics")

    @staticmethod
    def _scalar(value) -> float | None:
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                return None
            return float(value.detach().cpu())
        if isinstance(value, (int, float)):
            return float(value)
        return None

    def _emit(self, trainer, prefix: str) -> None:
        if trainer.sanity_checking:
            return
        callback_metrics = trainer.callback_metrics
        values: list[str] = []
        for metric in self.metrics:
            value = self._scalar(callback_metrics.get(f"{prefix}_{metric}"))
            if value is not None:
                values.append(f"{metric}={value:.5g}")
        if values:
            message = (
                f"EPOCH {trainer.current_epoch + 1:04d} | {prefix.upper():5s} | "
                + " | ".join(values)
            )
            print(message, flush=True)
            self._logger.info(message)

    def on_train_epoch_end(self, trainer, pl_module) -> None:
        self._emit(trainer, "train")

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        self._emit(trainer, "val")
