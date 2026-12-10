"""Ablation 18: full-structure trainable MPNN + property critic.

The encoder sees the live crystal graph (atomic numbers, fractional
coordinates, lattice cell). Heads predict atom count, composition, lattice,
and a scalar property (default: DFT total energy). The property head is the
MOFDiff-style critic used to rank generated candidates by
``|E_hat - e_query|`` without looking at the true CIF.

The head trains on **standardized** ``energy_total`` (same mean/std as the
rest of the ODAC pipeline). Raw eV MSE is ~1e5–1e6 and trips
``max_sane_loss``, which skips every batch and leaves ``val_loss`` unset.
``predict_property`` denormalizes back to eV for ranking vs ``e_query``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from after_break.mpnn_prior import TrainableMPNNPrior
from aligned_pipeline.joint_model import build_mlp

# ODAC N<=150 train set (same defaults as UMAGlobalPrior energy conditioning).
_ODAC_ENERGY_MEAN = -710.1373047201959
_ODAC_ENERGY_STD = 222.73313439663238


class StructureCriticPrior(TrainableMPNNPrior):
    """Trainable MPNN prior with an extra property regression head on ``z``."""

    def __init__(
        self,
        cost_property: float = 1.0,
        property_hidden_dim: int | None = None,
        property_target: str = "energy_total",
        energy_total_mean: float = _ODAC_ENERGY_MEAN,
        energy_total_std: float = _ODAC_ENERGY_STD,
        **kwargs,
    ) -> None:
        super().__init__(
            energy_total_mean=energy_total_mean,
            energy_total_std=energy_total_std,
            **kwargs,
        )
        self.hparams.cost_property = float(cost_property)
        self.hparams.property_target = str(property_target)
        # prop_cond=none skips buffer registration in UMAGlobalPrior; the
        # critic still needs mean/std for standardized regression.
        if not hasattr(self, "energy_total_mean"):
            self.register_buffer(
                "energy_total_mean", torch.tensor(float(energy_total_mean))
            )
        if not hasattr(self, "energy_total_std"):
            self.register_buffer(
                "energy_total_std", torch.tensor(float(energy_total_std))
            )
        hidden = int(property_hidden_dim or self.hparams.hidden_dim)
        self.property_head = build_mlp(
            int(self.hparams.latent_dim),
            hidden,
            int(self.hparams.fc_num_layers),
            1,
        )

    def _property_target_std(self, batch, reference: torch.Tensor) -> torch.Tensor:
        """Standardized total energy ``[B]`` (train target for the critic head)."""
        name = str(self.hparams.property_target)
        if name != "energy_total":
            raise ValueError(
                f"property_target={name!r} is not supported yet "
                "(only energy_total for Ablation 18)"
            )
        return self._energy_total_feature(batch).view(-1).to(
            device=reference.device, dtype=reference.dtype
        )

    def _denorm_energy(self, standardized: torch.Tensor) -> torch.Tensor:
        std = self.energy_total_std.to(
            device=standardized.device, dtype=standardized.dtype
        ).clamp_min(1e-6)
        mean = self.energy_total_mean.to(
            device=standardized.device, dtype=standardized.dtype
        )
        return standardized * std + mean

    def _losses(self, batch, z, mu, logvar, out, *, beta: float):
        stats = super()._losses(batch, z, mu, logvar, out, beta=beta)
        pred_std = self.property_head(z).squeeze(-1)
        target_std = self._property_target_std(batch, pred_std)
        # Ablation 20: crystals without a label (batch.prop_valid False) do not
        # contribute to the property loss. No attribute = every crystal counts.
        valid = getattr(batch, "prop_valid", None)
        if valid is None:
            weight = torch.ones_like(pred_std)
        else:
            weight = valid.to(device=pred_std.device, dtype=pred_std.dtype).view(-1)
        denom = weight.sum().clamp_min(1.0)
        property_loss = (((pred_std - target_std) ** 2) * weight).sum() / denom
        # MAE in property units for logs / tables; loss stays standardized.
        property_mae = (
            (
                (self._denorm_energy(pred_std) - self._denorm_energy(target_std)).abs()
                * weight
            ).sum()
            / denom
        )
        if isinstance(out, dict):
            out["property_pred"] = pred_std
            out["property_pred_eV"] = self._denorm_energy(pred_std)
        stats["property_loss"] = property_loss
        stats["property_mae"] = property_mae
        stats["loss"] = stats["loss"] + float(self.hparams.cost_property) * property_loss
        return stats

    @torch.no_grad()
    def predict_property(self, batch) -> torch.Tensor:
        """``[B]`` total-energy predictions in **eV** (for |ŷ − e_query| ranking)."""
        was_training = self.training
        self.eval()
        try:
            z, _mu, _logvar = self.encode(batch)
            pred_std = self.property_head(z).squeeze(-1)
            return self._denorm_energy(pred_std)
        finally:
            self.train(was_training)
