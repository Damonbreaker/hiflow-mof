"""Adaptive multi-loss weighters for the joint crystal model.

Implements:
  - CoV-Weighting (Groenendijk et al., arXiv:2009.01717)
  - Simplified LDC-MTL discrepancy control (Xiao et al., arXiv:2502.08585)
  - EMA / REMA / DWEMA (Lakkapragada et al., arXiv:2211.12999)

All warm-start from the original joint static costs
(beta=0.01, cost_lattice=10, cost_natom=1, cost_composition=1,
 flow cost_coord=10, flow cost_lattice=1; when type flow is on,
 flow cost_type=1 as well).
"""

from __future__ import annotations

import math
from typing import Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


LOSS_KEYS_CSP: tuple[str, ...] = (
    "n_loss",
    "lattice_loss",
    "composition_loss",
    "kld_loss",
    "flow_coord_loss",
    "flow_lattice_loss",
)

LOSS_KEYS_DNG: tuple[str, ...] = LOSS_KEYS_CSP + ("flow_type_loss",)

# Backward-compatible alias (CSP six-term set).
LOSS_KEYS = LOSS_KEYS_CSP


def original_joint_base_costs(*, include_type: bool = False) -> Dict[str, float]:
    """Static costs used by joint_perov_100ep / joint_uma_global_flow."""
    costs = {
        "n_loss": 1.0,
        "lattice_loss": 10.0,
        "composition_loss": 1.0,
        "kld_loss": 0.01,
        "flow_coord_loss": 10.0,
        "flow_lattice_loss": 1.0,
    }
    if include_type:
        costs["flow_type_loss"] = 1.0
    return costs


def loss_keys_for_flow(*, pred_type: bool) -> tuple[str, ...]:
    return LOSS_KEYS_DNG if pred_type else LOSS_KEYS_CSP


def normalize_weights(weights: Mapping[str, float], keys: Sequence[str]) -> Dict[str, float]:
    total = sum(float(weights[k]) for k in keys)
    if total <= 0:
        equal = 1.0 / len(keys)
        return {k: equal for k in keys}
    return {k: float(weights[k]) / total for k in keys}


class CoVLossWeighter:
    """Coefficient-of-variation loss weighting (arXiv:2009.01717)."""

    def __init__(
        self,
        keys: Sequence[str] = LOSS_KEYS,
        init_weights: Optional[Mapping[str, float]] = None,
        warmup_steps: int = 200,
        decay: Optional[float] = None,
        eps: float = 1e-8,
    ) -> None:
        self.keys = list(keys)
        self.warmup_steps = int(warmup_steps)
        self.decay = decay
        self.eps = float(eps)
        base = init_weights or original_joint_base_costs()
        self.init_alpha = normalize_weights(base, self.keys)
        self._step = 0
        self._mu_L = {k: None for k in self.keys}
        self._mu_ell = {k: 0.0 for k in self.keys}
        self._M_ell = {k: 0.0 for k in self.keys}
        self._ell_count = {k: 0 for k in self.keys}
        self._last_alpha = dict(self.init_alpha)

    def _update_mean(self, prev, value: float, count: int) -> float:
        if self.decay is not None:
            t = float(self.decay)
            if prev is None:
                return value
            return (1.0 - 1.0 / t) * float(prev) + (1.0 / t) * value
        if prev is None:
            return value
        return (1.0 - 1.0 / count) * float(prev) + (1.0 / count) * value

    @torch.no_grad()
    def update(self, losses: Mapping[str, float]) -> Dict[str, float]:
        self._step += 1
        if self._step <= self.warmup_steps:
            self._last_alpha = dict(self.init_alpha)
            for key in self.keys:
                value = float(losses[key])
                self._mu_L[key] = self._update_mean(
                    self._mu_L[key], value, self._step
                )
            return self._last_alpha

        covs: Dict[str, float] = {}
        for key in self.keys:
            value = float(losses[key])
            mu_prev = self._mu_L[key]
            if mu_prev is None or abs(float(mu_prev)) < self.eps:
                ell = 1.0
            else:
                ell = value / (float(mu_prev) + self.eps)

            self._ell_count[key] += 1
            n = self._ell_count[key]
            mu_ell_prev = self._mu_ell[key]
            self._mu_ell[key] = self._update_mean(mu_ell_prev, ell, n)
            if self.decay is not None:
                t = float(self.decay)
                self._M_ell[key] = (1.0 - 1.0 / t) * self._M_ell[key] + (
                    1.0 / t
                ) * (ell - mu_ell_prev) * (ell - self._mu_ell[key])
            else:
                self._M_ell[key] = (1.0 - 1.0 / n) * self._M_ell[key] + (
                    1.0 / n
                ) * (ell - mu_ell_prev) * (ell - self._mu_ell[key])

            self._mu_L[key] = self._update_mean(mu_prev, value, self._step)
            sigma = max(self._M_ell[key], 0.0) ** 0.5
            mu_ell = abs(self._mu_ell[key]) + self.eps
            covs[key] = sigma / mu_ell

        z = sum(covs.values()) + self.eps
        self._last_alpha = {k: covs[k] / z for k in self.keys}
        return self._last_alpha

    @property
    def alpha(self) -> Dict[str, float]:
        return dict(self._last_alpha)


class EWMALossWeighter:
    """EMA / REMA / DWEMA loss weighting (arXiv:2211.12999).

    Paper update (β on the *current* loss, typically 0.1–0.2):
        tilde{L}_k(t) = β L_k(t) + (1-β) tilde{L}_k(t-1)

    Variants:
      - ema:   λ_k = 1 / tilde{L}_k
      - rema:  λ_k = r_k / tilde{L}_k,  r_k = L_k(t-1)/L_k(t-2)
      - dwema: λ_k = DWA(r)_k / tilde{L}_k

    Adam-style bias correction is applied to tilde{L} for cold start.
    Warmup uses the normalized original joint costs.
    """

    def __init__(
        self,
        keys: Sequence[str] = LOSS_KEYS,
        init_weights: Optional[Mapping[str, float]] = None,
        variant: str = "ema",
        beta: float = 0.1,
        temperature: float = 2.0,
        warmup_steps: int = 200,
        normalize: bool = False,
        eps: float = 1e-8,
    ) -> None:
        self.keys = list(keys)
        self.variant = str(variant).lower()
        if self.variant not in {"ema", "rema", "dwema"}:
            raise ValueError(
                "ewma variant must be one of: ema, rema, dwema "
                f"(got {variant!r})"
            )
        self.beta = float(beta)
        self.temperature = float(temperature)
        self.warmup_steps = int(warmup_steps)
        self.normalize = bool(normalize)
        self.eps = float(eps)
        base = init_weights or original_joint_base_costs()
        # With normalize=False (paper default), warm-start from absolute original
        # joint costs so early steps match the static objective before EMA.
        if self.normalize:
            self.init_alpha = normalize_weights(base, self.keys)
        else:
            self.init_alpha = {k: float(base[k]) for k in self.keys}
        self._step = 0
        self._ema = {k: None for k in self.keys}
        self._prev = {k: None for k in self.keys}
        self._prev2 = {k: None for k in self.keys}
        self._last_alpha = dict(self.init_alpha)

    def _bias_corrected_ema(self, key: str) -> float:
        raw = float(self._ema[key])
        corr = 1.0 - (1.0 - self.beta) ** self._step
        return raw / max(corr, self.eps)

    @torch.no_grad()
    def update(self, losses: Mapping[str, float]) -> Dict[str, float]:
        self._step += 1
        values = {k: float(losses[k]) for k in self.keys}

        for key in self.keys:
            v = values[key]
            if self._ema[key] is None:
                self._ema[key] = v
            else:
                self._ema[key] = self.beta * v + (1.0 - self.beta) * float(
                    self._ema[key]
                )

        if self._step <= self.warmup_steps:
            self._last_alpha = dict(self.init_alpha)
            for key in self.keys:
                self._prev2[key] = self._prev[key]
                self._prev[key] = values[key]
            return self._last_alpha

        rates: Dict[str, float] = {}
        for key in self.keys:
            if self._prev[key] is None or self._prev2[key] is None:
                rates[key] = 1.0
            else:
                rates[key] = float(self._prev[key]) / (
                    float(self._prev2[key]) + self.eps
                )

        raw_lambda: Dict[str, float] = {}
        if self.variant == "ema":
            for key in self.keys:
                raw_lambda[key] = 1.0 / (
                    self._bias_corrected_ema(key) + self.eps
                )
        elif self.variant == "rema":
            for key in self.keys:
                raw_lambda[key] = rates[key] / (
                    self._bias_corrected_ema(key) + self.eps
                )
        else:  # dwema
            logits = [
                rates[k] / max(self.temperature, self.eps) for k in self.keys
            ]
            m = max(logits)
            exps = [math.exp(x - m) for x in logits]
            z = sum(exps) + self.eps
            k_tasks = float(len(self.keys))
            for key, e in zip(self.keys, exps):
                dwa_w = k_tasks * (e / z)
                raw_lambda[key] = dwa_w / (
                    self._bias_corrected_ema(key) + self.eps
                )

        if self.normalize:
            self._last_alpha = normalize_weights(raw_lambda, self.keys)
        else:
            self._last_alpha = dict(raw_lambda)

        for key in self.keys:
            self._prev2[key] = self._prev[key]
            self._prev[key] = values[key]
        return self._last_alpha

    @property
    def alpha(self) -> Dict[str, float]:
        return dict(self._last_alpha)


class LDCLossWeighter(nn.Module):
    """Simplified LDC-MTL weight router (arXiv:2502.08585)."""

    def __init__(
        self,
        keys: Sequence[str] = LOSS_KEYS,
        init_weights: Optional[Mapping[str, float]] = None,
        discrepancy_lambda: float = 0.1,
        use_weighted_discrepancy: bool = True,
    ) -> None:
        super().__init__()
        self.keys = list(keys)
        self.discrepancy_lambda = float(discrepancy_lambda)
        self.use_weighted_discrepancy = bool(use_weighted_discrepancy)
        base = normalize_weights(
            init_weights or original_joint_base_costs(), self.keys
        )
        logits = torch.log(
            torch.tensor(
                [base[k] for k in self.keys], dtype=torch.float32
            ).clamp_min(1e-8)
        )
        self.logits = nn.Parameter(logits)

    def combine(
        self, losses: Mapping[str, torch.Tensor]
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor], torch.Tensor]:
        sigma = F.softmax(self.logits, dim=0)
        weighted_terms = []
        for i, key in enumerate(self.keys):
            weighted_terms.append(sigma[i] * losses[key])
        g = torch.stack(weighted_terms).sum()

        disc = losses[self.keys[0]].new_zeros(())
        for i in range(len(self.keys) - 1):
            left = (
                weighted_terms[i]
                if self.use_weighted_discrepancy
                else losses[self.keys[i]]
            )
            right = (
                weighted_terms[i + 1]
                if self.use_weighted_discrepancy
                else losses[self.keys[i + 1]]
            )
            disc = disc + (left - right).abs()

        total = g + self.discrepancy_lambda * disc
        alpha = {k: sigma[i].detach() for i, k in enumerate(self.keys)}
        return total, alpha, disc.detach()
