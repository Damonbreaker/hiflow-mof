"""CrystalFlow-style condition for one scalar property.

CrystalFlow expands a scalar with fixed Gaussian basis functions (the same
expansion as cG-SchNet) and concatenates that vector with the structure
code. Total energy is standardized with the ODAC training mean and standard
deviation first, then expanded on ``[-4, 4]``, which covers the training
distribution. The basis weights are fixed.
"""

from __future__ import annotations

import torch
from torch import nn

from diffcsp.pl_modules.conditioning import GaussianExpansion


class TotalEnergyEmbedding(nn.Module):
    """``[B]`` total energy in eV → ``[B, n_basis]`` Gaussian features."""

    def __init__(
        self,
        mean: float,
        std: float,
        n_basis: int = 50,
        start: float = -4.0,
        stop: float = 4.0,
    ) -> None:
        super().__init__()
        if int(n_basis) < 2:
            raise ValueError(f"n_basis must be at least 2, got {n_basis}")
        if not stop > start:
            raise ValueError(f"Gaussian window must increase, got {start} to {stop}")
        self.out_dim = int(n_basis)
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        self.expansion = GaussianExpansion(float(start), float(stop), int(n_basis))

    def forward(self, energy_total: torch.Tensor) -> torch.Tensor:
        energy = energy_total.reshape(-1).to(dtype=self.mean.dtype, device=self.mean.device)
        standardized = (energy - self.mean) / self.std.clamp_min(1e-6)
        return self.expansion(standardized.unsqueeze(-1))
