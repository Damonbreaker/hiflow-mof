"""Cell-level lattice head (NOT inside chunk CFM).

Modes used at refine time:
  inherit — keep neighbour lattice (v1 default)
  predict — MLP predicts lengths/angles (absolute or residual Δ)

Chunks never see lattice; only the full cell does.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def cell_to_params(cell: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3x3 cell → lengths (Å), angles (deg)."""
    lengths = np.linalg.norm(cell, axis=1).astype(np.float64)
    # angles
    def ang(i, j):
        a = cell[i] / max(lengths[i], 1e-8)
        b = cell[j] / max(lengths[j], 1e-8)
        c = float(np.clip(np.dot(a, b), -1.0, 1.0))
        return float(np.degrees(np.arccos(c)))

    angles = np.array([ang(1, 2), ang(0, 2), ang(0, 1)], dtype=np.float64)
    return lengths, angles


def _lattice_params_to_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    """Lengths (Å) + angles (deg) → 3×3 cell. DiffCSP-compatible; no import required."""
    try:
        from diffcsp.common.data_utils import lattice_params_to_matrix

        return np.asarray(
            lattice_params_to_matrix(a, b, c, alpha, beta, gamma), dtype=np.float64
        )
    except Exception:
        al, be, ga = np.radians([alpha, beta, gamma])
        cos_a, cos_b, cos_g = np.cos(al), np.cos(be), np.cos(ga)
        sin_g = np.sin(ga)
        v = np.sqrt(
            max(
                1.0
                - cos_a**2
                - cos_b**2
                - cos_g**2
                + 2.0 * cos_a * cos_b * cos_g,
                0.0,
            )
        )
        cell = np.zeros((3, 3), dtype=np.float64)
        cell[0] = [a, 0.0, 0.0]
        cell[1] = [b * cos_g, b * sin_g, 0.0]
        cell[2, 0] = c * cos_b
        cell[2, 1] = c * (cos_a - cos_b * cos_g) / max(sin_g, 1e-12)
        cell[2, 2] = c * v / max(sin_g, 1e-12)
        return cell


def params_to_cell(lengths: np.ndarray, angles: np.ndarray) -> np.ndarray:
    a, b, c = [float(x) for x in lengths]
    al, be, ga = [float(x) for x in angles]
    return _lattice_params_to_matrix(a, b, c, al, be, ga)


class CellLatticeHead(nn.Module):
    """Predict 6 lattice params from y* and optional neighbour lattice.

    residual=True → output = neighbour_params + Δ
    residual=False → absolute params (standardized then denorm)
    """

    def __init__(
        self,
        *,
        hidden: int = 256,
        residual: bool = True,
        y_bins: int = 32,
    ):
        super().__init__()
        self.residual = residual
        self.y_bins = y_bins
        in_dim = 1 + y_bins + 6  # y + RBF + neigh 6
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 6),
        )
        # running stats for absolute mode denorm (set from train)
        self.register_buffer("p_mean", torch.zeros(6))
        self.register_buffer("p_std", torch.ones(6))

    def _featurize(self, y: torch.Tensor, neigh_params: torch.Tensor) -> torch.Tensor:
        # y: (B,) standardized; neigh_params: (B, 6) raw lengths+angles
        y = y.view(-1, 1)
        centers = torch.linspace(-3, 3, self.y_bins, device=y.device, dtype=y.dtype)
        rbf = torch.exp(-((y - centers) ** 2) / (2 * 0.35**2))
        # standardize neighbour params for input stability
        np_s = (neigh_params - self.p_mean) / self.p_std.clamp_min(1e-3)
        return torch.cat([y, rbf, np_s], dim=-1)

    def forward(self, y: torch.Tensor, neigh_params: torch.Tensor) -> torch.Tensor:
        """Return predicted lengths||angles (B, 6) in physical units."""
        h = self.net(self._featurize(y, neigh_params))
        if self.residual:
            return neigh_params + h
        return h * self.p_std + self.p_mean

    def loss(
        self,
        y: torch.Tensor,
        neigh_params: torch.Tensor,
        target_params: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pred = self.forward(y, neigh_params)
        # weight lengths vs angles similarly after std
        tgt_s = (target_params - self.p_mean) / self.p_std.clamp_min(1e-3)
        pred_s = (pred - self.p_mean) / self.p_std.clamp_min(1e-3)
        loss = F.mse_loss(pred_s, tgt_s)
        return {"loss": loss, "pred": pred}

    def state_dict_bundle(self) -> dict[str, Any]:
        return {
            "residual": self.residual,
            "y_bins": self.y_bins,
            "hidden": self.net[0].in_features,  # not ideal; store cfg separately
            "state_dict": self.state_dict(),
            "p_mean": self.p_mean.cpu().tolist(),
            "p_std": self.p_std.cpu().tolist(),
        }

    @classmethod
    def load_bundle(cls, path: str, map_location="cpu") -> "CellLatticeHead":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        hid = int(blob.get("mlp_hidden", blob.get("hidden", 256)))
        model = cls(
            hidden=hid,
            residual=bool(blob.get("residual", True)),
            y_bins=int(blob.get("y_bins", 32)),
        )
        model.load_state_dict(blob["state_dict"])
        return model
