"""CrystalFlow-style conditional flow matching on SBU-chunk relative coords.

Training: sample t ~ U(0,1), x_t = (1-t) x_0 + t x_1, target v = x_1 - x_0.
Sampling: Euler from x_0 ~ N(0, sigma^2) with N steps (atom count fixed per chunk).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from local_net import ChunkCSPNet


@dataclass
class FlowConfig:
    hidden: int = 128
    layers: int = 4
    time_dim: int = 64
    cond_dim: int = 1  # property y (standardized); 0 disables
    sigma: float = 1.0  # noise scale on relative Cartesians (Å)
    lr: float = 1e-3
    weight_decay: float = 1e-5


class ChunkFlow(nn.Module):
    def __init__(self, cfg: FlowConfig | None = None):
        super().__init__()
        self.cfg = cfg or FlowConfig()
        self.net = ChunkCSPNet(
            hidden=self.cfg.hidden,
            layers=self.cfg.layers,
            time_dim=self.cfg.time_dim,
            cond_dim=self.cfg.cond_dim,
        )

    def _cond(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.cfg.cond_dim <= 0:
            return None
        y = batch.get("y")
        if y is None:
            return torch.zeros(batch["num_atoms"].size(0), self.cfg.cond_dim, device=batch["rel"].device)
        y = y.view(-1, 1)
        if y.size(-1) < self.cfg.cond_dim:
            pad = torch.zeros(y.size(0), self.cfg.cond_dim - y.size(-1), device=y.device, dtype=y.dtype)
            y = torch.cat([y, pad], dim=-1)
        return y[:, : self.cfg.cond_dim]

    def forward_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        rel_1 = batch["rel"]
        num_atoms = batch["num_atoms"]
        B = num_atoms.size(0)
        device = rel_1.device
        times = torch.rand(B, device=device)
        t_nodes = torch.repeat_interleave(times, num_atoms)

        noise = torch.randn_like(rel_1) * self.cfg.sigma
        rel_t = (1.0 - t_nodes)[:, None] * noise + t_nodes[:, None] * rel_1
        target = rel_1 - noise

        pred = self.net(
            atom_types=batch["atom_types"],
            rel=rel_t,
            num_atoms=num_atoms,
            times=times,
            kind=batch["kind"],
            cond=self._cond(batch),
            node2graph=batch.get("batch"),
        )
        # Optional: down-weight frozen interface atoms
        freeze = batch.get("freeze")
        if freeze is not None and freeze.any():
            w = (~freeze).float()
            # avoid empty
            denom = w.sum().clamp_min(1.0)
            loss = ((pred - target).square().sum(-1) * w).sum() / denom
        else:
            loss = F.mse_loss(pred, target)
        return {"loss": loss, "loss_coord": loss.detach()}

    @torch.no_grad()
    def sample(
        self,
        batch: dict[str, torch.Tensor],
        n_steps: int = 50,
        sigma: float | None = None,
        start_rel: torch.Tensor | None = None,
        noise_scale: float = 1.0,
    ) -> torch.Tensor:
        """Euler integrate from noise (or noisy start) to t=1.

        If ``start_rel`` is given (neighbour chunk), start from
        ``start_rel + noise_scale * N(0, sigma^2)`` at t≈0 and flow to data —
        RetFlow-style local polish rather than pure generation.
        """
        num_atoms = batch["num_atoms"]
        device = batch["atom_types"].device
        sigma = self.cfg.sigma if sigma is None else float(sigma)
        if start_rel is None:
            rel = torch.randn(batch["atom_types"].size(0), 3, device=device) * sigma
        else:
            rel = start_rel + noise_scale * torch.randn_like(start_rel) * sigma

        freeze = batch.get("freeze")
        rel_frozen = rel.clone() if freeze is not None else None

        dt = 1.0 / max(int(n_steps), 1)
        for s in range(n_steps):
            t = torch.full((num_atoms.size(0),), s * dt, device=device)
            v = self.net(
                atom_types=batch["atom_types"],
                rel=rel,
                num_atoms=num_atoms,
                times=t,
                kind=batch["kind"],
                cond=self._cond(batch),
                node2graph=batch.get("batch"),
            )
            rel = rel + dt * v
            if freeze is not None:
                rel = torch.where(freeze[:, None], rel_frozen, rel)
        return rel

    def state_dict_bundle(self) -> dict[str, Any]:
        return {"cfg": self.cfg.__dict__, "state_dict": self.state_dict()}

    @classmethod
    def load_bundle(cls, path: str, map_location: str | torch.device = "cpu") -> "ChunkFlow":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        cfg = FlowConfig(**blob["cfg"])
        model = cls(cfg)
        model.load_state_dict(blob["state_dict"])
        return model
