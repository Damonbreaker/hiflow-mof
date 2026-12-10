"""Chunk CFM = CrystalFlow pipeline stripped of lattice; neighbour-start capable.

Train / sample only:
  - local relative Cartesian coords
  - atom types (CE head; optional)

Lattice is NEVER predicted here — use inherit neighbour cell or CellLatticeHead.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from chunk_net import ChunkCSPNet, MAX_ATOMIC_NUM


@dataclass
class FlowConfig:
    hidden: int = 128
    layers: int = 4
    time_dim: int = 64
    cond_dim: int = 1
    sigma: float = 1.0
    lr: float = 1e-3
    weight_decay: float = 1e-5
    predict_types: bool = True
    type_loss_weight: float = 0.5
    # noise: x0~N(0,σ²) → x1 (classic CrystalFlow)
    # neighbour: x0 = start_rel (+ small noise) → x1 = target (polish)
    train_start: str = "neighbour"  # noise | neighbour


class ChunkFlow(nn.Module):
    """CrystalFlow-style CFM on SBU chunks — coords (+ types), no lattice."""

    def __init__(self, cfg: FlowConfig | None = None):
        super().__init__()
        self.cfg = cfg or FlowConfig()
        self.net = ChunkCSPNet(
            hidden=self.cfg.hidden,
            layers=self.cfg.layers,
            time_dim=self.cfg.time_dim,
            cond_dim=self.cfg.cond_dim,
            predict_types=self.cfg.predict_types,
        )

    def _cond(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if self.cfg.cond_dim <= 0:
            return None
        y = batch.get("y")
        if y is None:
            return torch.zeros(
                batch["num_atoms"].size(0), self.cfg.cond_dim, device=batch["rel"].device
            )
        y = y.view(-1, 1)
        if y.size(-1) < self.cfg.cond_dim:
            pad = torch.zeros(
                y.size(0), self.cfg.cond_dim - y.size(-1), device=y.device, dtype=y.dtype
            )
            y = torch.cat([y, pad], dim=-1)
        return y[:, : self.cfg.cond_dim]

    def forward_loss(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        rel_1 = batch["rel"]  # target
        num_atoms = batch["num_atoms"]
        B = num_atoms.size(0)
        device = rel_1.device
        times = torch.rand(B, device=device)
        t_nodes = torch.repeat_interleave(times, num_atoms)

        if self.cfg.train_start == "neighbour" and batch.get("rel_start") is not None:
            # neighbour (or noisy neighbour) as x0 — matches inference
            rel_0 = batch["rel_start"]
        else:
            rel_0 = torch.randn_like(rel_1) * self.cfg.sigma

        rel_t = (1.0 - t_nodes)[:, None] * rel_0 + t_nodes[:, None] * rel_1
        target_v = rel_1 - rel_0

        # types along path: use target types as conditioning (CrystalFlow often uses noisy types;
        # for refine we keep neighbour types as input atom_types when provided)
        atom_types_in = batch.get("atom_types_start", batch["atom_types"])

        out = self.net(
            atom_types=atom_types_in,
            rel=rel_t,
            num_atoms=num_atoms,
            times=times,
            kind=batch["kind"],
            cond=self._cond(batch),
            node2graph=batch.get("batch"),
        )
        pred_v = out["coord"]
        freeze = batch.get("freeze")
        if freeze is not None and freeze.any():
            w = (~freeze).float()
            denom = w.sum().clamp_min(1.0)
            loss_coord = ((pred_v - target_v).square().sum(-1) * w).sum() / denom
        else:
            loss_coord = F.mse_loss(pred_v, target_v)

        loss = loss_coord
        loss_type = torch.tensor(0.0, device=device)
        if self.cfg.predict_types and "type_logits" in out:
            # supervise toward *target* types
            logits = out["type_logits"]
            tgt = batch["atom_types"].clamp(0, MAX_ATOMIC_NUM)
            if freeze is not None and freeze.any():
                w = (~freeze).float()
                ce = F.cross_entropy(logits, tgt, reduction="none")
                loss_type = (ce * w).sum() / w.sum().clamp_min(1.0)
            else:
                loss_type = F.cross_entropy(logits, tgt)
            loss = loss + self.cfg.type_loss_weight * loss_type

        return {
            "loss": loss,
            "loss_coord": loss_coord.detach(),
            "loss_type": loss_type.detach() if torch.is_tensor(loss_type) else loss_type,
        }

    @torch.no_grad()
    def sample(
        self,
        batch: dict[str, torch.Tensor],
        n_steps: int = 50,
        sigma: float | None = None,
        start_rel: torch.Tensor | None = None,
        start_types: torch.Tensor | None = None,
        noise_scale: float = 0.3,
        resample_types: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Euler from neighbour (or noise) → refined coords (+ optional types).

        Returns (rel, atom_types).
        """
        num_atoms = batch["num_atoms"]
        device = batch["atom_types"].device
        sigma = self.cfg.sigma if sigma is None else float(sigma)

        if start_rel is None:
            rel = torch.randn(batch["atom_types"].size(0), 3, device=device) * sigma
        else:
            rel = start_rel + noise_scale * torch.randn_like(start_rel) * sigma

        types = (
            start_types.clone()
            if start_types is not None
            else batch["atom_types"].clone()
        )

        freeze = batch.get("freeze")
        rel_frozen = rel.clone() if freeze is not None else None
        types_frozen = types.clone() if freeze is not None else None

        dt = 1.0 / max(int(n_steps), 1)
        for s in range(n_steps):
            t = torch.full((num_atoms.size(0),), s * dt, device=device)
            out = self.net(
                atom_types=types,
                rel=rel,
                num_atoms=num_atoms,
                times=t,
                kind=batch["kind"],
                cond=self._cond(batch),
                node2graph=batch.get("batch"),
            )
            rel = rel + dt * out["coord"]
            if resample_types and "type_logits" in out and self.cfg.predict_types:
                types = out["type_logits"].argmax(dim=-1)
            if freeze is not None:
                rel = torch.where(freeze[:, None], rel_frozen, rel)
                if types_frozen is not None:
                    types = torch.where(freeze, types_frozen, types)
        return rel, types

    def state_dict_bundle(self) -> dict[str, Any]:
        return {"cfg": asdict(self.cfg), "state_dict": self.state_dict()}

    @classmethod
    def load_bundle(cls, path: str, map_location="cpu") -> "ChunkFlow":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        cfg = FlowConfig(**blob["cfg"])
        model = cls(cfg)
        model.load_state_dict(blob["state_dict"])
        return model
