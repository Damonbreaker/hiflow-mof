"""Polymer-JEPA adapted to MOFid: neighbour context → predict true embedding.

Paper: context encoder on context view; target/teacher on true graph; MLP
predictor maps s_x (+ condition) → s_y; L2 in embedding space.

Here:
  context view  = neighbour MOFid (one of k=5 property neighbours)
  target view   = true MOF's MOFid (train only)
  condition     = CO2 uptake y* (standardized)
  teacher       = EMA copy of context encoder (stopgrad)
"""
from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mofid_encoder import DecodeHeads, MofidTransformer

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation_27_chunk_flow"))
from mofid_model import Vocab  # noqa: E402


class YCondition(nn.Module):
    def __init__(self, d_model: int, n_bins: int = 32):
        super().__init__()
        self.n_bins = n_bins
        self.mlp = nn.Sequential(
            nn.Linear(1 + n_bins, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y = y.view(-1, 1)
        centers = torch.linspace(-3, 3, self.n_bins, device=y.device, dtype=y.dtype)
        rbf = torch.exp(-((y - centers) ** 2) / (2 * 0.35**2))
        return self.mlp(torch.cat([y, rbf], dim=-1))


class JEPAPredictor(nn.Module):
    """Polymer-JEPA hf: predict target embedding from context + y."""

    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, d_model),
        )

    def forward(self, z_ctx: torch.Tensor, y_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_ctx, y_emb], dim=-1))


class MofidJEPA(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        d_model: int = 128,
        nhead: int = 4,
        layers: int = 3,
        ema: float = 0.996,
    ):
        super().__init__()
        self.vocab = vocab
        self.ema = ema
        self.context = MofidTransformer(vocab, d_model=d_model, nhead=nhead, layers=layers)
        self.teacher = copy.deepcopy(self.context)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.y_cond = YCondition(d_model)
        self.predictor = JEPAPredictor(d_model)
        self.decode = DecodeHeads(d_model, vocab)
        self.d_model = d_model

    @torch.no_grad()
    def update_teacher(self) -> None:
        for p_t, p_s in zip(self.teacher.parameters(), self.context.parameters()):
            p_t.data.mul_(self.ema).add_(p_s.data, alpha=1.0 - self.ema)

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.vocab.y_mean) / (self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0)

    def forward_loss(
        self,
        metal_n: torch.Tensor,
        linker_n: torch.Tensor,
        topo_n: torch.Tensor,
        metal_t: torch.Tensor,
        linker_t: torch.Tensor,
        topo_t: torch.Tensor,
        y: torch.Tensor,
        *,
        decode_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        y_s = self.standardize_y(y)
        z_n = self.context(metal_n, linker_n, topo_n)
        with torch.no_grad():
            z_t = self.teacher(metal_t, linker_t, topo_t)
        z_hat = self.predictor(z_n, self.y_cond(y_s))
        loss_jepa = F.mse_loss(z_hat, z_t)

        # auxiliary: decode true tokens from z_hat (and lightly from z_t for teacher sanity)
        logits = self.decode(z_hat)
        loss_dec = (
            F.cross_entropy(logits["metal"], metal_t)
            + F.cross_entropy(logits["linker"], linker_t)
            + F.cross_entropy(logits["topo"], topo_t)
        )
        loss = loss_jepa + decode_weight * loss_dec
        return {
            "loss": loss,
            "loss_jepa": loss_jepa.detach(),
            "loss_decode": loss_dec.detach(),
            "z_hat": z_hat,
            "z_t": z_t,
            "z_n": z_n,
        }

    @torch.no_grad()
    def predict_from_neighbour(
        self,
        metal_n: torch.Tensor,
        linker_n: torch.Tensor,
        topo_n: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict]]:
        y_s = self.standardize_y(y)
        z_n = self.context(metal_n, linker_n, topo_n)
        z_hat = self.predictor(z_n, self.y_cond(y_s))
        from mofid_encoder import decode_to_mofid

        return z_hat, decode_to_mofid(self.decode, self.vocab, z_hat)

    def state_dict_bundle(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab.to_dict(),
            "d_model": self.d_model,
            "ema": self.ema,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load_bundle(cls, path: str, map_location="cpu") -> "MofidJEPA":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        model = cls(vocab, d_model=int(blob.get("d_model", 128)), ema=float(blob.get("ema", 0.996)))
        model.load_state_dict(blob["state_dict"])
        return model
