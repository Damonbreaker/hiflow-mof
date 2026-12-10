"""Polymer-JEPA on ARC-MOF: neighbour MOFid (MOFormer) → predict true embedding.

  context: k property-neighbour MOFids → MOFormer → z_n
  teacher: EMA(MOFormer) on true MOFid → z*
  predictor: P(z_n, y*) → ẑ ≈ z*
  decode: ẑ → metal / linker / topology (LEMO)
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from mofid_model import Vocab, recipe_to_mofid  # noqa: E402
from moformer_encoder import DecodeHeads, MoformerEncoder  # noqa: E402
from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402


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
    def __init__(self, d_model: int, hidden: int = 512):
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


class MoformerJEPA(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 6,
        d_hid: int = 512,
        max_length: int = 128,
        ema: float = 0.996,
        pretrained: str | Path | None = None,
        freeze_encoder: bool = False,
    ):
        super().__init__()
        self.vocab = vocab
        self.ema = ema
        self.d_model = d_model
        enc_kw = dict(
            d_model=d_model,
            nhead=nhead,
            d_hid=d_hid,
            nlayers=nlayers,
            max_length=max_length,
            pretrained=pretrained,
            freeze=freeze_encoder,
        )
        self.context = MoformerEncoder(**enc_kw)
        self.teacher = copy.deepcopy(self.context)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.y_cond = YCondition(d_model)
        self.predictor = JEPAPredictor(d_model)
        self.decode = DecodeHeads(d_model, vocab.n_metal, vocab.n_linker, vocab.n_topo)

    @torch.no_grad()
    def update_teacher(self) -> None:
        for p_t, p_s in zip(self.teacher.parameters(), self.context.parameters()):
            p_t.data.mul_(self.ema).add_(p_s.data, alpha=1.0 - self.ema)

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        std = self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0
        return (y - self.vocab.y_mean) / std

    def _encode_recipes(
        self,
        encoder: MoformerEncoder,
        metals: list[str],
        linkers: list[str],
        topos: list[str],
    ) -> torch.Tensor:
        return encoder.encode_recipes(metals, linkers, topos)

    def forward_loss_tokens(
        self,
        neigh_tokens: torch.Tensor,
        true_tokens: torch.Tensor,
        y: torch.Tensor,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
        *,
        decode_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        """Fast path: pretokenized (B, L) MOFormer ids."""
        y_s = self.standardize_y(y)
        z_n = self.context.forward_tokens(neigh_tokens)
        with torch.no_grad():
            z_t = self.teacher.forward_tokens(true_tokens)
        z_hat = self.predictor(z_n, self.y_cond(y_s))
        loss_jepa = F.mse_loss(z_hat, z_t)
        logits = self.decode(z_hat)
        loss_dec = (
            F.cross_entropy(logits["metal"], metal_idx)
            + F.cross_entropy(logits["linker"], linker_idx)
            + F.cross_entropy(logits["topo"], topo_idx)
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

    def forward_loss_strings(
        self,
        neigh_metal: list[str],
        neigh_linker: list[str],
        neigh_topo: list[str],
        true_metal: list[str],
        true_linker: list[str],
        true_topo: list[str],
        y: torch.Tensor,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
        *,
        decode_weight: float = 0.5,
    ) -> dict[str, torch.Tensor]:
        y_s = self.standardize_y(y)
        z_n = self._encode_recipes(self.context, neigh_metal, neigh_linker, neigh_topo)
        with torch.no_grad():
            z_t = self._encode_recipes(self.teacher, true_metal, true_linker, true_topo)
        z_hat = self.predictor(z_n, self.y_cond(y_s))
        loss_jepa = F.mse_loss(z_hat, z_t)
        logits = self.decode(z_hat)
        loss_dec = (
            F.cross_entropy(logits["metal"], metal_idx)
            + F.cross_entropy(logits["linker"], linker_idx)
            + F.cross_entropy(logits["topo"], topo_idx)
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
    def predict_from_neighbour_tokens(
        self,
        neigh_tokens: torch.Tensor,
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        y_s = self.standardize_y(y)
        z_n = self.context.forward_tokens(neigh_tokens)
        z_hat = self.predictor(z_n, self.y_cond(y_s))
        return z_hat, decode_to_mofid(self.decode, self.vocab, z_hat)

    @torch.no_grad()
    def predict_from_neighbour_strings(
        self,
        neigh_metal: list[str],
        neigh_linker: list[str],
        neigh_topo: list[str],
        y: torch.Tensor,
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        y_s = self.standardize_y(y)
        z_n = self._encode_recipes(self.context, neigh_metal, neigh_linker, neigh_topo)
        z_hat = self.predictor(z_n, self.y_cond(y_s))
        return z_hat, decode_to_mofid(self.decode, self.vocab, z_hat)

    def state_dict_bundle(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab.to_dict(),
            "d_model": self.d_model,
            "ema": self.ema,
            "max_length": self.context.max_length,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load_bundle(cls, path: str | Path, map_location="cpu") -> "MoformerJEPA":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        model = cls(
            vocab,
            d_model=int(blob.get("d_model", 512)),
            ema=float(blob.get("ema", 0.996)),
            max_length=int(blob.get("max_length", 128)),
            pretrained=None,
        )
        model.load_state_dict(blob["state_dict"])
        return model


def decode_to_mofid(
    heads: DecodeHeads,
    vocab: Vocab,
    z: torch.Tensor,
) -> list[dict[str, Any]]:
    logits = heads(z)
    out = []
    for i in range(z.size(0)):
        mi = int(logits["metal"][i].argmax())
        li = int(logits["linker"][i].argmax())
        ti = int(logits["topo"][i].argmax())
        metal = vocab.decode_field(vocab.metal, mi)
        linker = vocab.decode_field(vocab.linker, li)
        topo = vocab.decode_field(vocab.topo, ti)
        out.append(
            {
                "metal_key": metal,
                "linker_set": linker,
                "topology": topo,
                "mofid": recipe_to_mofid(metal, linker, topo),
                "moformer_mofid": recipe_to_moformer_mofid(metal, linker, topo),
            }
        )
    return out
