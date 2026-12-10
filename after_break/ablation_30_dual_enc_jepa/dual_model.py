"""Dual-encoder JEPA + supervised MOFid classifier (Ablation 30).

Encoders are TRAINABLE (freeze=False). Only EMA teacher is frozen — that is
standard JEPA, not the Ab29/30 failure mode.

Failure of v1 inverse was JEPA→bridge→decode (exact_inv~0.2%) while CLS decode
worked (exact_cls~80%). Papers that succeed at MOFid generation train a
**generative / supervised map to tokens**, not embedding matching:

  - MOFGPT: GPT decoder fully trained (next-token); MOFormer frozen only as RL value
  - LEMO Agent: LLM generates MOFid; separate Transformer predictors trained, then
    frozen only during the agent search loop

v2 adds **direct inverse** (trainable MOFormer context + y → shared DecodeHeads),
aligned with that supervised generative spirit, while optional JEPA/bridge remains.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
A27 = HERE.parent / "ablation_27_chunk_flow"
sys.path.insert(0, str(A29))
sys.path.insert(0, str(A27))

from mofid_model import Vocab, recipe_to_mofid  # noqa: E402
from moformer_encoder import DecodeHeads, MoformerEncoder  # noqa: E402
from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402


class YCondition(nn.Module):
    def __init__(self, d_model: int, n_bins: int = 32):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(1 + n_bins, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.n_bins = n_bins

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


class Bridge(nn.Module):
    def __init__(self, d_model: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DirectInvMixer(nn.Module):
    """Neighbour embedding + y → latent for DecodeHeads (supervised inverse)."""

    def __init__(self, d_model: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_model),
            nn.SiLU(),
            nn.LayerNorm(d_model),
        )

    def forward(self, z_ctx: torch.Tensor, y_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_ctx, y_emb], dim=-1))


def _ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None) -> torch.Tensor:
    return F.cross_entropy(logits, target, weight=weight)


class DualEncJEPA(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 6,
        d_hid: int = 512,
        max_length: int = 48,
        ema: float = 0.996,
        pretrained: str | Path | None = None,
        freeze_encoders: bool = False,
        linker_weight: torch.Tensor | None = None,
        metal_weight: torch.Tensor | None = None,
        topo_weight: torch.Tensor | None = None,
    ):
        super().__init__()
        self.vocab = vocab
        self.ema = ema
        self.d_model = d_model
        self.freeze_encoders = bool(freeze_encoders)
        enc_kw = dict(
            d_model=d_model,
            nhead=nhead,
            d_hid=d_hid,
            nlayers=nlayers,
            max_length=max_length,
            pretrained=pretrained,
            freeze=self.freeze_encoders,
        )
        # Stream A — JEPA (ctx trainable unless freeze_encoders)
        self.jepa_ctx = MoformerEncoder(**enc_kw)
        self.jepa_teacher = copy.deepcopy(self.jepa_ctx)
        for p in self.jepa_teacher.parameters():
            p.requires_grad_(False)
        self.y_cond = YCondition(d_model)
        self.predictor = JEPAPredictor(d_model)

        # Stream B — classifier
        self.cls_enc = MoformerEncoder(**enc_kw)
        self.decode = DecodeHeads(d_model, vocab.n_metal, vocab.n_linker, vocab.n_topo)

        self.bridge = Bridge(d_model)
        # MOFGPT/LEMO-style supervised inverse (trainable encoder path)
        self.direct_inv = DirectInvMixer(d_model)

        if linker_weight is not None:
            self.register_buffer("w_linker", linker_weight.float())
        else:
            self.w_linker = None
        if metal_weight is not None:
            self.register_buffer("w_metal", metal_weight.float())
        else:
            self.w_metal = None
        if topo_weight is not None:
            self.register_buffer("w_topo", topo_weight.float())
        else:
            self.w_topo = None

    def trainable_param_counts(self) -> dict[str, int]:
        def n(mod):
            return sum(p.numel() for p in mod.parameters() if p.requires_grad)

        return {
            "jepa_ctx": n(self.jepa_ctx),
            "jepa_teacher": n(self.jepa_teacher),
            "cls_enc": n(self.cls_enc),
            "decode": n(self.decode),
            "predictor": n(self.predictor),
            "bridge": n(self.bridge),
            "direct_inv": n(self.direct_inv),
            "freeze_encoders": int(self.freeze_encoders),
        }

    @torch.no_grad()
    def update_teacher(self) -> None:
        for p_t, p_s in zip(self.jepa_teacher.parameters(), self.jepa_ctx.parameters()):
            p_t.data.mul_(self.ema).add_(p_s.data, alpha=1.0 - self.ema)

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        std = self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0
        return (y - self.vocab.y_mean) / std

    def jepa_params(self):
        for m in (self.jepa_ctx, self.y_cond, self.predictor, self.direct_inv):
            yield from m.parameters()

    def cls_params(self):
        for m in (self.cls_enc, self.decode):
            yield from m.parameters()

    def bridge_params(self):
        return self.bridge.parameters()

    def _recipe_ce(self, logits: dict[str, torch.Tensor], metal_idx, linker_idx, topo_idx):
        return (
            _ce(logits["metal"], metal_idx, self.w_metal)
            + _ce(logits["linker"], linker_idx, self.w_linker)
            + _ce(logits["topo"], topo_idx, self.w_topo)
        )

    def forward_loss(
        self,
        neigh_tok: torch.Tensor,
        true_tok: torch.Tensor,
        y: torch.Tensor,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
        *,
        w_jepa: float = 0.25,
        w_ce: float = 2.0,
        w_inv: float = 0.5,
        w_align: float = 0.25,
        w_direct: float = 3.0,
    ) -> dict[str, torch.Tensor]:
        y_s = self.standardize_y(y)
        y_emb = self.y_cond(y_s)

        z_n = self.jepa_ctx.forward_tokens(neigh_tok)
        with torch.no_grad():
            z_t = self.jepa_teacher.forward_tokens(true_tok)
        z_hat = self.predictor(z_n, y_emb)
        loss_jepa = F.mse_loss(z_hat, z_t)

        z_cls = self.cls_enc.forward_tokens(true_tok)
        logits_cls = self.decode(z_cls)
        loss_ce = self._recipe_ce(logits_cls, metal_idx, linker_idx, topo_idx)

        # Direct inverse (paper-aligned supervised map) — main path for exact_inv
        z_dir = self.direct_inv(z_n, y_emb)
        logits_dir = self.decode(z_dir)
        loss_direct = self._recipe_ce(logits_dir, metal_idx, linker_idx, topo_idx)

        # Optional bridge path (kept, down-weighted; was ~0.2% exact)
        z_hat_b = self.bridge(z_hat)
        z_t_b = self.bridge(z_t.detach())
        loss_align = F.mse_loss(z_t_b, z_cls.detach())
        loss_inv = self._recipe_ce(self.decode(z_hat_b), metal_idx, linker_idx, topo_idx)
        loss_inv_t = self._recipe_ce(self.decode(z_t_b), metal_idx, linker_idx, topo_idx)
        loss_inv_total = 0.7 * loss_inv + 0.3 * loss_inv_t

        loss = (
            w_jepa * loss_jepa
            + w_ce * loss_ce
            + w_direct * loss_direct
            + w_inv * loss_inv_total
            + w_align * loss_align
        )
        return {
            "loss": loss,
            "loss_jepa": loss_jepa.detach(),
            "loss_ce": loss_ce.detach(),
            "loss_inv": loss_inv_total.detach(),
            "loss_direct": loss_direct.detach(),
            "loss_align": loss_align.detach(),
            "z_hat": z_hat,
            "z_cls": z_cls,
        }

    @torch.no_grad()
    def predict_recipe(
        self,
        neigh_tok: torch.Tensor,
        y: torch.Tensor,
        *,
        path: str = "direct",
    ) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        """Inverse: neighbours + y → recipe.

        path=direct — trainable mixer (default, MOFGPT/LEMO-style supervised)
        path=bridge — old JEPA→bridge decode
        """
        y_s = self.standardize_y(y)
        y_emb = self.y_cond(y_s)
        z_n = self.jepa_ctx.forward_tokens(neigh_tok)
        z_hat = self.predictor(z_n, y_emb)
        if path == "bridge":
            z_b = self.bridge(z_hat)
            return z_hat, decode_to_mofid(self.decode, self.vocab, z_b)
        z_dir = self.direct_inv(z_n, y_emb)
        return z_hat, decode_to_mofid(self.decode, self.vocab, z_dir)

    @torch.no_grad()
    def classify_tokens(self, true_tok: torch.Tensor) -> list[dict[str, Any]]:
        z = self.cls_enc.forward_tokens(true_tok)
        return decode_to_mofid(self.decode, self.vocab, z)

    def state_dict_bundle(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab.to_dict(),
            "d_model": self.d_model,
            "ema": self.ema,
            "max_length": self.jepa_ctx.max_length,
            "freeze_encoders": self.freeze_encoders,
            "version": 2,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load_bundle(cls, path: str | Path, map_location="cpu") -> "DualEncJEPA":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        model = cls(
            vocab,
            d_model=int(blob.get("d_model", 512)),
            ema=float(blob.get("ema", 0.996)),
            max_length=int(blob.get("max_length", 48)),
            freeze_encoders=bool(blob.get("freeze_encoders", False)),
            pretrained=None,
        )
        model.load_state_dict(blob["state_dict"], strict=False)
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


def build_class_weights(
    indices: list[int],
    n_class: int,
    *,
    max_w: float = 50.0,
    power: float = 0.5,
) -> torch.Tensor:
    counts = torch.zeros(n_class, dtype=torch.float64)
    for i in indices:
        if 0 <= int(i) < n_class:
            counts[int(i)] += 1.0
    counts = counts.clamp(min=1.0)
    w = (counts.sum() / (n_class * counts)).pow(power)
    w = w / w.mean()
    w = w.clamp(max=max_w)
    w[0] = min(float(w[0]), 1.0)
    return w.float()
