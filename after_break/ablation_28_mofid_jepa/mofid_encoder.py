"""LEMO-style Transformer encoder over MOFid / reticular recipe tokens.

Sequence: [CLS] metal_key linker_set topology
(ODAC stand-in: Ab26 recipe string parts, same as Ab27.)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation_27_chunk_flow"))
from mofid_model import Vocab, recipe_to_mofid  # noqa: E402


class MofidTransformer(nn.Module):
    """Encode one MOFid into a pooled embedding (LEMO encoder slot)."""

    def __init__(
        self,
        vocab: Vocab,
        d_model: int = 128,
        nhead: int = 4,
        layers: int = 3,
        dim_ff: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        # token types: 0=CLS, 1=metal, 2=linker, 3=topo
        n_tok = 1 + vocab.n_metal + vocab.n_linker + vocab.n_topo
        self.tok_emb = nn.Embedding(n_tok, d_model)
        self.type_emb = nn.Embedding(4, d_model)
        self.pos_emb = nn.Embedding(4, d_model)  # CLS + 3 fields
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self._metal_off = 1
        self._linker_off = 1 + vocab.n_metal
        self._topo_off = 1 + vocab.n_metal + vocab.n_linker

    def _ids(
        self,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = metal_idx.size(0)
        device = metal_idx.device
        cls = torch.zeros(B, dtype=torch.long, device=device)
        m = metal_idx + self._metal_off
        l = linker_idx + self._linker_off
        t = topo_idx + self._topo_off
        tok = torch.stack([cls, m, l, t], dim=1)  # (B, 4)
        typ = torch.arange(4, device=device).unsqueeze(0).expand(B, -1)
        return tok, typ

    def forward(
        self,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
    ) -> torch.Tensor:
        tok, typ = self._ids(metal_idx, linker_idx, topo_idx)
        pos = torch.arange(4, device=tok.device).unsqueeze(0).expand(tok.size(0), -1)
        x = self.tok_emb(tok) + self.type_emb(typ) + self.pos_emb(pos)
        x = self.encoder(x)
        return self.norm(x[:, 0])  # CLS


class DecodeHeads(nn.Module):
    """ẑ → metal / linker / topology (LEMO generator from embedding)."""

    def __init__(self, d_model: int, vocab: Vocab):
        super().__init__()
        self.metal = nn.Linear(d_model, vocab.n_metal)
        self.linker = nn.Linear(d_model, vocab.n_linker)
        self.topo = nn.Linear(d_model, vocab.n_topo)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "metal": self.metal(z),
            "linker": self.linker(z),
            "topo": self.topo(z),
        }


def encode_batch_from_strings(
    encoder: MofidTransformer,
    vocab: Vocab,
    metals: list[str],
    linkers: list[str],
    topos: list[str],
    device: torch.device,
) -> torch.Tensor:
    m = torch.tensor(
        [vocab.encode_field(vocab.metal, x) for x in metals],
        dtype=torch.long,
        device=device,
    )
    l = torch.tensor(
        [vocab.encode_field(vocab.linker, x) for x in linkers],
        dtype=torch.long,
        device=device,
    )
    t = torch.tensor(
        [vocab.encode_field(vocab.topo, x) for x in topos],
        dtype=torch.long,
        device=device,
    )
    return encoder(m, l, t)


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
            }
        )
    return out
