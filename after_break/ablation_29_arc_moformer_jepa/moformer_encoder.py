"""MOFormer Transformer encoder wrapper (Cao et al. JACS 2023).

Uses vendored ``third_party/MOFormer`` architecture + optional SSL pretrained
weights. Returns CLS token embedding as the JEPA view representation.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MOFORMER_ROOT = ROOT / "third_party" / "MOFormer"
sys.path.insert(0, str(MOFORMER_ROOT))

from model.transformer import Transformer  # noqa: E402

from mof_tokenizer_lite import MOFTokenizerLite, recipe_to_moformer_mofid  # noqa: E402

DEFAULT_PRETRAIN = MOFORMER_ROOT / "ckpt" / "pretraining" / "model_transformer_14.pth"
DEFAULT_VOCAB = MOFORMER_ROOT / "tokenizer" / "vocab_full.txt"


class MoformerEncoder(nn.Module):
    """Encode MOFid string(s) → (B, d_model) CLS embedding."""

    def __init__(
        self,
        *,
        ntoken: int = 4021,
        d_model: int = 512,
        nhead: int = 8,
        d_hid: int = 512,
        nlayers: int = 6,
        dropout: float = 0.1,
        max_length: int = 128,
        vocab_file: str | Path | None = None,
        pretrained: str | Path | None = DEFAULT_PRETRAIN,
        freeze: bool = False,
    ):
        super().__init__()
        self.max_length = int(max_length)
        self.d_model = d_model
        self.tokenizer = MOFTokenizerLite(vocab_file or DEFAULT_VOCAB, max_length=max_length)
        if self.tokenizer.vocab_size != ntoken:
            # vocab_full.txt is 4021 lines; keep config aligned
            ntoken = self.tokenizer.vocab_size
        self.transformer = Transformer(
            ntoken=ntoken,
            d_model=d_model,
            nhead=nhead,
            d_hid=d_hid,
            nlayers=nlayers,
            dropout=dropout,
        )
        if pretrained and Path(pretrained).is_file():
            self.load_pretrained(pretrained)
        if freeze:
            for p in self.transformer.parameters():
                p.requires_grad_(False)

    def load_pretrained(self, path: str | Path) -> int:
        blob = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(blob, dict) and "state_dict" in blob:
            blob = blob["state_dict"]
        # strip optional prefixes
        cleaned = {}
        for k, v in blob.items():
            nk = k
            for pref in ("module.", "transformer."):
                if nk.startswith(pref) and nk[len(pref) :] in self.transformer.state_dict():
                    nk = nk[len(pref) :]
            cleaned[nk] = v
        ms = self.transformer.state_dict()
        n = 0
        for name, param in cleaned.items():
            if name in ms and ms[name].shape == param.shape:
                ms[name].copy_(param.data if hasattr(param, "data") else param)
                n += 1
        self.transformer.load_state_dict(ms)
        return n

    def tokenize_batch(self, mofids: Sequence[str], device: torch.device) -> torch.Tensor:
        rows = [
            self.tokenizer.encode(
                s, max_length=self.max_length, truncation=True, padding="max_length"
            )
            for s in mofids
        ]
        return torch.tensor(rows, dtype=torch.long, device=device)

    def forward_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """token_ids: (B, L) → (B, d_model) CLS."""
        # Official MOFormer PositionalEncoding assumes seq-first pe buffer but
        # uses batch_first encoder; keep identical call path for weight compat.
        out = self.transformer(token_ids)
        return out[:, 0, :]

    def forward_strings(self, mofids: Sequence[str], device: torch.device | None = None) -> torch.Tensor:
        device = device or next(self.parameters()).device
        return self.forward_tokens(self.tokenize_batch(mofids, device))

    def encode_recipes(
        self,
        metals: Sequence[str],
        linkers: Sequence[str],
        topos: Sequence[str],
        device: torch.device | None = None,
    ) -> torch.Tensor:
        mofids = [recipe_to_moformer_mofid(m, l, t) for m, l, t in zip(metals, linkers, topos)]
        return self.forward_strings(mofids, device=device)


class DecodeHeads(nn.Module):
    """ẑ → metal / linker / topology logits (LEMO generator)."""

    def __init__(self, d_model: int, n_metal: int, n_linker: int, n_topo: int):
        super().__init__()
        self.metal = nn.Linear(d_model, n_metal)
        self.linker = nn.Linear(d_model, n_linker)
        self.topo = nn.Linear(d_model, n_topo)

    def forward(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "metal": self.metal(z),
            "linker": self.linker(z),
            "topo": self.topo(z),
        }
