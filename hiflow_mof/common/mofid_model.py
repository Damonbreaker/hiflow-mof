"""LEMO-style MOFid ↔ property models for Ablation 27.

ODAC has no reliable MOFid (Ab19: ``mofid_ok_fraction≈0``), so we use the
Ab26 reticular recipe as a MOFid stand-in:

    mofid = "{metal_key};;{linker_set};;{topology}"

* **Inverse (LEMO generator slot):** ``y (CO2 uptake) → mofid`` via three
  categorical heads (metal / linker / topology).
* **Forward (LEMO surrogate slot):** ``mofid → y`` via embedding + MLP.

The inverse predictor replaces / precedes neighbour retrieval in Ab27 refine.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


SEP = ";;"


def recipe_to_mofid(metal_key: str, linker_set: str, topology: str) -> str:
    return f"{metal_key}{SEP}{linker_set}{SEP}{topology}"


def mofid_to_recipe(mofid: str) -> tuple[str, str, str]:
    parts = str(mofid).split(SEP)
    if len(parts) != 3:
        raise ValueError(f"bad mofid ({len(parts)} parts): {mofid[:80]}")
    return parts[0], parts[1], parts[2]


@dataclass
class Vocab:
    metal: dict[str, int]
    linker: dict[str, int]
    topo: dict[str, int]
    y_mean: float = 0.0
    y_std: float = 1.0
    unk: str = "<UNK>"

    def encode_field(self, table: dict[str, int], value: str) -> int:
        return table.get(str(value), table[self.unk])

    def decode_field(self, table: dict[str, int], idx: int) -> str:
        inv = {v: k for k, v in table.items()}
        return inv.get(int(idx), self.unk)

    @property
    def n_metal(self) -> int:
        return len(self.metal)

    @property
    def n_linker(self) -> int:
        return len(self.linker)

    @property
    def n_topo(self) -> int:
        return len(self.topo)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metal": self.metal,
            "linker": self.linker,
            "topo": self.topo,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "unk": self.unk,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Vocab":
        return cls(
            metal=dict(d["metal"]),
            linker=dict(d["linker"]),
            topo=dict(d["topo"]),
            y_mean=float(d.get("y_mean", 0.0)),
            y_std=float(d.get("y_std", 1.0)) or 1.0,
            unk=str(d.get("unk", "<UNK>")),
        )


def build_vocab(
    metals: list[str],
    linkers: list[str],
    topos: list[str],
    *,
    y_mean: float,
    y_std: float,
    min_count: int = 2,
    unk: str = "<UNK>",
) -> Vocab:
    def _tab(vals: list[str]) -> dict[str, int]:
        from collections import Counter

        c = Counter(str(v) for v in vals)
        keep = [k for k, n in c.most_common() if n >= min_count]
        table = {unk: 0}
        for k in keep:
            if k not in table:
                table[k] = len(table)
        return table

    return Vocab(
        metal=_tab(metals),
        linker=_tab(linkers),
        topo=_tab(topos),
        y_mean=y_mean,
        y_std=y_std,
        unk=unk,
    )


class InverseMofidNet(nn.Module):
    """y → (metal, linker, topology) — LEMO generator stand-in."""

    def __init__(
        self,
        n_metal: int,
        n_linker: int,
        n_topo: int,
        hidden: int = 256,
        y_bins: int = 32,
    ):
        super().__init__()
        self.y_bins = y_bins
        self.y_mlp = nn.Sequential(
            nn.Linear(1 + y_bins, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.head_metal = nn.Linear(hidden, n_metal)
        self.head_linker = nn.Linear(hidden, n_linker)
        self.head_topo = nn.Linear(hidden, n_topo)

    def _featurize_y(self, y: torch.Tensor) -> torch.Tensor:
        # y: (B,) standardized
        y = y.view(-1, 1)
        # soft histogram bins over [-3, 3]
        centers = torch.linspace(-3, 3, self.y_bins, device=y.device, dtype=y.dtype)
        rbf = torch.exp(-((y - centers) ** 2) / (2 * 0.35**2))
        return torch.cat([y, rbf], dim=-1)

    def forward(self, y: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.y_mlp(self._featurize_y(y))
        return {
            "metal": self.head_metal(h),
            "linker": self.head_linker(h),
            "topo": self.head_topo(h),
        }

    def loss(
        self,
        y: torch.Tensor,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        out = self.forward(y)
        lm = F.cross_entropy(out["metal"], metal_idx)
        ll = F.cross_entropy(out["linker"], linker_idx)
        lt = F.cross_entropy(out["topo"], topo_idx)
        return {
            "loss": lm + ll + lt,
            "loss_metal": lm.detach(),
            "loss_linker": ll.detach(),
            "loss_topo": lt.detach(),
            **out,
        }

    @torch.no_grad()
    def predict(self, y: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.forward(y)
        return {
            "metal": out["metal"].argmax(-1),
            "linker": out["linker"].argmax(-1),
            "topo": out["topo"].argmax(-1),
            "metal_prob": out["metal"].softmax(-1).max(-1).values,
            "linker_prob": out["linker"].softmax(-1).max(-1).values,
            "topo_prob": out["topo"].softmax(-1).max(-1).values,
        }


class ForwardMofidNet(nn.Module):
    """mofid → y — LEMO-style surrogate on recipe tokens."""

    def __init__(
        self,
        n_metal: int,
        n_linker: int,
        n_topo: int,
        emb: int = 64,
        hidden: int = 256,
    ):
        super().__init__()
        self.emb_m = nn.Embedding(n_metal, emb)
        self.emb_l = nn.Embedding(n_linker, emb)
        self.emb_t = nn.Embedding(n_topo, emb)
        self.mlp = nn.Sequential(
            nn.Linear(3 * emb, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        metal_idx: torch.Tensor,
        linker_idx: torch.Tensor,
        topo_idx: torch.Tensor,
    ) -> torch.Tensor:
        h = torch.cat(
            [self.emb_m(metal_idx), self.emb_l(linker_idx), self.emb_t(topo_idx)],
            dim=-1,
        )
        return self.mlp(h).squeeze(-1)


class MofidBundle(nn.Module):
    """Inverse + optional forward, saved together with vocab."""

    def __init__(self, vocab: Vocab, hidden: int = 256, with_forward: bool = True):
        super().__init__()
        self.vocab = vocab
        self.inverse = InverseMofidNet(
            vocab.n_metal, vocab.n_linker, vocab.n_topo, hidden=hidden
        )
        self.forward_net = (
            ForwardMofidNet(vocab.n_metal, vocab.n_linker, vocab.n_topo, hidden=hidden)
            if with_forward
            else None
        )

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        return (y - self.vocab.y_mean) / (self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0)

    def destandardize_y(self, y: torch.Tensor) -> torch.Tensor:
        return y * self.vocab.y_std + self.vocab.y_mean

    @torch.no_grad()
    def predict_mofid(self, y_raw: torch.Tensor) -> list[dict[str, Any]]:
        y = self.standardize_y(y_raw.float())
        pred = self.inverse.predict(y)
        out = []
        for i in range(y.size(0)):
            metal = self.vocab.decode_field(self.vocab.metal, int(pred["metal"][i]))
            linker = self.vocab.decode_field(self.vocab.linker, int(pred["linker"][i]))
            topo = self.vocab.decode_field(self.vocab.topo, int(pred["topo"][i]))
            out.append(
                {
                    "metal_key": metal,
                    "linker_set": linker,
                    "topology": topo,
                    "mofid": recipe_to_mofid(metal, linker, topo),
                    "conf_metal": float(pred["metal_prob"][i]),
                    "conf_linker": float(pred["linker_prob"][i]),
                    "conf_topo": float(pred["topo_prob"][i]),
                }
            )
        return out

    def state_dict_bundle(self) -> dict[str, Any]:
        return {
            "vocab": self.vocab.to_dict(),
            "hidden": self.inverse.y_mlp[0].out_features,
            "with_forward": self.forward_net is not None,
            "inverse": self.inverse.state_dict(),
            "forward": None if self.forward_net is None else self.forward_net.state_dict(),
        }

    @classmethod
    def load_bundle(cls, path: str, map_location: str | torch.device = "cpu") -> "MofidBundle":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        model = cls(vocab, hidden=int(blob.get("hidden", 256)), with_forward=bool(blob.get("with_forward", True)))
        model.inverse.load_state_dict(blob["inverse"])
        if model.forward_net is not None and blob.get("forward") is not None:
            model.forward_net.load_state_dict(blob["forward"])
        return model
