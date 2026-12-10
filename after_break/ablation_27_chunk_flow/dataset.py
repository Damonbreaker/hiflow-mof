"""Chunk dataset + collate for Ablation 27."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from chunks import Chunk, dict_to_chunk


def interface_freeze_mask(rel: np.ndarray, frac: float = 0.25) -> np.ndarray:
    """Freeze the farthest ``frac`` of atoms from the chunk centroid (interfaces)."""
    n = rel.shape[0]
    if n < 4 or frac <= 0:
        return np.zeros(n, dtype=bool)
    d = np.linalg.norm(rel, axis=1)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-d)
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


class ChunkDataset(Dataset):
    def __init__(
        self,
        cache_path: str | Path,
        *,
        y_mean: float = 0.0,
        y_std: float = 1.0,
        freeze_frac: float = 0.0,
        kinds: tuple[int, ...] | None = None,
    ):
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.rows: list[dict[str, Any]] = blob["chunks"]
        self.meta = blob.get("meta", {})
        self.y_mean = float(y_mean)
        self.y_std = float(y_std) if abs(y_std) > 1e-8 else 1.0
        self.freeze_frac = float(freeze_frac)
        self.kinds = set(kinds) if kinds is not None else None
        if self.kinds is not None:
            self.indices = [i for i, r in enumerate(self.rows) if int(r["kind"]) in self.kinds]
        else:
            self.indices = list(range(len(self.rows)))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[self.indices[idx]]
        ch = dict_to_chunk(r)
        y = ch.y
        if np.isfinite(y):
            y_std = (y - self.y_mean) / self.y_std
        else:
            y_std = 0.0
        freeze = interface_freeze_mask(ch.rel, self.freeze_frac)
        return {
            "atom_types": torch.as_tensor(ch.atom_types, dtype=torch.long),
            "rel": torch.as_tensor(ch.rel, dtype=torch.float32),
            "kind": int(ch.kind),
            "y": float(y_std),
            "freeze": torch.as_tensor(freeze, dtype=torch.bool),
            "material_id": ch.material_id,
            "sbu_index": int(ch.sbu_index),
            "n": int(ch.n),
        }


def collate_chunks(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    atom_types = torch.cat([b["atom_types"] for b in batch], dim=0)
    rel = torch.cat([b["rel"] for b in batch], dim=0)
    freeze = torch.cat([b["freeze"] for b in batch], dim=0)
    num_atoms = torch.tensor([b["n"] for b in batch], dtype=torch.long)
    kind = torch.tensor([b["kind"] for b in batch], dtype=torch.long)
    y = torch.tensor([b["y"] for b in batch], dtype=torch.float32)
    batch_idx = torch.repeat_interleave(torch.arange(len(batch)), num_atoms)
    return {
        "atom_types": atom_types,
        "rel": rel,
        "freeze": freeze,
        "num_atoms": num_atoms,
        "kind": kind,
        "y": y,
        "batch": batch_idx,
        "material_id": [b["material_id"] for b in batch],
        "sbu_index": [b["sbu_index"] for b in batch],
    }


def chunk_to_batch(
    ch: Chunk,
    *,
    y_mean: float = 0.0,
    y_std: float = 1.0,
    freeze_frac: float = 0.0,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    y = ch.y
    y_std_v = (y - y_mean) / (y_std if abs(y_std) > 1e-8 else 1.0) if np.isfinite(y) else 0.0
    freeze = interface_freeze_mask(ch.rel, freeze_frac)
    b = {
        "atom_types": torch.as_tensor(ch.atom_types, dtype=torch.long, device=device),
        "rel": torch.as_tensor(ch.rel, dtype=torch.float32, device=device),
        "freeze": torch.as_tensor(freeze, dtype=torch.bool, device=device),
        "num_atoms": torch.tensor([ch.n], dtype=torch.long, device=device),
        "kind": torch.tensor([ch.kind], dtype=torch.long, device=device),
        "y": torch.tensor([y_std_v], dtype=torch.float32, device=device),
        "batch": torch.zeros(ch.n, dtype=torch.long, device=device),
    }
    return b
