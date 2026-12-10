"""Dataset wrappers for Ab31 — reuse Ab27 chunk caches."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

A27 = Path(__file__).resolve().parent.parent / "ablation_27_chunk_flow"
sys.path.insert(0, str(A27))
from dataset import ChunkDataset, collate_chunks, interface_freeze_mask  # noqa: E402
from chunks import dict_to_chunk  # noqa: E402


class NeighbourStartChunkDataset(ChunkDataset):
    """Same as Ab27 cache, but adds ``rel_start`` = target + noise (neighbour-start CFM).

    At train time this teaches polish from a near-neighbour state. At refine,
    real neighbour chunk coords are passed as start_rel.
    """

    def __init__(self, *args, start_noise: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_noise = float(start_noise)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = super().__getitem__(idx)
        rel = item["rel"]
        item["rel_start"] = rel + self.start_noise * torch.randn_like(rel)
        item["atom_types_start"] = item["atom_types"].clone()
        return item


def collate_cfm(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    out = collate_chunks(batch)
    if "rel_start" in batch[0]:
        out["rel_start"] = torch.cat([b["rel_start"] for b in batch], dim=0)
    if "atom_types_start" in batch[0]:
        out["atom_types_start"] = torch.cat([b["atom_types_start"] for b in batch], dim=0)
    return out


class LatticePairDataset(Dataset):
    """Rows: y, neigh_params(6), target_params(6) from lattice table CSV/pt."""

    def __init__(self, path: str | Path, y_mean: float = 0.0, y_std: float = 1.0):
        path = Path(path)
        if path.suffix == ".pt":
            blob = torch.load(path, map_location="cpu", weights_only=False)
            self.y = torch.as_tensor(blob["y"], dtype=torch.float32)
            self.neigh = torch.as_tensor(blob["neigh_params"], dtype=torch.float32)
            self.target = torch.as_tensor(blob["target_params"], dtype=torch.float32)
        else:
            import pandas as pd

            df = pd.read_csv(path)
            self.y = torch.tensor(df["y"].astype(float).tolist(), dtype=torch.float32)
            cols_n = [f"n_{c}" for c in ("a", "b", "c", "alpha", "beta", "gamma")]
            cols_t = [f"t_{c}" for c in ("a", "b", "c", "alpha", "beta", "gamma")]
            self.neigh = torch.tensor(df[cols_n].astype(float).values, dtype=torch.float32)
            self.target = torch.tensor(df[cols_t].astype(float).values, dtype=torch.float32)
        self.y_mean = float(y_mean)
        self.y_std = float(y_std) if abs(y_std) > 1e-8 else 1.0

    def __len__(self):
        return int(self.y.numel())

    def __getitem__(self, i):
        y = (self.y[i] - self.y_mean) / self.y_std
        return {"y": y, "neigh_params": self.neigh[i], "target_params": self.target[i]}
