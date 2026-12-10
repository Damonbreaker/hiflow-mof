"""Halo-chunk cache dataset + dense padded collate (Ab32).

Cache file (torch.save): {"chunks": [sample_dict, ...], "meta": {...}}; see halo.sample_dict.
Node order inside a sample: active atoms first, then halo atoms, then padding.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


class HaloChunkDataset(Dataset):
    def __init__(
        self,
        cache_path: str | Path,
        *,
        y_mean: float | None = None,
        y_std: float | None = None,
        limit: int = 0,
        kinds: tuple[int, ...] | None = None,
    ):
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.meta: dict = blob.get("meta", {})
        rows = blob["chunks"]
        if kinds is not None:
            rows = [r for r in rows if int(r["kind"]) in kinds]
        if limit and limit > 0:
            rows = rows[: int(limit)]
        self.rows = rows
        self.y_mean = float(self.meta.get("y_mean", 0.0) if y_mean is None else y_mean)
        ys = float(self.meta.get("y_std", 1.0) if y_std is None else y_std)
        self.y_std = ys if abs(ys) > 1e-8 else 1.0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict[str, Any]:
        r = self.rows[i]
        y = float(r["y"])
        r = dict(r)
        r["y_std"] = (y - self.y_mean) / self.y_std if np.isfinite(y) else 0.0
        return r


def collate_halo(items: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Pad (active + halo) to a dense (B, N) batch. ``y`` is the standardised target (item['y_std'])."""
    B = len(items)
    n_act = [int(np.asarray(it["z"]).shape[0]) for it in items]
    n_hal = [int(np.asarray(it["hz"]).shape[0]) for it in items]
    N = max(a + h for a, h in zip(n_act, n_hal))
    z = torch.zeros(B, N, dtype=torch.long)
    x = torch.zeros(B, N, 3, dtype=torch.float32)
    valid = torch.zeros(B, N, dtype=torch.bool)
    is_halo = torch.zeros(B, N, dtype=torch.bool)
    for b, it in enumerate(items):
        a, h = n_act[b], n_hal[b]
        z[b, :a] = torch.as_tensor(np.asarray(it["z"], dtype=np.int64))
        x[b, :a] = torch.as_tensor(np.asarray(it["x"], dtype=np.float32))
        if h:
            z[b, a : a + h] = torch.as_tensor(np.asarray(it["hz"], dtype=np.int64))
            x[b, a : a + h] = torch.as_tensor(np.asarray(it["hx"], dtype=np.float32))
            is_halo[b, a : a + h] = True
        valid[b, : a + h] = True
    return {
        "z": z,
        "x": x,
        "valid": valid,
        "is_halo": is_halo,
        "n_active": torch.tensor(n_act, dtype=torch.long),
        "kind": torch.tensor([int(it["kind"]) for it in items], dtype=torch.long),
        "y": torch.tensor([float(it.get("y_std", 0.0)) for it in items], dtype=torch.float32),
    }


def to_device(batch: dict[str, torch.Tensor], device) -> dict[str, torch.Tensor]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
