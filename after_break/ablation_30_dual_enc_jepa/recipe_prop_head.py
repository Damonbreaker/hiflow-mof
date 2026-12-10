"""Tiny recipe -> property head on the FROZEN goal2.enc latent (a fast pre-filter for novel recipe candidates).

``RecipePropHead`` is a 2-layer MLP (512 -> 256 -> 1). Its input is ``goal2.enc(recipe_tokens)`` - the same 512-d
space the Goal1 latent CFM lives in. It is trained on ARC *train* labels only (see train_recipe_prop_head.py)
and used ONLY to order candidate recipes before PORMake. It is deliberately separate from the 3D OOF surrogate
(arc_co2_wc_surrogate.joblib), which stays the independent evaluator of the built CIFs.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class RecipePropHead(nn.Module):
    def __init__(self, in_dim: int = 512, hidden: int = 256, dropout: float = 0.1):
        super().__init__()
        self.in_dim, self.hidden = int(in_dim), int(hidden)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden), nn.GELU(), nn.Dropout(float(dropout)), nn.Linear(self.hidden, 1)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


def enc_fingerprint(goal2) -> dict:
    """Cheap identity of the frozen encoder, so a head is never applied to a different goal2.enc."""
    n, s = 0, 0.0
    for p in goal2.enc.parameters():
        n += p.numel()
        s += float(p.detach().double().abs().sum())
    return {"n_params": int(n), "abs_sum": float(s)}


def fingerprints_match(a: dict, b: dict, rtol: float = 1e-5) -> bool:
    return int(a["n_params"]) == int(b["n_params"]) and math.isclose(
        float(a["abs_sum"]), float(b["abs_sum"]), rel_tol=rtol, abs_tol=1e-6
    )


@torch.no_grad()
def encode_recipes(goal2, recipes: Sequence[tuple[str, str, str]], device: str = "cpu", bs: int = 256) -> torch.Tensor:
    """goal2.enc(recipe tokens) for (metal, linker, topo) tuples -> [n, d] float32 (CPU)."""
    rtok = goal2.recipe_tok
    goal2.eval()
    out = []
    for i in range(0, len(recipes), bs):
        ids = [rtok.encode_recipe(str(m), str(l), str(t)) for m, l, t in recipes[i : i + bs]]
        batch = torch.tensor(ids, dtype=torch.long, device=device)
        out.append(goal2.enc(batch).float().cpu())
    return torch.cat(out, 0) if out else torch.zeros((0, int(goal2.d_model)))


class LoadedHead:
    """Inference wrapper: y_hat (original units) from raw goal2.enc latents or recipe tuples."""

    def __init__(self, blob: dict, device: str = "cpu"):
        self.blob = blob
        self.device = device
        self.model = RecipePropHead(int(blob["in_dim"]), int(blob["hidden"]), 0.0)
        self.model.load_state_dict(blob["state_dict"], strict=True)
        self.model.to(device).eval()
        self.z_mean = blob["z_mean"].float().to(device)
        self.z_std = blob["z_std"].float().to(device).clamp_min(1e-6)
        self.y_mean = float(blob["y_mean"])
        self.y_std = float(blob["y_std"])
        self.metrics = blob.get("metrics", {})

    @torch.no_grad()
    def predict_from_z(self, z: torch.Tensor) -> np.ndarray:
        zn = (z.float().to(self.device) - self.z_mean) / self.z_std
        return (self.model(zn) * self.y_std + self.y_mean).cpu().numpy()

    @torch.no_grad()
    def predict_recipes(self, goal2, recipes: Sequence[tuple[str, str, str]]) -> np.ndarray:
        if not len(recipes):
            return np.zeros(0, dtype=np.float32)
        dev = next(goal2.parameters()).device
        z = encode_recipes(goal2, list(recipes), device=str(dev))
        return self.predict_from_z(z)


def load_head(path: str | Path, goal2=None, device: str = "cpu", strict: bool = True) -> LoadedHead:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if blob.get("stage") != "recipe_prop_head":
        raise SystemExit(f"FATAL: {path} is not a recipe_prop_head checkpoint (stage={blob.get('stage')!r})")
    if goal2 is not None:
        fp = enc_fingerprint(goal2)
        ok = fingerprints_match(fp, blob["enc_fingerprint"])
        if not ok and strict:
            raise SystemExit(
                f"FATAL: recipe head {path} was trained on a different goal2.enc "
                f"(head {blob['enc_fingerprint']} vs loaded {fp}); retrain it with train_recipe_prop_head.py"
            )
        if not ok:
            print(f"WARN: recipe head enc fingerprint mismatch: {blob['enc_fingerprint']} vs {fp}", flush=True)
    return LoadedHead(blob, device)
