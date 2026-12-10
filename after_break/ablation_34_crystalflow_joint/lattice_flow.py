"""CrystalFlow-style 6-D rotation-invariant lattice flow (Ablation 34, optional ``--flow-lattice``).

Lattice matrix ``L`` (rows = a, b, c). Metric ``G = L L^T`` is invariant to a rotation of the Cartesian frame
(``L -> L R^T``). Polar decomposition in lattice-index space:

    L = S Q,   S = G^{1/2} (symmetric positive definite),   Q = S^{-1} L  (orthogonal)

``S`` is rotation-invariant; ``Q`` carries the orientation and is kept FIXED during the flow. With the orthonormal basis of
symmetric 3x3 matrices B_1..B_6 (e11, e22, e33, (e12+e21)/sqrt2, (e13+e31)/sqrt2, (e23+e32)/sqrt2),

    log S = sum_i k_i B_i,      L = exp(sum_i k_i B_i) Q,         k in R^6.

(This is the CrystalFlow construction ``L = Q exp(sum k_i B_i)`` written for row-vector lattices.) ``k`` is flowed with the
same linear interpolant as every other variable: ``k_t = (1-t) k_0 + t k_1``, ``v^k = k_1 - k_0``. The velocity network is a
permutation-invariant DeepSets over the composition (a chunk network cannot see the cell), so this module is a *comparison
arm*: it tests whether letting the cell breathe helps once atoms are held at fixed fractional coordinates.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

SQ2 = 2.0 ** 0.5


# ---------------------------------------------------------------- numpy / torch helpers ---------------------------
def _sym_fun(M, f):
    w, V = torch.linalg.eigh(M)
    return (V * f(w)[..., None, :]) @ V.transpose(-1, -2)


def polar_S_Q(L: torch.Tensor):
    """L (...,3,3) -> (S, Q) with L = S Q."""
    G = L @ L.transpose(-1, -2)
    S = _sym_fun(G, lambda w: w.clamp_min(1e-12).sqrt())
    Q = torch.linalg.solve(S, L)
    return S, Q


def lattice_to_k(L: torch.Tensor):
    """-> (k (...,6), Q (...,3,3))."""
    S, Q = polar_S_Q(L)
    M = _sym_fun(S, lambda w: w.clamp_min(1e-12).log())
    k = torch.stack([M[..., 0, 0], M[..., 1, 1], M[..., 2, 2], SQ2 * M[..., 0, 1], SQ2 * M[..., 0, 2], SQ2 * M[..., 1, 2]], dim=-1)
    return k, Q


def k_to_sym(k: torch.Tensor) -> torch.Tensor:
    M = torch.zeros(*k.shape[:-1], 3, 3, dtype=k.dtype, device=k.device)
    M[..., 0, 0], M[..., 1, 1], M[..., 2, 2] = k[..., 0], k[..., 1], k[..., 2]
    M[..., 0, 1] = M[..., 1, 0] = k[..., 3] / SQ2
    M[..., 0, 2] = M[..., 2, 0] = k[..., 4] / SQ2
    M[..., 1, 2] = M[..., 2, 1] = k[..., 5] / SQ2
    return M


def k_to_lattice(k: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    return _sym_fun(k_to_sym(k), torch.exp) @ Q


# ---------------------------------------------------------------- network ----------------------------------------
class LatticeFlowNet(nn.Module):
    """v^k(k_t, t, composition, y*) with DeepSets pooling over element counts (E(3)-invariant by construction)."""

    def __init__(self, hidden: int = 128, sigma_k: float = 0.04, cond: bool = True):
        super().__init__()
        self.sigma_k, self.use_cond = float(sigma_k), bool(cond)
        self.elem = nn.Embedding(101, hidden)
        self.phi = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.inp = nn.Linear(hidden + 6 + 1 + 1 + 1, hidden)
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 6))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, k_t, t, counts, y, y_null=None):
        frac = counts / counts.sum(-1, keepdim=True).clamp_min(1)
        pooled = (frac[..., None] * self.phi(self.elem.weight)[None]).sum(1)  # (B,hidden)
        n = counts.sum(-1, keepdim=True).clamp_min(1).log() / 6.0
        yy = y.view(-1, 1) if self.use_cond else torch.zeros_like(n)
        if y_null is not None:
            yy = torch.where(y_null[:, None], torch.zeros_like(yy), yy)
        h = self.inp(torch.cat([pooled, k_t / 3.0, t[:, None], n, yy], dim=-1))
        return self.mlp(h) * self.sigma_k


def lattice_loss(net: LatticeFlowNet, batch: dict, gen=None, p_uncond: float = 0.1) -> dict:
    k1, counts, y = batch["k1"], batch["counts"], batch["y"]
    B = k1.size(0)
    k0 = k1 + net.sigma_k * torch.randn(k1.shape, device=k1.device, generator=gen)
    t = torch.rand(B, device=k1.device, generator=gen)
    kt = (1 - t[:, None]) * k0 + t[:, None] * k1
    y_null = torch.rand(B, device=k1.device, generator=gen) < p_uncond
    v = net(kt, t, counts, y, y_null)
    loss = ((v - (k1 - k0)) / net.sigma_k).square().sum(-1).mean()
    return {"loss": loss, "l_k": loss.detach()}


@torch.no_grad()
def sample_lattice(net: LatticeFlowNet, k0, counts, y, n_steps: int = 20):
    k = k0.clone()
    B = k.size(0)
    dt = 1.0 / max(int(n_steps), 1)
    for s in range(int(n_steps)):
        t = torch.full((B,), s * dt, device=k.device, dtype=k.dtype)
        k = k + dt * net(k, t, counts, y, None)
    return k


class LatticeCellDataset(torch.utils.data.Dataset):
    """From ``meta['cells']`` of a joint cache."""

    def __init__(self, cells: list[dict], y_mean: float, y_std: float):
        L = torch.as_tensor(np.stack([c["cell"] for c in cells]), dtype=torch.float32)
        self.k1, self.Q = lattice_to_k(L.double())
        self.k1 = self.k1.float()
        self.counts = torch.as_tensor(np.stack([c["counts"] for c in cells]), dtype=torch.float32)
        self.y = torch.as_tensor([(c["y"] - y_mean) / (y_std or 1.0) if np.isfinite(c["y"]) else 0.0 for c in cells], dtype=torch.float32)

    def __len__(self):
        return self.k1.size(0)

    def __getitem__(self, i):
        return {"k1": self.k1[i], "counts": self.counts[i], "y": self.y[i]}


def collate_lattice(items):
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}
