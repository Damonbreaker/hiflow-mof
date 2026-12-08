"""ChunkFlowNet: halo-aware, E(3)-equivariant velocity network for SBU chunks (Ablation 32).

Nodes of one sample = active chunk atoms (``is_halo=0``) followed by halo atoms (``is_halo=1``) of neighbouring
SBUs / periodic images. Edges: every pair within ``r_cut`` that contains at least one active atom, i.e.
intra-chunk pairs and chunk<->halo interface pairs (halo<->halo pairs are skipped). Halo nodes receive and send
messages, so the chunk "sees" its boundary, but their velocity is masked to exactly 0 (fixed anchors).

Equivariance: node/edge features are invariant (atom type, halo flag, chunk kind, time, y*, RBF of distances);
the velocity of atom i is a sum of scalar weights times unit vectors to its neighbours, so
v(R x + t) = R v(x). Unlike Ab31 there is no raw-coordinate input, hence no absolute-frame dependence, but the
net *does* see the halo, so a rigidly shifted chunk is visible to it (Ab31 could not see this: no inter-chunk
edges and a translation-invariant net).

Dense padded layout (B, N, ...) with ``valid`` mask; edges are extracted from the dense distance matrix. No
torch_scatter dependency (index_add_).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

MAX_ATOMIC_NUM = 100
N_KIND = 3


class SinusoidalTime(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device, dtype=t.dtype) * -(math.log(10000.0) / max(half - 1, 1)))
        a = t[:, None] * f[None, :] * 100.0  # t in [0,1]; scale spreads the frequencies over a useful range
        return torch.cat((a.sin(), a.cos()), dim=-1)


class EdgeLayer(nn.Module):
    def __init__(self, hidden: int, n_rbf: int):
        super().__init__()
        act = nn.SiLU()
        self.edge = nn.Sequential(nn.Linear(2 * hidden + n_rbf, hidden), act, nn.Linear(hidden, hidden), act)
        self.node = nn.Sequential(nn.Linear(2 * hidden, hidden), act, nn.Linear(hidden, hidden))
        self.norm = nn.LayerNorm(hidden)
        self.cond = nn.Linear(hidden, hidden, bias=False)

    def forward(self, h, src, dst, rbf, inv_deg, g):
        m = self.edge(torch.cat([h[dst], h[src], rbf], dim=-1))
        agg = torch.zeros_like(h).index_add_(0, dst, m) * inv_deg[:, None]
        h = self.norm(h + self.node(torch.cat([h, agg], dim=-1)))
        return h + self.cond(g)


class ChunkFlowNet(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        layers: int = 4,
        time_dim: int = 64,
        n_rbf: int = 24,
        r_cut: float = 4.5,
        cond: bool = True,
    ):
        super().__init__()
        self.hidden, self.r_cut, self.n_rbf, self.use_cond = int(hidden), float(r_cut), int(n_rbf), bool(cond)
        self.atom_emb = nn.Embedding(MAX_ATOMIC_NUM + 1, hidden)
        self.halo_emb = nn.Embedding(2, hidden)
        self.kind_emb = nn.Embedding(N_KIND, hidden)
        self.time_emb = SinusoidalTime(time_dim)
        self.time_mlp = nn.Sequential(nn.Linear(time_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        if self.use_cond:
            self.cond_mlp = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            self.null_cond = nn.Parameter(torch.zeros(hidden))
        self.layers = nn.ModuleList([EdgeLayer(hidden, n_rbf) for _ in range(layers)])
        self.vel = nn.Sequential(nn.Linear(2 * hidden + n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.register_buffer("rbf_mu", torch.linspace(0.6, float(r_cut), n_rbf), persistent=False)
        self.rbf_beta = 1.0 / (2.0 * ((float(r_cut) - 0.6) / max(n_rbf - 1, 1)) ** 2)
        nn.init.zeros_(self.vel[-1].weight)  # start from zero velocity (stable training start)
        nn.init.zeros_(self.vel[-1].bias)

    def edges(self, pos: torch.Tensor, valid: torch.Tensor, is_halo: torch.Tensor):
        """Dense (B,N,N) distance -> flat edge list (src=j, dst=i) with >= 1 active endpoint."""
        B, N, _ = pos.shape
        with torch.no_grad():
            diff = pos[:, None, :, :] - pos[:, :, None, :]  # (B,i,j,3) = x_j - x_i
            d = diff.square().sum(-1).clamp_min(1e-12).sqrt()
            act = valid & ~is_halo
            eye = torch.eye(N, dtype=torch.bool, device=pos.device)[None]
            m = valid[:, :, None] & valid[:, None, :] & (d < self.r_cut) & ~eye
            m = m & (act[:, :, None] | act[:, None, :])
            b, i, j = m.nonzero(as_tuple=True)
            dij = d[b, i, j]
            unit = diff[b, i, j] / dij[:, None]
        dst, src = b * N + i, b * N + j
        return src, dst, dij, unit

    def forward(
        self,
        z: torch.Tensor,
        pos: torch.Tensor,
        is_halo: torch.Tensor,
        valid: torch.Tensor,
        kind: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
        y_null: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Velocity (B,N,3); exactly 0 on halo and padding nodes."""
        B, N, _ = pos.shape
        dev = pos.device
        g = self.time_mlp(self.time_emb(t)) + self.kind_emb(kind.clamp(0, N_KIND - 1))
        if self.use_cond:
            if y is None:
                c = self.null_cond[None].expand(B, -1)
            else:
                c = self.cond_mlp(y.view(B, 1).to(pos.dtype))
                if y_null is not None:
                    c = torch.where(y_null[:, None], self.null_cond[None].expand(B, -1), c)
            g = g + c
        h = self.atom_emb(z.clamp(0, MAX_ATOMIC_NUM)) + self.halo_emb(is_halo.long()) + g[:, None, :]
        h = h.reshape(B * N, -1)
        gn = g[:, None, :].expand(B, N, -1).reshape(B * N, -1)

        src, dst, dij, unit = self.edges(pos, valid, is_halo)
        rbf = torch.exp(-self.rbf_beta * (dij[:, None] - self.rbf_mu[None]) ** 2)
        deg = torch.zeros(B * N, device=dev).index_add_(0, dst, torch.ones_like(dij))
        inv_deg = 1.0 / deg.clamp_min(1.0)
        for layer in self.layers:
            h = layer(h, src, dst, rbf, inv_deg, gn)
        w = self.vel(torch.cat([h[dst], h[src], rbf], dim=-1))  # (E,1) scalar pair weight
        v = torch.zeros(B * N, 3, device=dev, dtype=pos.dtype).index_add_(0, dst, w * unit)
        v = v / deg.clamp_min(1.0).sqrt()[:, None]
        v = v.view(B, N, 3)
        act = (valid & ~is_halo)[..., None].to(v.dtype)
        return v * act
