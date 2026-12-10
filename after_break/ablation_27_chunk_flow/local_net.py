"""CSPNet-style GNN on a single SBU chunk (local Cartesian, no PBC).

Chunks are already unwrapped in ``sbu.decompose``, so edges are ordinary
Cartesian differences. Fully-connected within the chunk (n_s ≤ ~40).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch_scatter import scatter


MAX_ATOMIC_NUM = 100


class SinusoidalTimeEmbeddings(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, time: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        emb = math.log(10000) / max(half - 1, 1)
        emb = torch.exp(torch.arange(half, device=time.device, dtype=time.dtype) * -emb)
        emb = time[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class ChunkLayer(nn.Module):
    def __init__(self, hidden: int, edge_dim: int):
        super().__init__()
        act = nn.SiLU()
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden * 2 + edge_dim, hidden),
            act,
            nn.Linear(hidden, hidden),
            act,
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            act,
            nn.Linear(hidden, hidden),
            act,
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        i, j = edge_index
        mij = self.edge_mlp(torch.cat([h[i], h[j], edge_attr], dim=-1))
        agg = scatter(mij, i, dim=0, dim_size=h.size(0), reduce="mean")
        return self.norm(h + self.node_mlp(torch.cat([h, agg], dim=-1)))


class ChunkCSPNet(nn.Module):
    """Predict per-atom Cartesian velocity inside one SBU chunk."""

    def __init__(
        self,
        hidden: int = 128,
        layers: int = 4,
        time_dim: int = 64,
        n_freq: int = 8,
        cond_dim: int = 0,
        n_kind: int = 3,
    ):
        super().__init__()
        self.hidden = hidden
        self.time_dim = time_dim
        self.atom_emb = nn.Embedding(MAX_ATOMIC_NUM + 1, hidden)
        self.kind_emb = nn.Embedding(n_kind, hidden)
        self.time_emb = SinusoidalTimeEmbeddings(time_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
        )
        # edge: cart vec (3) + RBF radial features
        self.n_freq = n_freq
        edge_dim = 3 + n_freq
        self.layers = nn.ModuleList([ChunkLayer(hidden, edge_dim) for _ in range(layers)])
        self.cond_dim = int(cond_dim)
        if self.cond_dim > 0:
            self.cond_mlp = nn.Sequential(
                nn.Linear(self.cond_dim, hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
            )
            self.cond_mix = nn.ModuleList(
                [nn.Linear(hidden, hidden, bias=False) for _ in range(layers)]
            )
        else:
            self.cond_mlp = None
            self.cond_mix = None
        self.out = nn.Linear(hidden, 3, bias=False)

    def _edge_attr(self, rel: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        i, j = edge_index
        d = rel[j] - rel[i]
        r = d.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        # Gaussian RBF on distance (Å)
        centers = torch.linspace(0.5, 8.0, self.n_freq, device=rel.device, dtype=rel.dtype)
        rbf = torch.exp(-((r - centers) ** 2) / (2 * 0.5**2))
        return torch.cat([d, rbf], dim=-1)

    @staticmethod
    def fully_connected_edges(num_atoms: torch.Tensor) -> torch.Tensor:
        edges = []
        offset = 0
        for n in num_atoms.tolist():
            n = int(n)
            if n <= 1:
                offset += n
                continue
            idx = torch.arange(n, device=num_atoms.device)
            src = idx.repeat_interleave(n)
            dst = idx.repeat(n)
            mask = src != dst
            edges.append(torch.stack([src[mask], dst[mask]], dim=0) + offset)
            offset += n
        if not edges:
            return torch.zeros(2, 0, dtype=torch.long, device=num_atoms.device)
        return torch.cat(edges, dim=1)

    def forward(
        self,
        atom_types: torch.Tensor,
        rel: torch.Tensor,
        num_atoms: torch.Tensor,
        times: torch.Tensor,
        kind: torch.Tensor,
        cond: torch.Tensor | None = None,
        node2graph: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        atom_types : (N,)
        rel : (N, 3) local Cartesian
        num_atoms : (B,)
        times : (B,) in [0, 1]
        kind : (B,) metal/linker/guest id
        cond : (B, C) optional continuous condition (e.g. y)
        """
        h = self.atom_emb(atom_types.clamp(0, MAX_ATOMIC_NUM))
        t_emb = self.time_mlp(self.time_emb(times))
        k_emb = self.kind_emb(kind.clamp(0, self.kind_emb.num_embeddings - 1))
        graph_emb = t_emb + k_emb
        if self.cond_mlp is not None and cond is not None:
            graph_emb = graph_emb + self.cond_mlp(cond)
        if node2graph is None:
            node2graph = torch.repeat_interleave(
                torch.arange(num_atoms.size(0), device=num_atoms.device), num_atoms
            )
        h = h + graph_emb[node2graph]
        edge_index = self.fully_connected_edges(num_atoms)
        edge_attr = self._edge_attr(rel, edge_index)
        for li, layer in enumerate(self.layers):
            h = layer(h, edge_index, edge_attr)
            if self.cond_mix is not None:
                h = h + self.cond_mix[li](graph_emb[node2graph])
        return self.out(h)
