"""MPNNs over the Ablation-24 representations (plain PyTorch, no PyG).

All models are invariant message-passing networks (edge features are lengths / counts only)
and expose

* ``forward(batch) -> dict(levels=[(state, graph_index), ...])``
* ``ReprNet.energy(batch)``: an extensive per-node readout (sum over nodes of a scalar head)
* ``ReprNet.graph_feats(batch)``: sum and mean pooled node states, for pair tasks
"""
from __future__ import annotations

import torch
import torch.nn as nn

from reps import ZDIM


def rbf(d: torch.Tensor, lo: float, hi: float, n: int) -> torch.Tensor:
    c = torch.linspace(lo, hi, n, device=d.device)
    gamma = 1.0 / (((hi - lo) / n) ** 2 + 1e-8)
    return torch.exp(-gamma * (d[:, None] - c[None]) ** 2)


def mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, o))


def scatter_sum(x: torch.Tensor, idx: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros(n, *x.shape[1:], device=x.device, dtype=x.dtype)
    return out.index_add_(0, idx, x)


class MP(nn.Module):
    """Residual edge message passing with sum aggregation."""

    def __init__(self, h: int, e: int):
        super().__init__()
        self.msg = mlp(2 * h + e, h, h)
        self.upd = mlp(2 * h, h, h)
        self.norm = nn.LayerNorm(h)

    def forward(self, x, src, dst, ef):
        if len(src) == 0:
            return x
        m = self.msg(torch.cat([x[dst], x[src], ef], 1))
        agg = scatter_sum(m, dst, x.shape[0])
        return self.norm(x + self.upd(torch.cat([x, agg], 1)))


def atom_edge_feat(b, n_rbf=16):
    return rbf(b["a_len"], 0.5, 4.0, n_rbf)


def block_edge_feat(b, n_rbf=24, use_len=True):
    cnt = torch.log1p(b["b_cnt"])[:, None]
    if not use_len:
        return cnt
    return torch.cat([rbf(b["b_len"], 0.0, 20.0, n_rbf), cnt], 1)


def block_init(b, emb_kind: nn.Embedding, comp_mlp: nn.Module, chemistry: bool, use_deg: bool = True):
    """Initial block states and the (log) degree column."""
    k = emb_kind(b["kind"])
    deg = torch.log1p(b["deg"])[:, None]
    if not use_deg:
        deg = deg * 0.0
    if not chemistry:  # topology only: kind and degree
        return k, deg
    size = torch.log(b["comp"].sum(1, keepdim=True).clamp(min=1.0))
    return k + comp_mlp(torch.cat([torch.log1p(b["comp"]), size, deg], 1)), deg


class AtomMPNN(nn.Module):
    def __init__(self, h=128, layers=4):
        super().__init__()
        self.emb = nn.Embedding(ZDIM, h)
        self.layers = nn.ModuleList([MP(h, 16) for _ in range(layers)])

    def forward(self, b):
        x = self.emb(b["z"])
        ef = atom_edge_feat(b)
        for l in self.layers:
            x = l(x, b["a_src"], b["a_dst"], ef)
        return [(x, b["a_batch"])]


class BlockMPNN(nn.Module):
    """Coarse graph. ``chemistry=False`` is the topology-only ``net`` representation."""

    def __init__(self, h=128, layers=3, chemistry=True):
        super().__init__()
        self.chemistry = chemistry
        self.kind = nn.Embedding(3, h)
        self.comp = mlp(ZDIM + 2, h, h) if chemistry else None
        self.deg_proj = nn.Linear(1, h)
        e = 25 if chemistry else 1
        self.layers = nn.ModuleList([MP(h, e) for _ in range(layers)])

    def forward(self, b):
        x, deg = block_init(b, self.kind, self.comp, self.chemistry)
        x = x + self.deg_proj(deg)
        ef = block_edge_feat(b, use_len=self.chemistry)
        for l in self.layers:
            x = l(x, b["b_src"], b["b_dst"], ef)
        return [(x, b["b_batch"])]


class HierMPNN(nn.Module):
    """Atom MP -> pool atoms into blocks -> block MP -> inject block state back into atoms."""

    def __init__(self, h=128, layers=3):
        super().__init__()
        self.emb = nn.Embedding(ZDIM, h)
        self.kind = nn.Embedding(3, h)
        self.comp = mlp(ZDIM + 2, h, h)
        self.deg_proj = nn.Linear(1, h)
        self.atom = nn.ModuleList([MP(h, 16) for _ in range(layers)])
        self.block = nn.ModuleList([MP(h, 25) for _ in range(layers)])
        self.up = nn.ModuleList([mlp(h, h, h) for _ in range(layers)])  # atoms -> blocks
        self.down = nn.ModuleList([nn.Linear(h, h) for _ in range(layers)])  # blocks -> atoms
        self.norm_b = nn.ModuleList([nn.LayerNorm(h) for _ in range(layers)])

    def forward(self, b):
        xa = self.emb(b["z"])
        xb, deg = block_init(b, self.kind, self.comp, True)
        xb = xb + self.deg_proj(deg)
        efa, efb = atom_edge_feat(b), block_edge_feat(b)
        nb = xb.shape[0]
        for la, lb, up, down, nrm in zip(self.atom, self.block, self.up, self.down, self.norm_b):
            xa = la(xa, b["a_src"], b["a_dst"], efa)
            xb = nrm(xb + up(scatter_sum(xa, b["a2b"], nb)))
            xb = lb(xb, b["b_src"], b["b_dst"], efb)
            xa = xa + down(xb)[b["a2b"]]
        return [(xa, b["a_batch"]), (xb, b["b_batch"])]


class BagBlock(nn.Module):
    """DeepSets over blocks (no connectivity)."""

    def __init__(self, h=128, layers=2):
        super().__init__()
        self.kind = nn.Embedding(3, h)
        self.comp = mlp(ZDIM + 2, h, h)
        self.net = nn.Sequential(*[m for _ in range(layers) for m in (nn.Linear(h, h), nn.SiLU())])

    def forward(self, b):
        x, _ = block_init(b, self.kind, self.comp, True, use_deg=False)  # connectivity hidden
        return [(self.net(x), b["b_batch"])]


class BagAtom(nn.Module):
    def __init__(self, h=128, layers=2):
        super().__init__()
        self.emb = nn.Embedding(ZDIM, h)
        self.net = nn.Sequential(*[m for _ in range(layers) for m in (nn.Linear(h, h), nn.SiLU())])

    def forward(self, b):
        return [(self.net(self.emb(b["z"])), b["a_batch"])]


class ReprNet(nn.Module):
    def __init__(self, rep: str, h=128):
        super().__init__()
        self.rep, self.h = rep, h
        self.enc = {"atom": lambda: AtomMPNN(h), "block": lambda: BlockMPNN(h, chemistry=True),
                    "net": lambda: BlockMPNN(h, chemistry=False), "hier": lambda: HierMPNN(h),
                    "bag_block": lambda: BagBlock(h), "bag_atom": lambda: BagAtom(h)}[rep]()
        n_levels = 2 if rep == "hier" else 1
        self.heads = nn.ModuleList([mlp(h, h, 1) for _ in range(n_levels)])
        self.n_levels = n_levels
        self.out_dim = 2 * h * n_levels

    def energy(self, b) -> torch.Tensor:
        """Extensive readout, shape (n_graph,): sum over nodes of a scalar per node."""
        out = 0.0
        for (x, gi), head in zip(self.enc(b), self.heads):
            out = out + scatter_sum(head(x), gi, b["n_graph"]).squeeze(-1)
        return out

    def graph_feats(self, b) -> torch.Tensor:
        parts = []
        for x, gi in self.enc(b):
            s = scatter_sum(x, gi, b["n_graph"])
            cnt = scatter_sum(torch.ones(len(gi), 1, device=x.device), gi, b["n_graph"]).clamp(min=1)
            parts += [s / 10.0, s / cnt]
        return torch.cat(parts, 1)
