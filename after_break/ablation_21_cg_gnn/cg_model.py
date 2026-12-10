"""Coarse-grained crystal graph encoder: Tier-1 super-node features, Tier-2 periodic MPNN.

Tier 1 turns the atoms of one super-node (SBU) into a vector (a DeepSets network over
element embeddings and radial position inside the node, plus size and shape invariants).
Tier 2 runs a message-passing network on the super-node centroids of the periodic cell
with a long radial cutoff (default 20 A) and the bonded SBU--SBU edges as an extra,
flagged edge type. Backbones:

* ``painn``  : scalar + vector features (PaiNN), keeps the orientation of the building
               blocks through relative vectors;
* ``scalar`` : distance-only continuous-filter MPNN (SchNet-style) as the control.

Readout is an attention pool plus per-kind means, giving one invariant vector per cell.
Pure PyTorch: no torch_scatter / torch_cluster / torch_sparse.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- batching
def collate(records: list[dict]) -> dict[str, torch.Tensor]:
    Z, asbu, rel, kind, cent, sbatch, cells = [], [], [], [], [], [], []
    bs, bd, bv, bc = [], [], [], []
    off = 0
    for b, r in enumerate(records):
        m = len(r["kind"])
        Z.append(r["Z"].astype(np.int64))
        asbu.append(r["sbu"].astype(np.int64) + off)
        rel.append(r["rel"])
        kind.append(r["kind"].astype(np.int64))
        cent.append(r["cent"])
        sbatch.append(np.full(m, b, dtype=np.int64))
        cells.append(r["cell"])
        bs.append(r["b_src"].astype(np.int64) + off)
        bd.append(r["b_dst"].astype(np.int64) + off)
        bv.append(r["b_vec"])
        bc.append(r["b_cnt"])
        off += m
    cat = np.concatenate
    return {
        "Z": torch.from_numpy(cat(Z)),
        "atom_sbu": torch.from_numpy(cat(asbu)),
        "rel": torch.from_numpy(cat(rel)).float(),
        "kind": torch.from_numpy(cat(kind)),
        "cent": torch.from_numpy(cat(cent)).float(),
        "sbu_batch": torch.from_numpy(cat(sbatch)),
        "cell": torch.from_numpy(np.stack(cells)).float(),
        "b_src": torch.from_numpy(cat(bs)),
        "b_dst": torch.from_numpy(cat(bd)),
        "b_vec": torch.from_numpy(cat(bv)).float(),
        "b_cnt": torch.from_numpy(cat(bc)).float(),
        "n_graphs": torch.tensor(len(records)),
    }


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


# --------------------------------------------------------------- periodic radius graph
@torch.no_grad()
def radius_edges(cent: torch.Tensor, cell: torch.Tensor, cutoff: float, kmax: int):
    """Receiver i, sender j, vector pos_j(image) - pos_i, nearest ``kmax`` within cutoff."""
    n = cent.shape[0]
    a, b, c = cell[0], cell[1], cell[2]
    vol = torch.abs(torch.dot(a, torch.cross(b, c, dim=0)))
    widths = torch.stack(
        [
            vol / torch.linalg.norm(torch.cross(b, c, dim=0)),
            vol / torch.linalg.norm(torch.cross(c, a, dim=0)),
            vol / torch.linalg.norm(torch.cross(a, b, dim=0)),
        ]
    )
    reps = [int(min(math.ceil(cutoff / float(w)), 4)) for w in widths]
    rng = [torch.arange(-r, r + 1, device=cent.device) for r in reps]
    grid = torch.stack(torch.meshgrid(*rng, indexing="ij"), -1).reshape(-1, 3).float()
    offs = grid @ cell
    S = offs.shape[0]
    pos_j = (cent[:, None, :] + offs[None]).reshape(-1, 3)
    d = torch.cdist(cent, pos_j, compute_mode="donot_use_mm_for_euclid_dist")
    d = torch.where((d < cutoff) & (d > 1e-4), d, torch.full_like(d, float("inf")))
    k = min(kmax, d.shape[1])
    vals, idx = d.topk(k, dim=1, largest=False)
    keep = torch.isfinite(vals)
    i = torch.arange(n, device=cent.device)[:, None].expand(-1, k)[keep]
    j = (idx // S)[keep]
    vec = pos_j[idx[keep]] - cent[i]
    return i, j, vec


# ------------------------------------------------------------------------------ blocks
class GaussianRBF(nn.Module):
    def __init__(self, lo: float, hi: float, n: int):
        super().__init__()
        self.register_buffer("c", torch.linspace(lo, hi, n))
        self.coef = -0.5 / ((hi - lo) / max(n - 1, 1)) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coef * (d[:, None] - self.c[None]) ** 2)


def _seg_sum(x: torch.Tensor, idx: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros((n,) + x.shape[1:], device=x.device, dtype=x.dtype)
    return out.index_add_(0, idx, x)


class PaiNNLayer(nn.Module):
    def __init__(self, f: int, n_rbf: int):
        super().__init__()
        self.f = f
        self.norm = nn.LayerNorm(f)
        self.phi = nn.Sequential(nn.Linear(f, f), nn.SiLU(), nn.Linear(f, 3 * f))
        self.filt = nn.Linear(n_rbf + 1, 3 * f)
        self.etype = nn.Embedding(2, 3 * f)
        self.U = nn.Linear(f, f, bias=False)
        self.V = nn.Linear(f, f, bias=False)
        self.upd = nn.Sequential(nn.Linear(2 * f, f), nn.SiLU(), nn.Linear(f, 3 * f))

    def forward(self, s, v, recv, send, unit, fcut, edge_in, etype):
        f = self.f
        x = self.phi(self.norm(s))
        w = (self.filt(edge_in) + self.etype(etype)) * fcut[:, None]
        m = x[send] * w
        ds, dvr, dvs = m[:, :f], m[:, f : 2 * f], m[:, 2 * f :]
        n = s.shape[0]
        s = s + _seg_sum(ds, recv, n)
        v = v + _seg_sum(dvr[:, None, :] * unit[:, :, None] + dvs[:, None, :] * v[send], recv, n)
        Uv, Vv = self.U(v), self.V(v)
        vn = torch.sqrt((Vv ** 2).sum(1) + 1e-8)
        a = self.upd(torch.cat([s, vn], -1))
        avv, asv, ass = a[:, :f], a[:, f : 2 * f], a[:, 2 * f :]
        v = v + avv[:, None, :] * Uv
        s = s + asv * (Uv * Vv).sum(1) + ass
        return s, v


class ScalarLayer(nn.Module):
    def __init__(self, f: int, n_rbf: int):
        super().__init__()
        self.norm = nn.LayerNorm(f)
        self.lin = nn.Linear(f, f)
        self.filt = nn.Sequential(nn.Linear(n_rbf + 1, f), nn.SiLU(), nn.Linear(f, f))
        self.etype = nn.Embedding(2, f)
        self.out = nn.Sequential(nn.Linear(f, f), nn.SiLU(), nn.Linear(f, f))

    def forward(self, s, v, recv, send, unit, fcut, edge_in, etype):
        w = (self.filt(edge_in) + self.etype(etype)) * fcut[:, None]
        m = self.lin(self.norm(s))[send] * w
        return s + self.out(_seg_sum(m, recv, s.shape[0])), v


# ----------------------------------------------------------------------------- encoder
class CGEncoder(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        layers: int = 3,
        backbone: str = "painn",
        cutoff: float = 20.0,
        n_rbf: int = 32,
        kmax: int = 24,
        emb_dim: int = 256,
        proj_dim: int = 128,
        n_prop: int = 0,
        axis_init: bool = False,
    ):
        super().__init__()
        assert backbone in ("painn", "scalar")
        self.cfg = dict(
            hidden=hidden, layers=layers, backbone=backbone, cutoff=cutoff, n_rbf=n_rbf,
            kmax=kmax, emb_dim=emb_dim, proj_dim=proj_dim, n_prop=n_prop, axis_init=axis_init,
        )
        self.cutoff, self.kmax, self.axis_init = cutoff, kmax, axis_init
        self.z_emb = nn.Embedding(120, 64)
        self.atom_rbf = GaussianRBF(0.0, 8.0, 16)
        self.atom_mlp = nn.Sequential(nn.Linear(64 + 16, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.sbu_mlp = nn.Sequential(
            nn.Linear(2 * hidden + 3 + 3 + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.edge_rbf = GaussianRBF(0.0, cutoff, n_rbf)
        layer = PaiNNLayer if backbone == "painn" else ScalarLayer
        self.layers = nn.ModuleList([layer(hidden, n_rbf) for _ in range(layers)])
        self.gate = nn.Linear(hidden, 1)
        self.val = nn.Linear(hidden, hidden)
        self.readout = nn.Sequential(
            nn.Linear(4 * hidden + 1, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim)
        )
        self.proj = nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, proj_dim))
        self.prop = (
            nn.Sequential(nn.Linear(emb_dim, emb_dim), nn.SiLU(), nn.Linear(emb_dim, n_prop))
            if n_prop
            else None
        )

    # Tier 1 ---------------------------------------------------------------------
    def tier1(self, b):
        m = b["kind"].shape[0]
        r = torch.linalg.norm(b["rel"], dim=-1)
        x = self.atom_mlp(torch.cat([self.z_emb(b["Z"]), self.atom_rbf(r.clamp(max=8.0))], -1))
        cnt = _seg_sum(torch.ones_like(r), b["atom_sbu"], m).clamp(min=1.0)
        pooled = _seg_sum(x, b["atom_sbu"], m)
        mean = pooled / cnt[:, None]
        with torch.no_grad():
            rel = b["rel"]
            cov = _seg_sum(rel[:, :, None] * rel[:, None, :], b["atom_sbu"], m) / cnt[:, None, None]
            cov = cov + 1e-6 * torch.eye(3, device=rel.device)
            evals, evecs = torch.linalg.eigh(cov)
            rg = torch.sqrt(evals.clamp(min=0.0) + 1e-2)
            axis = evecs[:, :, 2]
        kind = F.one_hot(b["kind"], 3).float()
        inv = torch.cat([kind, rg, torch.log(cnt)[:, None]], -1)
        s = self.sbu_mlp(torch.cat([mean, pooled / cnt.sqrt()[:, None], inv], -1))
        return s, axis

    # Tier 2 ---------------------------------------------------------------------
    def forward(self, b: dict, axis_sign: torch.Tensor | None = None):
        s, axis = self.tier1(b)
        m = s.shape[0]
        B = int(b["n_graphs"])
        v = torch.zeros(m, 3, s.shape[1], device=s.device, dtype=s.dtype)
        if self.axis_init:
            sign = axis_sign
            if sign is None:
                sign = torch.where(torch.rand(m, device=s.device) < 0.5, -1.0, 1.0)
            v = v.clone()
            v[:, :, 0] = axis * sign[:, None]

        # edges: bonded (flagged) + periodic radius graph per crystal
        recv, send, vec, etype, cnt = [b["b_src"]], [b["b_dst"]], [b["b_vec"]], [], [b["b_cnt"]]
        etype.append(torch.ones_like(b["b_src"]))
        sb = b["sbu_batch"]
        start = 0
        for g in range(B):
            n = int((sb == g).sum())
            i, j, d = radius_edges(b["cent"][start : start + n], b["cell"][g], self.cutoff, self.kmax)
            recv.append(i + start)
            send.append(j + start)
            vec.append(d)
            etype.append(torch.zeros_like(i))
            cnt.append(torch.zeros(len(i), device=s.device))
            start += n
        recv, send = torch.cat(recv), torch.cat(send)
        vec, etype, cnt = torch.cat(vec), torch.cat(etype), torch.cat(cnt)
        dist = torch.linalg.norm(vec, dim=-1).clamp(min=1e-4)
        unit = vec / dist[:, None]
        fcut = 0.5 * (torch.cos(math.pi * (dist / self.cutoff).clamp(max=1.0)) + 1.0)
        edge_in = torch.cat([self.edge_rbf(dist), torch.log1p(cnt)[:, None]], -1)
        for layer in self.layers:
            s, v = layer(s, v, recv, send, unit, fcut, edge_in, etype)

        # readout
        a = self.gate(s).squeeze(-1)
        amax = torch.full((B,), -1e30, device=s.device).scatter_reduce(0, sb, a, "amax", include_self=True)
        e = torch.exp(a - amax[sb])
        w = e / _seg_sum(e, sb, B)[sb]
        attn = _seg_sum(w[:, None] * self.val(s), sb, B)
        parts = [attn]
        for k in range(3):
            mask = (b["kind"] == k).float()
            den = _seg_sum(mask, sb, B).clamp(min=1.0)
            parts.append(_seg_sum(s * mask[:, None], sb, B) / den[:, None])
        parts.append(torch.log(_seg_sum(torch.ones_like(a), sb, B))[:, None])
        emb = self.readout(torch.cat(parts, -1))
        out = {"emb": emb, "proj": F.normalize(self.proj(emb), dim=-1)}
        if self.prop is not None:
            out["prop"] = self.prop(emb)
        return out
