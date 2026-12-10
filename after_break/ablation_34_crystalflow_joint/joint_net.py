"""JointChunkFlowNet: SHCF's ``ChunkFlowNet`` extended with a continuous atom-type stream ``A`` (Ablation 34).

Subclasses ``ablation_32_seq_phys_chunk_cfm/seq_net.ChunkFlowNet`` (imported read-only; that file is not modified).
Same halo graph, same E(3)-equivariant coordinate head (sum of scalar pair weights x unit vectors). What changes:

  * the hard ``atom_emb[Z]`` lookup is replaced by ``type_in(A)`` with ``A in R^{d_A}`` (the CrystalFlow-style
    continuous atom-type variable, flowed jointly with the coordinates);
  * a site-class embedding ``cls_emb`` tells the net which atoms are mutable and which family they belong to;
  * a new invariant per-node head ``a_head`` predicts the atom-type velocity ``v^A in R^{d_A}`` from the same
    message-passing features that produce ``v^X`` (so the type flow sees local geometry and y*).

``v^A`` is built from invariant features only, so ``v^X`` stays E(3)-equivariant and ``v^A`` is E(3)-invariant
(checked in ``tests/smoke_ab34.py``). Halo / padding nodes receive exactly zero ``v^X``; ``v^A`` is zeroed outside the
``mutable`` mask by the caller (``JointFlow``) AND here (``mut`` argument) so pinned atoms cannot move even by bug.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
A32 = HERE.parent / "ablation_32_seq_phys_chunk_cfm"
if str(A32) not in sys.path:
    sys.path.insert(0, str(A32))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from seq_net import N_KIND, ChunkFlowNet, EdgeLayer  # noqa: E402,F401

import elements as E  # noqa: E402


class JointChunkFlowNet(ChunkFlowNet):
    def __init__(
        self,
        hidden: int = 128,
        layers: int = 4,
        time_dim: int = 64,
        n_rbf: int = 24,
        r_cut: float = 4.5,
        cond: bool = True,
        d_a: int = 16,
    ):
        super().__init__(hidden, layers, time_dim, n_rbf, r_cut, cond)
        self.d_a = int(d_a)
        del self.atom_emb  # replaced by the continuous type input (keeps the optimiser free of dead params)
        self.type_in = nn.Linear(self.d_a, hidden)
        self.cls_emb = nn.Embedding(E.N_CLS, hidden)
        self.a_head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, self.d_a))
        nn.init.zeros_(self.a_head[-1].weight)  # start from zero type velocity (identity on A)
        nn.init.zeros_(self.a_head[-1].bias)

    def encode(self, a, pos, is_halo, valid, kind, t, cls, y=None, y_null=None) -> dict:
        """Shared message passing. Returns the node features and the radius graph (used by the velocity heads)."""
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
        h = self.type_in(a) + self.halo_emb(is_halo.long()) + self.cls_emb(cls.clamp(0, E.N_CLS - 1)) + g[:, None, :]
        h = h.reshape(B * N, -1)
        gn = g[:, None, :].expand(B, N, -1).reshape(B * N, -1)
        src, dst, dij, unit = self.edges(pos, valid, is_halo)
        rbf = torch.exp(-self.rbf_beta * (dij[:, None] - self.rbf_mu[None]) ** 2)
        deg = torch.zeros(B * N, device=dev).index_add_(0, dst, torch.ones_like(dij))
        inv_deg = 1.0 / deg.clamp_min(1.0)
        for layer in self.layers:
            h = layer(h, src, dst, rbf, inv_deg, gn)
        return {"h": h, "src": src, "dst": dst, "dij": dij, "unit": unit, "rbf": rbf, "deg": deg, "g": g}

    def heads(self, enc: dict, pos, is_halo, valid, mut):
        B, N, _ = pos.shape
        h, src, dst, rbf, unit, deg = enc["h"], enc["src"], enc["dst"], enc["rbf"], enc["unit"], enc["deg"]
        w = self.vel(torch.cat([h[dst], h[src], rbf], dim=-1))
        v = torch.zeros(B * N, 3, device=pos.device, dtype=pos.dtype).index_add_(0, dst, w * unit)
        v = v / deg.clamp_min(1.0).sqrt()[:, None]
        v = v.view(B, N, 3)
        act = (valid & ~is_halo)[..., None].to(v.dtype)
        va = self.a_head(h).view(B, N, self.d_a) * mut[..., None].to(v.dtype)
        return v * act, va

    def forward(  # type: ignore[override]
        self,
        a: torch.Tensor,
        pos: torch.Tensor,
        is_halo: torch.Tensor,
        valid: torch.Tensor,
        kind: torch.Tensor,
        t: torch.Tensor,
        cls: torch.Tensor,
        mut: torch.Tensor,
        y: torch.Tensor | None = None,
        y_null: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (v_x (B,N,3), v_a (B,N,d_a)); v_x == 0 on halo/pad, v_a == 0 where ``mut`` is False."""
        enc = self.encode(a, pos, is_halo, valid, kind, t, cls, y, y_null)
        return self.heads(enc, pos, is_halo, valid, mut)
