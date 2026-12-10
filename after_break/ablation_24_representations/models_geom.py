"""Trainable 3D periodic atom-graph encoders for Ablation-24 JEPA.

Both encoders expose the student interface expected by ``jepa_train.Jepa``:
* ``n_levels = 1``
* ``out_dim = 2 * hidden``
* ``enc(batch) -> [(node_scalar_states, graph_index)]`` where ``node_scalar_states``
  has shape ``(N_atoms, hidden)``.

Encoders:
* ``PaiNNEncoder``: plain-PyTorch PaiNN (Schutt et al. 2021) with invariant scalar +
  equivariant l=1 vector channels, Gaussian RBF + cosine cutoff, and sum aggregation.
* ``GemNetOCEncoder``: real GemNet-OC (Gasteiger et al. 2022, ``fairchem-core==1.10.0``
  ``GemNetOCBackbone``) with quadruplet + atom-edge + edge-atom + atom-atom
  interactions and periodic boundary conditions.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from models import scatter_sum
from reps import ZDIM


class GaussianRBF(nn.Module):
    def __init__(self, lo: float, hi: float, n: int):
        super().__init__()
        self.register_buffer("centers", torch.linspace(lo, hi, n))
        self.coef = -0.5 / ((hi - lo) / max(n - 1, 1)) ** 2

    def forward(self, d: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.coef * (d[:, None] - self.centers[None]) ** 2)


class PaiNNLayer(nn.Module):
    def __init__(self, h: int, n_rbf: int):
        super().__init__()
        self.h = h
        self.norm = nn.LayerNorm(h)
        self.phi = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 3 * h))
        self.filt = nn.Linear(n_rbf, 3 * h)
        self.U = nn.Linear(h, h, bias=False)
        self.V = nn.Linear(h, h, bias=False)
        self.upd = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, 3 * h))

    def forward(
        self,
        s: torch.Tensor,
        v: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        unit: torch.Tensor,
        fcut: torch.Tensor,
        rbf: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.h
        n = s.shape[0]
        if len(src) > 0:
            x = self.phi(self.norm(s))
            w = self.filt(rbf) * fcut[:, None]
            m = x[src] * w
            ds, dvr, dvs = m[:, :h], m[:, h : 2 * h], m[:, 2 * h :]
            s = s + scatter_sum(ds, dst, n)
            v = v + scatter_sum(
                dvr[:, None, :] * unit[:, :, None] + dvs[:, None, :] * v[src],
                dst,
                n,
            )
        Uv, Vv = self.U(v), self.V(v)
        vn = torch.sqrt((Vv ** 2).sum(dim=1) + 1e-8)
        a = self.upd(torch.cat([s, vn], dim=-1))
        avv, asv, ass = a[:, :h], a[:, h : 2 * h], a[:, 2 * h :]
        v = v + avv[:, None, :] * Uv
        s = s + asv * (Uv * Vv).sum(dim=1) + ass
        return s, v


class PaiNNEncoder(nn.Module):
    n_levels = 1

    def __init__(self, hidden: int = 128, layers: int = 4, cutoff: float = 6.0, n_rbf: int = 24):
        super().__init__()
        self.hidden = hidden
        self.out_dim = 2 * hidden
        self.cutoff = float(cutoff)
        self.emb = nn.Embedding(ZDIM, hidden)
        self.rbf = GaussianRBF(0.0, cutoff, n_rbf)
        self.layers = nn.ModuleList([PaiNNLayer(hidden, n_rbf) for _ in range(layers)])
        self.out_norm = nn.LayerNorm(hidden)

    def enc(self, b: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
        pos = b["pos"]
        src = b["src"]
        dst = b["dst"]
        s = self.emb(b["z"])
        v = torch.zeros(s.shape[0], 3, self.hidden, device=s.device, dtype=s.dtype)
        if len(src) > 0:
            shift = torch.einsum("ei,eij->ej", b["cell_offset"].float(), b["cell"][b["edge_batch"]])
            vec = pos[src] - pos[dst] + shift
            dist = vec.norm(dim=-1).clamp(min=1e-4)
            if self.cutoff > 0:
                keep = dist <= self.cutoff
                if not torch.all(keep):
                    src, dst, vec, dist = src[keep], dst[keep], vec[keep], dist[keep]
            unit = vec / dist[:, None]
            fcut = 0.5 * (torch.cos(math.pi * (dist / self.cutoff).clamp(max=1.0)) + 1.0)
            rbf = self.rbf(dist)
        else:
            unit = torch.zeros(0, 3, device=s.device, dtype=s.dtype)
            fcut = torch.zeros(0, device=s.device, dtype=s.dtype)
            rbf = torch.zeros(0, self.rbf.centers.numel(), device=s.device, dtype=s.dtype)
        for layer in self.layers:
            s, v = layer(s, v, src, dst, unit, fcut, rbf)
        return [(self.out_norm(s), b["batch"])]


class GemNetOCEncoder(nn.Module):
    """Wrapper around fairchem v1.10 ``GemNetOCBackbone`` (ODAC23 architecture)."""

    n_levels = 1

    def __init__(
        self,
        hidden: int = 128,
        num_blocks: int = 4,
        cutoff: float = 6.0,
        max_neighbors: int = 32,
        max_neighbors_qint: int = 8,
        use_bf16: bool = True,
    ):
        super().__init__()
        try:
            from fairchem.core.models.gemnet_oc.gemnet_oc import GemNetOCBackbone
        except Exception as exc:
            raise ImportError(
                "GemNetOCEncoder requires fairchem-core==1.10.0 (e.g. /media/user/New/Jatin/envs/fc1_gemnet)"
            ) from exc

        self.hidden = hidden
        self.out_dim = 2 * hidden
        self.use_bf16 = bool(use_bf16)
        self.backbone = GemNetOCBackbone(
            num_spherical=7,
            num_radial=128,
            num_blocks=num_blocks,
            emb_size_atom=hidden,
            emb_size_edge=hidden,
            emb_size_trip_in=64,
            emb_size_trip_out=64,
            emb_size_quad_in=32,
            emb_size_quad_out=32,
            emb_size_aint_in=64,
            emb_size_aint_out=64,
            emb_size_rbf=16,
            emb_size_cbf=16,
            emb_size_sbf=32,
            num_before_skip=2,
            num_after_skip=2,
            num_concat=1,
            num_atom=3,
            num_output_afteratom=3,
            num_global_out_layers=2,
            regress_forces=False,
            direct_forces=False,
            use_pbc=True,
            otf_graph=False,
            cutoff=cutoff,
            cutoff_qint=cutoff,
            cutoff_aeaint=cutoff,
            cutoff_aint=cutoff,
            max_neighbors=max_neighbors,
            max_neighbors_qint=max_neighbors_qint,
            max_neighbors_aeaint=min(20, max_neighbors),
            max_neighbors_aint=max_neighbors,
            num_elements=ZDIM,
            quad_interaction=True,
            atom_edge_interaction=True,
            edge_atom_interaction=True,
            atom_interaction=True,
            scale_basis=False,
        )
        # Drop unused scalar energy projection head so all parameters receive gradients.
        self.backbone.out_energy = None
        self.out_norm = nn.LayerNorm(hidden)

    def enc(self, b: dict) -> list[tuple[torch.Tensor, torch.Tensor]]:
        data = SimpleNamespace(
            pos=b["pos"],
            batch=b["batch"],
            atomic_numbers=b["z"],
            natoms=b["natoms"],
            cell=b["cell"],
            pbc=b["pbc"],
            tags=b["tags"],
            edge_index=b["edge_index"],
            cell_offsets=b["cell_offset_f"],
            neighbors=b["neighbors"],
        )
        use_amp = self.use_bf16 and b["pos"].is_cuda
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            out = self.backbone(data)
            x_e = self.backbone.out_mlp_E(torch.cat(out["xs_E"], dim=-1))
        return [(self.out_norm(x_e.float()), b["batch"])]
