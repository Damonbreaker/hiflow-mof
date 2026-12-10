"""CrystalFlow-style joint (lattice k, fractional F, optional atom type A) refinement on SHCF's halo-chunk network
(Ablation 34, ``--flow-lattice`` / ``--atom-type-mode``).

Variables of one periodic cell (column-convention lattice, see ``lattice_polar.py``):

    k in R^6   rotation-invariant polar-decomposition lattice coordinates   L = Q exp(sum k_i B_i)   (Q fixed along the path)
    F          fractional coordinates of every active atom                   r = L f
    A          optional continuous atom-type embedding (fixed | valence_masked | unconstrained)

Linear (CFM) interpolants, exactly CrystalFlow:   k_t=(1-t)k_0+t k_1,  v*^k=k_1-k_0;   F_t=F_0+t wrap(F_1-F_0),  v*^F=wrap(F_1-F_0);
A_t=(1-t)A_0+t A_1.  The coordinate head is SHCF's E(3)-equivariant ``sum of scalar pair weights x unit vectors`` acting on the
CARTESIAN positions ``L_t F_t`` of a halo chunk; its output is converted to a fractional velocity with ``L_t^{-1}`` (so the
loss is the Cartesian-metric norm of the fractional-velocity error). The lattice velocity is a *cell-level, exactly
O(3)-invariant* head: per-edge scalar weights x outer products of the FRACTIONAL edge vectors ``d_f = L_t^{-1}(x_j - x_i)``
(a stress-like symmetric 3x3 in lattice-index space, projected on B_1..B_6) plus pooled invariant node features, averaged over
all chunks of the cell (pooled-chunk-embedding variant of the full-cell periodic graph pass).

Strain prior (calibrated in ``audit_lattice_strain.py``): ``k_0 = k_1 + sigma_k eps`` (PORMake ~ UMA-relaxed cell + noise);
local atomic prior = SHCF's recipe (jitter ``sigma ~ U(0, sigma_local_max)``) applied in fractional space through ``L_1^{-1}``.
Physics: SHCF's t^2-weighted bond + heavy-atom repulsion losses are evaluated on ``x_hat = L_hat F_hat`` where both
``F_hat = F_t + (1-t) v^F`` and ``L_hat = L(Q, k_t + (1-t) v^k)`` are the one-step endpoint predictions.
Inference: Euler (50 steps) in (k, F, A), optional HardFlow (arXiv:2511.08425, Alg. 1) d_min projection for t >= t_start.
"""
from __future__ import annotations

import io
import sys
import warnings
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
A32 = HERE.parent / "ablation_32_seq_phys_chunk_cfm"
for _p in (A32, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from physics import _cov, bond_rep_losses, reference_graph  # noqa: E402
from seq_flow import _centre, cfm_term  # noqa: E402

import elements as E  # noqa: E402
import halo as H  # noqa: E402
from joint_data import collate_joint  # noqa: E402
from joint_flow import JointConfig, JointFlow  # noqa: E402
from joint_net import JointChunkFlowNet  # noqa: E402
from lattice_polar import k_to_sym, lattice_to_polar, polar_to_lattice, right_handed_cell, sym_to_k, wrap_frac  # noqa: E402

CF_MODES = ("fixed", "valence_masked", "unconstrained")
N_PHYS = 2  # fixed (non-learned) invariant stress channels: bond virial and bond fabric tensor
EDGE_SCALE = 10.0  # fractional edge vectors are multiplied by this (A) before the outer product
LS_LAM = 0.1  # ridge of the per-cell least-squares strain estimate (relative to mean diag of A^T A)


# ======================================================================================================================
# network
# ======================================================================================================================
class CrystalFlowNet(JointChunkFlowNet):
    """JointChunkFlowNet + cell-level invariant lattice-velocity head (only built when ``flow_lattice``)."""

    def __init__(self, hidden=128, layers=4, time_dim=64, n_rbf=24, r_cut=4.5, cond=True, d_a=16,
                 flow_lattice: bool = False, lat_channels: int = 4, sigma_k: float = 0.04):
        super().__init__(hidden, layers, time_dim, n_rbf, r_cut, cond, d_a)
        self.flow_lattice, self.sigma_k, self.lat_channels = bool(flow_lattice), float(sigma_k), int(lat_channels)
        if self.flow_lattice:
            self.lat_w = nn.Sequential(nn.Linear(2 * hidden + n_rbf, hidden), nn.SiLU(), nn.Linear(hidden, self.lat_channels))
            self.lat_head = nn.Sequential(
                nn.Linear(hidden + (self.lat_channels + N_PHYS) * 6 + 6 + 12 + hidden + 1, hidden), nn.SiLU(),
                nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 6),
            )
            nn.init.zeros_(self.lat_head[-1].weight)
            nn.init.zeros_(self.lat_head[-1].bias)
            self.lat_skip = nn.Parameter(torch.zeros(6))  # gain on the least-squares strain estimate (starts at 0)
            from physics import _CR
            cr = torch.as_tensor(_CR, dtype=torch.float32)
            self.register_buffer("r_ref", cr[:, None] + cr[None, :])  # (V,V) reference bond lengths; refit from data (set_bond_ref)

    def set_bond_ref(self, table: torch.Tensor) -> None:
        self.r_ref.copy_(table.to(self.r_ref))

    def forward_cf(self, a, pos, is_halo, valid, kind, t, cls, mut, y, y_null, *, z, cell_id, Linv, L, k_t, t_cell, y_cell,
                   ynull_cell, n_cells: int, n_cell_atoms):
        """-> (v_x (B,N,3) Cartesian equivariant, v_a (B,N,d_a) invariant, v_k (n_cells,6) invariant | None).

        ``Linv`` (B,3,3) = L_t^{-1} per chunk (column convention). Everything feeding ``v_k`` is a function of fractional edge
        vectors, relative distances, ``k_t``, ``t``, ``y`` -> exactly invariant to a joint rotation of positions and lattice.
        """
        enc = self.encode(a, pos, is_halo, valid, kind, t, cls, y, y_null)
        v, va = self.heads(enc, pos, is_halo, valid, mut)
        if not self.flow_lattice:
            return v, va, None
        B, N, _ = pos.shape
        h = enc["h"]
        act = (valid & ~is_halo).reshape(-1)
        keep = act[enc["dst"]]  # each ordered pair counted once, centred on an ACTIVE atom
        src, dst, rbf = enc["src"][keep], enc["dst"][keep], enc["rbf"][keep]
        pos_f = pos.reshape(B * N, 3)
        bidx = dst // N
        df = torch.einsum("eij,ej->ei", Linv[bidx], pos_f[src] - pos_f[dst]) * EDGE_SCALE
        f6 = sym_to_k(df[:, :, None] * df[:, None, :])  # (E,6) = <d_f d_f^T, B_i>
        w = self.lat_w(torch.cat([h[dst], h[src], rbf], dim=-1))  # (E,C) learned scalar edge weights
        # fixed physical channels: bond virial  sum (r - r0)/r d_f d_f^T  (stretched bonds -> positive) and bond fabric tensor
        zf = z.reshape(-1)
        r_e = (pos_f[src] - pos_f[dst]).norm(dim=-1).clamp_min(1e-6)
        r0 = self.r_ref[zf[src].clamp(0, self.r_ref.size(0) - 1), zf[dst].clamp(0, self.r_ref.size(0) - 1)]
        bonded = ((r_e < 1.25 * r0) & (r_e > 0.6 * r0) & (zf[src] > 0) & (zf[dst] > 0)).to(pos.dtype)
        w = torch.cat([w, (bonded * (r_e - r0) / r_e * 4.0)[:, None], bonded[:, None]], dim=-1)
        # per-cell least-squares metric estimate: min_G sum_bonds (d_f^T G d_f - r0^2)^2 + lam |g - g_t|^2  (invariant by construction)
        G_t = L.transpose(-1, -2) @ L
        gs = (G_t.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0).clamp_min(1e-6)  # A^2 scale of the metric (conditioning)
        cid_e = cell_id[bidx]
        a_e = f6 / (EDGE_SCALE**2) * gs[cid_e][:, None]  # d_f^T G d_f = a_e . (g/gs)
        AtA = torch.zeros(n_cells, 6, 6, device=pos.device, dtype=pos.dtype).index_add_(0, cid_e, bonded[:, None, None] * a_e[:, :, None] * a_e[:, None, :])
        Atq = torch.zeros(n_cells, 6, device=pos.device, dtype=pos.dtype).index_add_(0, cid_e, (bonded * r0.square())[:, None] * a_e)
        g_t = sym_to_k(G_t) / gs[:, None]
        lam = LS_LAM * AtA.diagonal(dim1=-2, dim2=-1).mean(-1) + 1e-6
        eye6 = torch.eye(6, device=pos.device, dtype=pos.dtype)[None]
        g_star = torch.linalg.solve(AtA + lam[:, None, None] * eye6, (Atq + lam[:, None] * g_t)[..., None]).squeeze(-1)
        dG = k_to_sym((g_star - g_t) * gs[:, None])
        X = torch.linalg.solve(G_t, dG)
        dk_est = 0.5 * sym_to_k(0.5 * (X + X.transpose(-1, -2)))  # first-order d log P = (1/2) G^-1 dG
        chunk_S = torch.zeros(B, self.lat_channels + N_PHYS, 6, device=pos.device, dtype=pos.dtype).index_add_(0, bidx, w[:, :, None] * f6[:, None, :])
        actv = act.view(B, N)
        hsum = (h.view(B, N, -1) * actv[..., None].to(h.dtype)).sum(1)
        n_chunk = actv.sum(1).to(pos.dtype)
        n_c = torch.zeros(n_cells, device=pos.device, dtype=pos.dtype).index_add_(0, cell_id, n_chunk).clamp_min(1.0)
        cell_S = torch.zeros(n_cells, self.lat_channels + N_PHYS, 6, device=pos.device, dtype=pos.dtype).index_add_(0, cell_id, chunk_S) / n_c[:, None, None]
        cell_h = torch.zeros(n_cells, h.size(-1), device=pos.device, dtype=h.dtype).index_add_(0, cell_id, hsum) / n_c[:, None]
        g = self.time_mlp(self.time_emb(t_cell))
        if self.use_cond:
            c = self.cond_mlp(y_cell.view(-1, 1).to(pos.dtype))
            if ynull_cell is not None:
                c = torch.where(ynull_cell[:, None], self.null_cond[None].expand_as(c), c)
            g = g + c
        n_feat = (n_cell_atoms.to(pos.dtype).clamp_min(1.0).log() / 6.0)[:, None]
        om = (1.0 - t_cell).clamp_min(0.0)[:, None] + 0.05
        inp = torch.cat([cell_h, cell_S.flatten(1) / 16.0, k_t / 3.0, dk_est * 10.0, dk_est / om * 10.0, g, n_feat], dim=-1)
        vk = self.lat_head(inp) * self.sigma_k + self.lat_skip * dk_est / om
        return v, va, vk


# ======================================================================================================================
# config / model
# ======================================================================================================================
@dataclass
class CFConfig(JointConfig):
    atom_type_mode: str = "fixed"
    flow_lattice: bool = False
    sigma_k: float = 0.04  # lattice strain prior (calibrate with audit_lattice_strain.py)
    w_k: float = 1.0
    lat_channels: int = 4


def project_dmin(pos, act, valid, d_min: float = 0.85, n_inner: int = 25):
    """HardFlow feasibility projection onto {all pair distances >= d_min} (alternating pair projections; halo / pad atoms are fixed):
    a violating pair is pushed apart along its axis, split 50/50 between two active atoms and entirely onto the active atom of an
    active-halo pair. Unlike ``paper_artifacts/ablation_hardflow_ab32.project_min_dist`` there is no proximal pull-back, so the
    returned point actually satisfies d >= d_min (up to the iteration tolerance) while violating atoms move the minimum amount."""
    y = pos.clone()
    N = pos.size(1)
    eye = torch.eye(N, dtype=torch.bool, device=pos.device)[None]
    pair_ok = valid[:, :, None] & valid[:, None, :] & ~eye & (act[:, :, None] | act[:, None, :])
    ai, aj = act[:, :, None].to(pos.dtype), act[:, None, :].to(pos.dtype)
    share = ai / (ai + aj).clamp_min(1.0)  # fraction of the correction applied to atom i
    for _ in range(n_inner):
        diff = y[:, :, None, :] - y[:, None, :, :]
        d = diff.norm(dim=-1).clamp_min(1e-8)
        pair = pair_ok & (d < d_min)
        if not bool(pair.any()):
            break
        push = (share * (d_min - d) / d)[..., None] * diff * pair[..., None]
        y = y + push.sum(2) * act[..., None]
    return torch.where(act[..., None], y, pos)


class JointCrystalFlow(JointFlow):
    def __init__(self, cfg: CFConfig | None = None):
        cfg = cfg or CFConfig()
        if cfg.atom_type_mode not in CF_MODES:
            raise ValueError(f"atom_type_mode must be one of {CF_MODES}")
        super().__init__(cfg)
        c = self.cfg
        self.net = CrystalFlowNet(c.hidden, c.layers, c.time_dim, c.n_rbf, c.r_cut, c.cond, c.d_a, c.flow_lattice, c.lat_channels, c.sigma_k)

    # ---- helpers ----------------------------------------------------------------------------------------
    @staticmethod
    def _frac(Linv_b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bij,bnj->bni", Linv_b, x)

    # ---- training ---------------------------------------------------------------------------------------
    def forward_loss(self, batch: dict[str, torch.Tensor], gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:  # type: ignore[override]
        c = self.cfg
        z1, x1r = batch["z"], batch["x"]
        valid, is_halo, kind, y, cls = batch["valid"], batch["is_halo"], batch["kind"], batch["y"], batch["cls"]
        pvec, pz = batch["pvec"], batch["pz"]
        cid, L1, cent, first, ncell = batch["cell_id"], batch["L"], batch["cent"], batch["cell_first"], batch["n_cell_atoms"]
        valid, is_halo, act = self._masks(valid, is_halo)
        B, C, dev = x1r.size(0), L1.size(0), x1r.device
        fl = bool(c.flow_lattice)
        mut, allowed = self.site_masks(z1, act, cls)
        z0, corrupt = self._corrupt(z1, mut, allowed, gen)
        mf = mut[..., None].to(x1r.dtype)

        # ---- lattice: k_t on the linear path, Q fixed ---------------------------------------------------
        Q1, k1 = lattice_to_polar(L1)
        t_c = torch.rand(C, device=dev, generator=gen)
        k0 = k1 + c.sigma_k * torch.randn(k1.shape, device=dev, generator=gen) if fl else k1
        kt = (1 - t_c[:, None]) * k0 + t_c[:, None] * k1
        Lt = polar_to_lattice(Q1, kt) if fl else L1
        t = t_c[cid]
        tt = t[:, None, None]
        y_null = (torch.rand(C, device=dev, generator=gen) < c.p_uncond)[cid]

        # ---- types (identical to JointFlow) -------------------------------------------------------------
        code1 = self.code[z1]
        a0 = torch.where(mut[..., None], self.code[z0] + c.sigma_a * torch.randn(code1.shape, device=dev, generator=gen), code1)
        a_t = torch.where(mut[..., None], (1 - tt) * a0 + tt * code1, code1)
        x1_src = x1r
        term = corrupt & torch.isin(cls, torch.tensor([E.TERM_H, E.TERM_X], device=dev)) & (pvec.norm(dim=-1) > 1e-6)
        if bool(term.any()):
            rp, r1, r0 = _cov(pz), _cov(z1), _cov(z0)
            dlen = pvec.norm(dim=-1).clamp_min(1e-6)
            new_len = dlen * (rp + r0) / (rp + r1).clamp_min(1e-6)
            x1_src = torch.where(term[..., None], x1r + pvec - pvec / dlen[..., None] * new_len[..., None], x1r)

        # ---- fractional coordinates: F_0 = F_1 + L_1^{-1}(SHCF local jitter);  F_t = F_0 + t wrap(F_1 - F_0) ----
        x0r = self.make_x0(x1_src, act, gen)
        Linv1 = torch.linalg.inv(L1)[cid]
        dF = self._frac(Linv1, x0r - x1r) * act[..., None]  # F_0 - F_1
        dFw = wrap_frac(-dF)  # wrap(F_1 - F_0)
        F1 = self._frac(Linv1, x1r + cent[:, None, :])
        Ft = torch.where(act[..., None], F1 + dF + tt * dFw, F1)
        Lt_b = Lt[cid]
        pos_t = torch.einsum("bij,bnj->bni", Lt_b, Ft)
        a_ = act[..., None].to(pos_t.dtype)
        pos_in = pos_t - (pos_t * a_).sum(1, keepdim=True) / a_.sum(1, keepdim=True).clamp_min(1.0)
        if c.halo_noise > 0 and not c.no_halo:
            pos_in = pos_in + torch.randn(pos_in.shape, device=dev, generator=gen) * c.halo_noise * (valid & is_halo)[..., None].to(pos_in.dtype)
        Linv_t = torch.linalg.inv(Lt)[cid] if fl else Linv1
        v, va, vk = self.net.forward_cf(
            a_t, pos_in, is_halo, valid, kind, t, cls, mut, y, y_null, z=z0, cell_id=cid, Linv=Linv_t, L=Lt, k_t=kt, t_cell=t_c,
            y_cell=y[first], ynull_cell=y_null[first], n_cells=C, n_cell_atoms=ncell,
        )
        v_star = torch.einsum("bij,bnj->bni", Lt_b, dFw) * act[..., None]  # Cartesian image of v*^F = wrap(F_1 - F_0)
        l_cfm = cfm_term(v, v_star, act, c.center_cfm)
        _, mp = _centre(v, act)
        _, mt = _centre(v_star, act)
        l_mean = (mp - mt).square().sum(-1).mean()
        nm = mut.sum().clamp_min(1)
        va_star = (code1 - a0) * mf
        l_a = ((va - va_star).square().sum(-1) * mut).sum() / nm
        a_hat = a_t + (1 - tt) * va
        lg = self.logits(a_hat).masked_fill(~allowed, -1e4)
        ce = nn.functional.cross_entropy(lg.view(-1, lg.size(-1)), z1.view(-1), reduction="none").view_as(z1)
        l_ce = (ce * mut).sum() / nm
        self._dbg = {"k0": k0.detach(), "k1": k1.detach(), "t": t_c.detach()}  # diagnostics only
        if fl:
            l_k = (((vk - (k1 - k0)) / c.sigma_k).square().sum(-1)).mean()
            k_hat = kt + (1 - t_c[:, None]) * vk
            L_hat = polar_to_lattice(Q1, k_hat)
        else:
            l_k = torch.zeros((), device=dev)
            k_hat, L_hat = kt, L1

        # ---- endpoint prediction in (F, L), physics on Cartesian x_hat = L_hat F_hat -----------------------
        F_hat = Ft + (1 - tt) * self._frac(Linv_t, v) * act[..., None]
        x_hat = torch.einsum("bij,bnj->bni", L_hat[cid], F_hat)
        bond, nonbond, d_ref = reference_graph(x1r, z1, valid, is_halo, c.bond_mult)
        l_bond, l_rep = bond_rep_losses(
            x_hat, bond, nonbond, d_ref, act.sum(1), c.rep_d0, t_weight=t**c.phys_t_power,
            z=z1, rep_heavy_only=c.rep_heavy_only, rep_d0_h=c.rep_d0_h,
        )
        loss = l_cfm + c.w_bond * l_bond + c.w_rep * l_rep + c.w_mean * l_mean + c.w_a * l_a + c.w_ce * l_ce + c.w_k * l_k
        with torch.no_grad():
            na = act.sum().clamp_min(1)
            x1abs = x1r + cent[:, None, :]
            ctr = lambda x: x - (x * a_).sum(1, keepdim=True) / a_.sum(1, keepdim=True).clamp_min(1.0)  # noqa: E731 (chunk-centred)
            rmsd1 = (((ctr(x_hat) - ctr(x1abs)).square().sum(-1) * act).sum() / na).sqrt()
            pred = self.decode(a_hat, z1, mut, allowed)
            nc = corrupt.sum().clamp_min(1)
            out = {
                "loss": loss, "l_cfm": l_cfm.detach(), "l_bond": l_bond.detach(), "l_rep": l_rep.detach(), "l_a": l_a.detach(),
                "l_ce": l_ce.detach(), "l_k": l_k.detach(), "rmsd_x1hat": rmsd1,
                "type_acc": ((pred == z1) & mut).sum() / nm, "corrupt_restored": ((pred == z1) & corrupt).sum() / nc,
                "mut_frac": mut.sum() / na,
                "k_rmse_0": (k0 - k1).square().mean().sqrt() if fl else torch.zeros((), device=dev),
                "k_rmse_hat": (k_hat - k1).square().mean().sqrt() if fl else torch.zeros((), device=dev),
            }
        return out

    # ---- inference --------------------------------------------------------------------------------------
    def _vel_cf(self, a, F, k, t_val: float, ctx: dict, cfg_scale: float):
        fl = bool(self.cfg.flow_lattice) and ctx["flow_lattice"]
        cid, Q = ctx["cid"], ctx["Q"]
        L = polar_to_lattice(Q, k)
        Linv = torch.linalg.inv(L)[cid]
        pos = torch.einsum("bij,bnj->bni", L[cid], F)
        a_ = ctx["act"][..., None].to(pos.dtype)
        pos = pos - (pos * a_).sum(1, keepdim=True) / a_.sum(1, keepdim=True).clamp_min(1.0)
        B, C = F.size(0), Q.size(0)
        t = torch.full((B,), t_val, device=F.device, dtype=F.dtype)
        t_c = torch.full((C,), t_val, device=F.device, dtype=F.dtype)
        args = dict(z=ctx["z"], cell_id=cid, Linv=Linv, L=L, k_t=k, t_cell=t_c, n_cells=C, n_cell_atoms=ctx["ncell"])
        y, first = ctx["y"], ctx["first"]
        v, va, vk = self.net.forward_cf(a, pos, ctx["is_halo"], ctx["valid"], ctx["kind"], t, ctx["cls"], ctx["mut"], y, None,
                                        y_cell=y[first], ynull_cell=None, **args)
        if cfg_scale != 1.0 and self.cfg.cond:
            yn = torch.ones(B, dtype=torch.bool, device=F.device)
            v0, va0, vk0 = self.net.forward_cf(a, pos, ctx["is_halo"], ctx["valid"], ctx["kind"], t, ctx["cls"], ctx["mut"], y, yn,
                                               y_cell=y[first], ynull_cell=torch.ones(C, dtype=torch.bool, device=F.device), **args)
            v, va = v0 + cfg_scale * (v - v0), va0 + cfg_scale * (va - va0)
            if vk is not None:
                vk = vk0 + cfg_scale * (vk - vk0)
        vF = torch.einsum("bij,bnj->bni", Linv, v) * ctx["act"][..., None]
        return vF, va, (vk if fl else torch.zeros_like(k)), L

    @torch.no_grad()
    def sample_cf(
        self, batch: dict[str, torch.Tensor], n_steps: int = 50, cfg_scale: float = 1.0, sigma_a: float | None = None,
        freeze_types: bool = False, flow_lattice: bool | None = None, hardflow: bool = False, d_min: float = 0.85,
        t_start: float = 0.5, generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        """Euler / HardFlow integration from the INPUT (PORMake) state. ``batch['L']`` is the input lattice (column convention) and
        ``batch['x'] (+ batch['cent'])`` the input geometry. Returns F (B,N,3 absolute fractional), k, L, z_out, diagnostics."""
        c = self.cfg
        z0, xr = batch["z"], batch["x"]
        valid, is_halo, kind, y, cls = batch["valid"], batch["is_halo"], batch["kind"], batch["y"], batch["cls"]
        cid, L_in, cent, ncell = batch["cell_id"], batch["L"], batch["cent"], batch["n_cell_atoms"]
        first = batch["cell_first"]
        valid, is_halo, act = self._masks(valid, is_halo)
        fl = bool(c.flow_lattice) if flow_lattice is None else (bool(flow_lattice) and bool(c.flow_lattice))
        mut, allowed = self.site_masks(z0, act, cls)
        sa = c.sigma_a if sigma_a is None else float(sigma_a)
        code0 = self.code[z0]
        a = torch.where(mut[..., None], code0 + sa * torch.randn(code0.shape, device=xr.device, generator=generator), code0)
        Q, k = lattice_to_polar(L_in)
        k_in = k.clone()
        F_in = self._frac(torch.linalg.inv(L_in)[cid], xr + cent[:, None, :])
        F = F_in.clone()
        mut_flow = mut & (not freeze_types)
        ctx = dict(z=z0, cid=cid, Q=Q, act=act, is_halo=is_halo, valid=valid, kind=kind, cls=cls, mut=mut_flow, y=y, first=first, ncell=ncell, flow_lattice=fl)
        n_steps = max(int(n_steps), 1)
        dt = 1.0 / n_steps
        for s in range(n_steps):
            t0, t1 = s * dt, min((s + 1) * dt, 1.0)
            vF, va, vk, _ = self._vel_cf(a, F, k, t0, ctx, cfg_scale)
            F_bar = torch.where(act[..., None], F + dt * vF, F_in)
            k_bar = k + dt * vk if fl else k
            a_bar = a + dt * va
            if hardflow and (t1 >= t_start or s == n_steps - 1):
                vF2, _, vk2, L_n = self._vel_cf(a_bar, F_bar, k_bar, t1, ctx, cfg_scale)
                F_N = torch.where(act[..., None], F_bar + (1 - t1) * vF2, F_in)
                k_N = k_bar + (1 - t1) * vk2 if fl else k_bar
                w_F = torch.where(act[..., None], F_bar - t1 * vF2, F_in)
                L_N = polar_to_lattice(Q, k_N)
                pos_N = torch.einsum("bij,bnj->bni", L_N[cid], F_N)
                pos_star = project_dmin(pos_N, act, valid, d_min)
                F_star = torch.where(act[..., None], self._frac(torch.linalg.inv(L_N)[cid], pos_star), F_in)
                F = torch.where(act[..., None], t1 * F_star + (1 - t1) * w_F, F_in)
                k = k_bar  # t1 k_N + (1-t1)(k_bar - t1 vk2) == k_bar
            else:
                F, k = F_bar, k_bar
            a = a_bar
        F = torch.where(act[..., None], F, F_in)
        z_out = z0 if freeze_types else self.decode(a, z0, mut, allowed)
        return {"F": F, "k": k, "k_in": k_in, "L": polar_to_lattice(Q, k), "z": z_out, "mut": mut, "changed": (z_out != z0) & mut}

    # ---- io ---------------------------------------------------------------------------------------------
    def bundle(self) -> dict[str, Any]:
        return {"cfg": asdict(self.cfg), "state_dict": self.state_dict(), "joint": True, "crystalflow": True}

    @classmethod
    def load_bundle(cls, path: str, map_location="cpu") -> "JointCrystalFlow":  # type: ignore[override]
        blob = torch.load(path, map_location=map_location, weights_only=False)
        known = {f.name for f in fields(CFConfig)}
        m = cls(CFConfig(**{k: v for k, v in dict(blob.get("cfg") or {}).items() if k in known}))
        m.load_state_dict(blob["state_dict"])
        return m


# ======================================================================================================================
# data: one item = one cell with its chunks (the lattice head pools over the chunks of a cell)
# ======================================================================================================================
def fit_bond_reference(rows: list[dict], max_chunks: int = 20000, min_count: int = 5, seed: int = 0) -> torch.Tensor:
    """(V,V) mean RELAXED bond length per element pair from a joint cache (bonded: d < 1.25 r_cov-sum), fallback = covalent sum.
    The lattice head's least-squares strain estimate compares observed bond lengths to this table."""
    from physics import _CR

    V = len(_CR)
    cr = np.asarray(_CR, dtype=np.float64)
    tab = cr[:, None] + cr[None, :]
    sm, cn = np.zeros((V, V)), np.zeros((V, V))
    idx = np.arange(len(rows))
    if len(rows) > max_chunks:
        idx = np.random.default_rng(seed).choice(len(rows), max_chunks, replace=False)
    for i in idx:
        r = rows[int(i)]
        za = np.asarray(r["z"], dtype=np.int64)
        zh = np.asarray(r["hz"], dtype=np.int64)
        xa = np.asarray(r["x"], dtype=np.float64)
        xh = np.asarray(r["hx"], dtype=np.float64).reshape(-1, 3)
        zz, xx = np.concatenate([za, zh]), np.concatenate([xa, xh])
        na = len(za)
        d = np.linalg.norm(xx[:na, None, :] - xx[None, :, :], axis=-1)
        c = cr[np.clip(zz, 0, V - 1)]
        cs = c[:na, None] + c[None, :]
        m = (d < 1.25 * cs) & (d > 0.6 * cs)
        m[np.arange(na), np.arange(na)] = False
        ii, jj = np.nonzero(m)
        np.add.at(sm, (zz[ii], zz[jj]), d[ii, jj])
        np.add.at(cn, (zz[ii], zz[jj]), 1.0)
    tab = np.where(cn >= min_count, sm / np.maximum(cn, 1.0), tab)
    tab = 0.5 * (tab + tab.T)
    return torch.as_tensor(tab, dtype=torch.float32)


def _L_col_right(cell_rows: np.ndarray) -> np.ndarray:
    c, _ = right_handed_cell(np.asarray(cell_rows, dtype=np.float64))
    return c.T.copy()


class CellGroupDataset(torch.utils.data.Dataset):
    """Groups a joint cache (``joint_data.py build``, rows must carry ``cent``) by source cell."""

    def __init__(self, cache_path, *, y_mean=None, y_std=None, limit_cells: int = 0):
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        self.meta = blob.get("meta", {})
        rows = blob["chunks"]
        if rows and "cent" not in rows[0]:
            raise SystemExit(f"{cache_path}: rows lack 'cent' - rebuild the cache with the current joint_data.py build")
        cells = {c["mid"]: c for c in self.meta.get("cells", [])}
        self.y_mean = float(self.meta.get("y_mean", 0.0) if y_mean is None else y_mean)
        ys = float(self.meta.get("y_std", 1.0) if y_std is None else y_std)
        self.y_std = ys if abs(ys) > 1e-8 else 1.0
        groups: dict[str, list] = {}
        for r in rows:
            groups.setdefault(r["material_id"], []).append(r)
        self.items = []
        for mid, rs in groups.items():
            if mid not in cells:
                continue
            ch = []
            for r in rs:
                r = dict(r)
                y = float(r["y"])
                r["y_std"] = (y - self.y_mean) / self.y_std if np.isfinite(y) else 0.0
                ch.append(r)
            self.items.append({"mid": mid, "chunks": ch, "L": _L_col_right(cells[mid]["cell"]), "n": int(cells[mid]["n"])})
            if limit_cells and len(self.items) >= limit_cells:
                break

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_cells(items: list[dict]) -> dict[str, torch.Tensor]:
    rows, cid, first = [], [], []
    for ci, it in enumerate(items):
        first.append(len(rows))
        for r in it["chunks"]:
            rows.append(r)
            cid.append(ci)
    b = collate_joint(rows)
    b["cell_id"] = torch.tensor(cid, dtype=torch.long)
    b["cell_first"] = torch.tensor(first, dtype=torch.long)
    b["L"] = torch.as_tensor(np.stack([it["L"] for it in items]), dtype=torch.float32)
    b["cent"] = torch.as_tensor(np.stack([np.asarray(r["cent"]) for r in rows]), dtype=torch.float32)
    b["n_cell_atoms"] = torch.tensor([it["n"] for it in items], dtype=torch.float32)
    return b


# ======================================================================================================================
# inference on a CIF: PORMake cell -> refined (types, fractional coords, cell)
# ======================================================================================================================
def load_cf_model(ckpt, device="cpu", atom_type_mode: str | None = None):
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model = JointCrystalFlow.load_bundle(str(ckpt), map_location=device).to(device).eval()
    if atom_type_mode:
        model.cfg.atom_type_mode = atom_type_mode
    return model, float(blob.get("y_mean", 0.0)), float(blob.get("y_std", 1.0)) or 1.0


def refine_cell_cf(
    model: JointCrystalFlow, Z: np.ndarray, frac: np.ndarray, cell: np.ndarray, *, y: float, y_mean: float = 0.0, y_std: float = 1.0,
    n_steps: int = 50, cfg_scale: float = 1.0, device="cpu", seed: int = 0, freeze_types: bool = False, flow_lattice: bool = True,
    hardflow: bool = False, d_min: float = 0.85, t_start: float = 0.5, schedule: str = "sequential", lattice_stages=("linker",),
    move_single_metals: bool = False, sigma_a: float | None = None, n_max: int = H.N_MAX,
):
    """Returns (Z_new, frac_new (wrapped), cell_out (rows), info). ``schedule``: ``sequential`` = SHCF's metal -> linker stages with
    halos rebuilt from the updated cell, lattice flowed only in ``lattice_stages``; ``joint`` = one parallel stage over all chunks."""
    from ase import Atoms

    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    cell_rh, flipped = right_handed_cell(np.asarray(cell, dtype=np.float64))
    cart0 = np.asarray(frac, dtype=np.float64) @ np.asarray(cell, dtype=np.float64)
    rec = H.build_cell_record(np.asarray(Z), cart0 @ np.linalg.inv(cell_rh), cell_rh)
    rec.cell = cell_rh.copy()
    Zc = rec.atom_types.copy()
    Z0 = Zc.copy()
    n = len(Zc)
    ystd = (y - y_mean) / (y_std or 1.0) if np.isfinite(y) else 0.0
    cell_cur = cell_rh.copy()
    cart = cart0.copy()
    F_all = cart @ np.linalg.inv(cell_cur)  # unwrapped absolute fractional
    changed = np.zeros(n, dtype=bool)
    info: dict = {"stages": [], "atom_type_mode": model.cfg.atom_type_mode, "flow_lattice": bool(flow_lattice and model.cfg.flow_lattice),
                  "schedule": schedule, "hardflow": bool(hardflow), "left_handed_input_flipped": bool(flipped)}
    model.eval()
    if schedule == "sequential":
        stages = [("metal", ("metal",)), ("linker", ("linker",))]
    elif schedule == "joint":
        stages = [("joint", ("metal", "linker"))]
    else:
        raise ValueError("schedule must be sequential|joint")
    k_first = None
    for sname, kinds in stages:
        rec.cell = cell_cur.copy()
        rec.rel = (cart - rec.cent[rec.sbu]).astype(rec.rel.dtype)
        rec.atom_types = Zc.copy()
        ids: list[int] = []
        for kd in kinds:
            ids += H.chunk_ids(rec, kd, n_max, n_min=1 if kd == "metal" else None)
        st = {"stage": sname, "n_chunks": len(ids), "n_type_changes": 0, "lattice_flowed": False}
        if not ids:
            info["stages"].append(st)
            continue
        cls_all, parent, pvec = E.classify_atoms(Atoms(numbers=Zc, positions=cart, cell=cell_cur, pbc=True))
        halos = H.build_halos(rec, rec.rel, ids, r_halo=float(model.cfg.r_halo), max_halo=int(model.cfg.max_halo))
        chunks = []
        for s in ids:
            it = H.sample_dict(rec, rec.rel, s, halos[s], y=y)
            idx = it["atom_indices"]
            it.update(y_std=ystd, cent=np.asarray(rec.cent[s], dtype=np.float64), cls=cls_all[idx].astype(np.int8),
                      pvec=pvec[idx].astype(np.float32), pz=np.where(parent[idx] >= 0, Zc[np.maximum(parent[idx], 0)], 0).astype(np.int16))
            chunks.append(it)
        batch = {k_: (v_.to(dev) if torch.is_tensor(v_) else v_) for k_, v_ in collate_cells([{"chunks": chunks, "L": cell_cur.T.copy(), "n": n}]).items()}
        do_lat = bool(flow_lattice) and bool(model.cfg.flow_lattice) and (sname in lattice_stages or sname == "joint")
        out = model.sample_cf(batch, n_steps=n_steps, cfg_scale=cfg_scale, sigma_a=sigma_a, freeze_types=freeze_types, flow_lattice=do_lat,
                              hardflow=hardflow, d_min=d_min, t_start=t_start, generator=gen)
        F_out = out["F"].double().cpu().numpy()
        z_out = out["z"].cpu().numpy().astype(np.int64)
        for b, it in enumerate(chunks):
            a_n = len(it["z"])
            idx = np.where(rec.sbu == int(it["sbu_index"]))[0]
            if a_n == 1 and int(rec.kind[int(it["sbu_index"])]) == H.KIND_METAL and not move_single_metals:
                pass  # type flow only; coordinates follow the cell affinely
            else:
                F_all[idx] = F_out[b, :a_n]
            zn = z_out[b, :a_n]
            diff = zn != Zc[idx]
            if diff.any():
                st["n_type_changes"] += int(diff.sum())
                changed[idx[diff]] = True
            Zc[idx] = zn
        if do_lat:
            cell_new = out["L"][0].double().cpu().numpy().T
            st.update(lattice_flowed=True, k_in=out["k_in"][0].tolist(), k_out=out["k"][0].tolist())
            k_first = k_first if k_first is not None else out["k_in"][0].tolist()
            cell_cur = cell_new
        cart = F_all @ cell_cur
        info["stages"].append(st)
    frac_new = (F_all % 1.0)
    v_in, v_out = abs(np.linalg.det(cell_rh)), abs(np.linalg.det(cell_cur))
    disp = np.linalg.norm(cart - cart0, axis=1)
    info.update(
        n_atoms=int(n), n_type_changed=int(changed.sum()), frac_type_changed=float(changed.mean()), volume_ratio_pred=float(v_out / v_in),
        k_in=k_first, k_out=list(map(float, lattice_to_polar(torch.as_tensor(cell_cur.T[None]))[1][0])),
        max_atom_shift=float(disp.max()) if n else 0.0, mean_atom_shift=float(disp.mean()) if n else 0.0,
    )
    return Zc.copy(), frac_new, cell_cur, info
