"""Physics-informed halo chunk CFM (Ablation 32): strained start -> clean chunk, halo as fixed context.

Training pair (active chunk is strained, halo atoms keep their true x1 positions in x_t / x_hat):
  x1 = true chunk coordinates (ARC)
  x0 = R(x1 - c) + c + shift + jitter          (R: random rotation <= max_rot_deg about the chunk centroid c,
                                                shift: rigid translation ~ N(0, shift_sigma^2 I) relative to the halo,
                                                jitter: zero-mean N(0, s^2), s ~ U(0, sigma_local_max) per chunk, and
                                                s = 0 on a fraction p_clean_internal of the chunks -> clean rings)
  x_t = (1-t) x0 + t x1,   v* = x1 - x0
  network input: active atoms at x_t, halo at x1 + N(0, halo_noise^2)   (input only; targets / physics use clean x1)
Loss on the implied endpoint x1_hat = x_t + (1-t) v_pred:
  L = L_cfm (UNcentred velocity MSE on active atoms, so rigid translation is learnt)
      + t^2 * (w_bond L_bond + w_rep L_rep)   (per-graph time weight)
y* conditioning with classifier-free dropout (p_uncond): a learned null embedding replaces y* with prob p_uncond.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn as nn

from hiflow_mof.stage3_shcf.physics import BOND_MULT, REP_D0, REP_D0_H, bond_rep_losses, random_rotations, reference_graph
from hiflow_mof.stage3_shcf.seq_net import ChunkFlowNet


@dataclass
class FlowConfig:
    hidden: int = 128
    layers: int = 4
    time_dim: int = 64
    n_rbf: int = 24
    r_cut: float = 4.5
    r_halo: float = 3.5
    max_halo: int = 96
    cond: bool = True
    sigma_local_max: float = 0.08  # per-chunk jitter sigma ~ U(0, sigma_local_max)
    p_clean_internal: float = 0.25  # fraction of chunks with sigma_local = 0 (only rigid shift + rotation)
    max_rot_deg: float = 5.0
    p_uncond: float = 0.1
    w_bond: float = 20.0
    w_rep: float = 5.0
    rep_d0: float = REP_D0
    rep_d0_h: float = REP_D0_H
    rep_heavy_only: bool = False  # True: non-H pairs use rep_d0, H-involving pairs use rep_d0_h
    bond_mult: float = BOND_MULT
    shift_sigma: float = 0.15  # rigid translation of the active chunk relative to the halo in x0 (A, per axis)
    halo_noise: float = 0.04  # A, halo coordinates seen by the network during training (never the targets)
    center_cfm: bool = False  # True = old behaviour (centred L_cfm, cannot learn rigid translation)
    phys_t_power: float = 2.0  # L_bond / L_rep are multiplied by t ** phys_t_power
    w_mean: float = 0.0  # extra weight on the mean-velocity term (redundant when L_cfm is uncentred)
    no_halo: bool = False  # ablation: drop halo atoms from the graph (active-only)


def _centre(v: torch.Tensor, act: torch.Tensor):
    n = act.sum(1).clamp_min(1)[:, None]
    m = (v * act[..., None]).sum(1) / n
    return (v - m[:, None, :]) * act[..., None], m


def cfm_term(v: torch.Tensor, v_star: torch.Tensor, act: torch.Tensor, centre: bool = False) -> torch.Tensor:
    """Velocity MSE (sum over xyz, mean over active atoms). ``centre=False`` keeps the rigid-translation component."""
    if centre:
        v, _ = _centre(v, act)
        v_star, _ = _centre(v_star, act)
    return ((v - v_star).square().sum(-1) * act).sum() / act.sum().clamp_min(1)


class SeqPhysFlow(nn.Module):
    def __init__(self, cfg: FlowConfig | None = None):
        super().__init__()
        self.cfg = cfg or FlowConfig()
        c = self.cfg
        self.net = ChunkFlowNet(c.hidden, c.layers, c.time_dim, c.n_rbf, c.r_cut, c.cond)

    # ---- x0 construction -------------------------------------------------------------------------------
    def make_x0(
        self, x1: torch.Tensor, act: torch.Tensor, gen: torch.Generator | None = None, return_sigma: bool = False
    ):
        c = self.cfg
        B = x1.size(0)
        a = act[..., None].to(x1.dtype)
        n = act.sum(1).clamp_min(1)[:, None, None].to(x1.dtype)
        cen = (x1 * a).sum(1, keepdim=True) / n
        sig = torch.rand(B, 1, 1, device=x1.device, generator=gen) * c.sigma_local_max
        clean = torch.rand(B, 1, 1, device=x1.device, generator=gen) < c.p_clean_internal
        sig = torch.where(clean, torch.zeros_like(sig), sig)
        noise = torch.randn(x1.shape, device=x1.device, generator=gen) * sig * a
        noise = (noise - (noise.sum(1, keepdim=True) / n)) * a  # zero mean over the active chunk
        R = random_rotations(B, c.max_rot_deg, x1.device, gen)
        x0 = cen + torch.einsum("bij,bnj->bni", R, x1 - cen) + noise
        if c.shift_sigma > 0:
            x0 = x0 + torch.randn(B, 1, 3, device=x1.device, generator=gen) * c.shift_sigma
        x0 = torch.where(act[..., None], x0, x1)  # halo / padding: untouched
        return (x0, sig.view(B)) if return_sigma else x0

    def _masks(self, valid: torch.Tensor, is_halo: torch.Tensor):
        """Apply optional no-halo ablation: drop halo atoms from the graph entirely."""
        if self.cfg.no_halo:
            valid = valid & ~is_halo
            is_halo = torch.zeros_like(is_halo)
        act = valid & ~is_halo
        return valid, is_halo, act

    def _velocity(self, z, x, is_halo, valid, kind, t, y, cfg_scale: float):
        B = x.size(0)
        v = self.net(z, x, is_halo, valid, kind, t, y, None)
        if cfg_scale != 1.0 and self.cfg.cond:
            v0 = self.net(z, x, is_halo, valid, kind, t, y, torch.ones(B, dtype=torch.bool, device=x.device))
            v = v0 + cfg_scale * (v - v0)
        return v

    # ---- training ---------------------------------------------------------------------------------------
    def forward_loss(self, batch: dict[str, torch.Tensor], gen: torch.Generator | None = None) -> dict[str, torch.Tensor]:
        c = self.cfg
        z, x1 = batch["z"], batch["x"]
        valid, is_halo, kind, y = batch["valid"], batch["is_halo"], batch["kind"], batch["y"]
        valid, is_halo, act = self._masks(valid, is_halo)
        B = x1.size(0)
        x0 = self.make_x0(x1, act, gen)
        t = torch.rand(B, device=x1.device, generator=gen)
        tt = t[:, None, None]
        x_t = torch.where(act[..., None], (1 - tt) * x0 + tt * x1, x1)  # halo stays at the true x1 position
        x_in = x_t
        if c.halo_noise > 0 and not c.no_halo:  # network INPUT only; targets / physics use the clean halo
            hn = torch.randn(x1.shape, device=x1.device, generator=gen) * c.halo_noise
            x_in = x_t + hn * (valid & is_halo)[..., None].to(x1.dtype)
        y_null = torch.rand(B, device=x1.device, generator=gen) < c.p_uncond
        v = self.net(z, x_in, is_halo, valid, kind, t, y, y_null)
        v_star = (x1 - x0) * act[..., None]

        l_cfm = cfm_term(v, v_star, act, c.center_cfm)
        _, mp = _centre(v, act)
        _, mt = _centre(v_star, act)
        l_mean = (mp - mt).square().sum(-1).mean()

        x_hat = x_t + (1 - tt) * v  # halo / pad: v == 0 and x_t == x1 -> stays at the true halo position
        bond, nonbond, d_ref = reference_graph(x1, z, valid, is_halo, c.bond_mult)
        l_bond, l_rep = bond_rep_losses(
            x_hat, bond, nonbond, d_ref, act.sum(1), c.rep_d0, t_weight=t**c.phys_t_power,
            z=z, rep_heavy_only=c.rep_heavy_only, rep_d0_h=c.rep_d0_h,
        )
        loss = l_cfm + c.w_bond * l_bond + c.w_rep * l_rep + c.w_mean * l_mean
        with torch.no_grad():
            na = act.sum().clamp_min(1)
            rmsd0 = (((x0 - x1).square().sum(-1) * act).sum() / na).sqrt()
            rmsd1 = (((x_hat - x1).square().sum(-1) * act).sum() / na).sqrt()
        return {
            "loss": loss,
            "l_cfm": l_cfm.detach(),
            "l_bond": l_bond.detach(),
            "l_rep": l_rep.detach(),
            "rmsd_x0": rmsd0,
            "rmsd_x1hat": rmsd1,
        }

    # ---- inference --------------------------------------------------------------------------------------
    @torch.no_grad()
    def sample(
        self,
        batch: dict[str, torch.Tensor],
        n_steps: int = 50,
        noise_scale: float = 0.0,
        cfg_scale: float = 1.0,
        generator: torch.Generator | None = None,
        solver: str = "euler",
    ) -> torch.Tensor:
        """Deterministic ODE from ``batch['x']`` (strained geometry); halo returned bit-identical.

        ``solver``: ``euler`` (1st order) or ``heun`` (2nd-order / improved Euler).
        ``noise_scale`` (Angstrom) adds zero-mean noise to ACTIVE atoms only (default 0 = pure ODE).
        """
        z, x_in = batch["z"], batch["x"]
        valid, is_halo, kind, y = batch["valid"], batch["is_halo"], batch["kind"], batch["y"]
        valid, is_halo, act = self._masks(valid, is_halo)
        x = x_in.clone()
        if noise_scale > 0:
            n = act.sum(1).clamp_min(1)[:, None, None].to(x.dtype)
            a = act[..., None].to(x.dtype)
            nz = torch.randn(x.shape, device=x.device, generator=generator) * noise_scale * a
            nz = (nz - nz.sum(1, keepdim=True) / n) * a
            x = x + nz
        B = x.size(0)
        n_steps = max(int(n_steps), 1)
        dt = 1.0 / n_steps
        solver = (solver or "euler").lower()
        for s in range(n_steps):
            t0 = torch.full((B,), s * dt, device=x.device, dtype=x.dtype)
            v1 = self._velocity(z, x, is_halo, valid, kind, t0, y, cfg_scale)
            if solver == "euler":
                x = x + dt * v1
            elif solver == "heun":
                x_pred = x + dt * v1
                t1 = torch.full((B,), min((s + 1) * dt, 1.0), device=x.device, dtype=x.dtype)
                v2 = self._velocity(z, x_pred, is_halo, valid, kind, t1, y, cfg_scale)
                x = x + 0.5 * dt * (v1 + v2)
            else:
                raise ValueError(f"unknown solver {solver!r}; use euler|heun")
        return torch.where(act[..., None], x, x_in)

    # ---- io ---------------------------------------------------------------------------------------------
    def bundle(self) -> dict[str, Any]:
        return {"cfg": asdict(self.cfg), "state_dict": self.state_dict()}

    @classmethod
    def load_bundle(cls, path: str, map_location="cpu") -> "SeqPhysFlow":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        known = {f.name for f in fields(FlowConfig)}
        cfg = FlowConfig(**{k: v for k, v in dict(blob.get("cfg") or {}).items() if k in known})
        m = cls(cfg)
        m.load_state_dict(blob["state_dict"])
        return m
