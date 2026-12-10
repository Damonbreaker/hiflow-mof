"""Differentiable bond / repulsion terms for Ab32 training (dense (B,N,...) layout, torch)."""
from __future__ import annotations

import torch
from ase.data import covalent_radii as _CR

BOND_MULT = 1.15  # bonded if r <= 1.15 * (r_cov_i + r_cov_j)  (same rule as sbu.decompose / UMA bond_retention)
REP_D0 = 1.2  # Angstrom: default non-bonded clearance (legacy / non-heavy-only)
REP_D0_HEAVY = 1.45  # Ab32-v2: non-H···non-H non-bonded pairs
REP_D0_H = 1.10  # Ab32-v2: any pair involving H (does not fight valid C–H / O–H bond lengths)


def _cov(z: torch.Tensor) -> torch.Tensor:
    tab = torch.as_tensor(_CR, dtype=torch.float32, device=z.device)
    return tab[z.clamp(0, tab.numel() - 1)]


def pair_dist(pos: torch.Tensor) -> torch.Tensor:
    """(B,N,N) distances with a finite gradient everywhere (eps inside the sqrt)."""
    diff = pos[:, :, None, :] - pos[:, None, :, :]
    return diff.square().sum(-1).add(1e-12).sqrt()


@torch.no_grad()
def reference_graph(pos1: torch.Tensor, z: torch.Tensor, valid: torch.Tensor, is_halo: torch.Tensor, bond_mult: float = BOND_MULT):
    """Bond / non-bond masks and bond target lengths from the clean endpoint x1.

    Pairs are (active, active) or (active, halo); halo-halo pairs are excluded (their geometry is fixed).
    """
    N = pos1.size(1)
    d = pair_dist(pos1)
    r = _cov(z)
    eye = torch.eye(N, dtype=torch.bool, device=pos1.device)[None]
    act = valid & ~is_halo
    pair = valid[:, :, None] & valid[:, None, :] & ~eye & (act[:, :, None] | act[:, None, :])
    bond = pair & (d <= bond_mult * (r[:, :, None] + r[:, None, :]))
    return bond, pair & ~bond, d


def rep_threshold_matrix(
    z: torch.Tensor,
    *,
    rep_d0: float = REP_D0,
    rep_heavy_only: bool = False,
    rep_d0_h: float = REP_D0_H,
) -> torch.Tensor:
    """(B,N,N) per-pair repulsion thresholds.

    ``rep_heavy_only``: non-H···non-H use ``rep_d0`` (typically 1.45 A); any pair with H uses ``rep_d0_h``
    (typically 1.10 A). Otherwise every pair uses the scalar ``rep_d0``.
    """
    B, N = z.shape
    if not rep_heavy_only:
        return torch.full((B, N, N), float(rep_d0), device=z.device, dtype=torch.float32)
    is_h = z == 1
    either_h = is_h[:, :, None] | is_h[:, None, :]
    d0 = torch.full((B, N, N), float(rep_d0), device=z.device, dtype=torch.float32)
    return torch.where(either_h, torch.full_like(d0, float(rep_d0_h)), d0)


def bond_rep_losses(
    x_hat: torch.Tensor,
    bond: torch.Tensor,
    nonbond: torch.Tensor,
    d_ref: torch.Tensor,
    n_active: torch.Tensor,
    rep_d0: float = REP_D0,
    t_weight: torch.Tensor | None = None,
    *,
    z: torch.Tensor | None = None,
    rep_heavy_only: bool = False,
    rep_d0_h: float = REP_D0_H,
) -> tuple[torch.Tensor, torch.Tensor]:
    """L_bond: mean squared bond-length error (A^2); L_rep: sum relu(d0 - d)^2 per active atom (A^2).

    ``t_weight`` (B,) multiplies each graph's contribution (Ab32 uses t**2); normalisation stays global
    (total bonds / total active atoms) so the weight only re-distributes emphasis across times.
    """
    d = pair_dist(x_hat)
    w = torch.ones(d.size(0), 1, 1, device=d.device, dtype=d.dtype) if t_weight is None else t_weight.view(-1, 1, 1).to(d.dtype)
    nb = bond.sum().clamp_min(1)
    l_bond = (((d - d_ref) ** 2) * bond * w).sum() / nb
    if z is None:
        z = torch.zeros(d.size(0), d.size(1), device=d.device, dtype=torch.long)
    d0 = rep_threshold_matrix(z, rep_d0=rep_d0, rep_heavy_only=rep_heavy_only, rep_d0_h=rep_d0_h).to(d.dtype)
    l_rep = (torch.relu(d0 - d).square() * nonbond * w).sum() / n_active.sum().clamp_min(1)
    return l_bond, l_rep


def random_rotations(B: int, max_deg: float, device, generator: torch.Generator | None = None) -> torch.Tensor:
    """(B,3,3) rotations about a random axis by an angle ~ U(0, max_deg) degrees (Rodrigues)."""
    ax = torch.randn(B, 3, device=device, generator=generator)
    ax = ax / ax.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    ang = torch.rand(B, device=device, generator=generator) * (max_deg * torch.pi / 180.0)
    K = torch.zeros(B, 3, 3, device=device)
    K[:, 0, 1], K[:, 0, 2] = -ax[:, 2], ax[:, 1]
    K[:, 1, 0], K[:, 1, 2] = ax[:, 2], -ax[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -ax[:, 1], ax[:, 0]
    I = torch.eye(3, device=device)[None]
    s, c = ang.sin()[:, None, None], ang.cos()[:, None, None]
    return I + s * K + (1.0 - c) * (K @ K)
