"""Query-energy-driven crystal-graph compatibility scorer + latent gradient ascent.

Two lightweight, validation-gated modules for Ablation 19:
1. ``GraphEnergyCompatibilityScorer``: scores whether a crystal graph descriptor
   ``psi(G)`` matches ``(e_query, N)`` better than hard-negative same-N energy
   neighbors (InfoNCE).
2. ``LatentEnergyAscentPotential``: defines a smooth scalar potential
   ``U(z; psi(G_nbr), e_query, e_nbr, N)`` and runs K explicit gradient-ascent
   steps ``z_{t+1} = z_t + eta_t * grad_z U(z_t, ...)`` starting from the
   neighbor's Stage-2 code ``z_0 = mu(G_nbr)``, trained end-to-end through
   Ablation-7's frozen Stage-2 ``composition_head`` + ``lattice_head`` and
   latent distance to ``z_true``.

Both modules carry strict held-out ``val`` gates (``use_graph_scorer``,
``use_latent_ascent``) so inference automatically disables either component if
held-out validation does not strictly beat the un-steered neighbor baseline.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

_ODAC_E_MEAN = -710.1373047201959
_ODAC_E_STD = 222.73313439663238


class _EnergyGaussianBasis(nn.Module):
    """Pure-PyTorch 50-Gaussian expansion on standardized energy (no torch_scatter needed)."""

    def __init__(
        self,
        mean: float = _ODAC_E_MEAN,
        std: float = _ODAC_E_STD,
        n_basis: int = 50,
        start: float = -4.0,
        stop: float = 4.0,
    ) -> None:
        super().__init__()
        self.out_dim = int(n_basis)
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))
        offset = torch.linspace(float(start), float(stop), int(n_basis))
        width = float(offset[1] - offset[0]) if int(n_basis) > 1 else 1.0
        self.register_buffer("offset", offset)
        self.coeff = -0.5 / max(width * width, 1e-8)

    def forward(self, energy_total: torch.Tensor) -> torch.Tensor:
        e = energy_total.reshape(-1).to(dtype=self.mean.dtype, device=self.mean.device)
        z = (e - self.mean) / self.std.clamp_min(1e-6)
        diff = z.unsqueeze(-1) - self.offset.unsqueeze(0)
        return torch.exp(self.coeff * diff.pow(2))


def encode_pooled_to_mu(
    prior,
    mean_pool_uma: torch.Tensor,
    num_atoms: torch.Tensor,
) -> torch.Tensor:
    """Exact match to ``UMAGlobalPrior.encode`` on pre-pooled ``[B, 384]`` UMA."""
    pooled = mean_pool_uma.to(device=next(prior.parameters()).device, dtype=torch.float32)
    if bool(getattr(prior.hparams, "encode_num_atoms", False)):
        cnt = prior._count_features(num_atoms.to(pooled.device)).to(pooled.dtype)
        pooled = torch.cat([pooled, cnt], dim=-1)
    return prior.compressor.fc_mu(pooled)


class GraphEnergyCompatibilityScorer(nn.Module):
    """Bilinear + MLP compatibility score ``S(psi(G), e_query, N)``."""

    def __init__(
        self,
        graph_dim: int,
        hidden_dim: int = 256,
        energy_n_basis: int = 50,
        energy_mean: float = _ODAC_E_MEAN,
        energy_std: float = _ODAC_E_STD,
    ) -> None:
        super().__init__()
        self.graph_dim = int(graph_dim)
        self.energy_emb = _EnergyGaussianBasis(
            float(energy_mean), float(energy_std), n_basis=int(energy_n_basis)
        )
        cond_in = self.energy_emb.out_dim + 2
        self.graph_proj = nn.Sequential(
            nn.Linear(self.graph_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.joint_head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def _cond_vec(self, e_query: torch.Tensor, num_atoms: torch.Tensor) -> torch.Tensor:
        phi = self.energy_emb(e_query.float().view(-1))
        n_f = num_atoms.float().view(-1, 1).to(phi.device)
        n_norm = n_f / 150.0
        n_log = n_f.clamp_min(1.0).log() / 5.010635
        return self.cond_proj(torch.cat([phi, n_norm, n_log], dim=-1))

    def forward(
        self,
        psi: torch.Tensor,
        e_query: torch.Tensor,
        num_atoms: torch.Tensor,
    ) -> torch.Tensor:
        """Score ``[B]`` or ``[B, K]`` when ``psi`` is ``[B, D]`` or ``[B, K, D]``."""
        c = self._cond_vec(e_query, num_atoms)  # [B, H]
        if psi.ndim == 2:
            g = self.graph_proj(psi.float())
            feat = torch.cat([g, c, g * c], dim=-1)
            return self.joint_head(feat).squeeze(-1)
        if psi.ndim == 3:
            b, k, d = psi.shape
            g = self.graph_proj(psi.float().reshape(b * k, d)).reshape(b, k, -1)
            c_exp = c.unsqueeze(1).expand_as(g)
            feat = torch.cat([g, c_exp, g * c_exp], dim=-1)
            return self.joint_head(feat.reshape(b * k, -1)).reshape(b, k)
        raise ValueError(f"expected psi 2D or 3D, got {tuple(psi.shape)}")


class LatentEnergyAscentPotential(nn.Module):
    """Differentiable potential ``U(z; psi_nbr, e_query, e_nbr, N)`` for K-step ascent."""

    def __init__(
        self,
        latent_dim: int = 384,
        graph_dim: int = 1694,
        hidden_dim: int = 384,
        ascent_steps: int = 5,
        max_step_norm: float = 0.35,
        energy_n_basis: int = 50,
        energy_mean: float = _ODAC_E_MEAN,
        energy_std: float = _ODAC_E_STD,
    ) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.graph_dim = int(graph_dim)
        self.ascent_steps = int(ascent_steps)
        self.max_step_norm = float(max_step_norm)
        self.energy_emb = _EnergyGaussianBasis(
            float(energy_mean), float(energy_std), n_basis=int(energy_n_basis)
        )
        ctx_in = self.graph_dim + self.energy_emb.out_dim + 3
        self.ctx_net = nn.Sequential(
            nn.Linear(ctx_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.potential_net = nn.Sequential(
            nn.Linear(self.latent_dim * 2 + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize last layer small so step 0 starts near identity z_0
        nn.init.normal_(self.potential_net[-1].weight, std=1e-3)
        nn.init.zeros_(self.potential_net[-1].bias)
        self.raw_step_sizes = nn.Parameter(torch.full((self.ascent_steps,), -2.2))

    def _context(
        self,
        psi_nbr: torch.Tensor,
        e_query: torch.Tensor,
        e_nbr: torch.Tensor,
        num_atoms: torch.Tensor,
    ) -> torch.Tensor:
        phi_q = self.energy_emb(e_query.float().view(-1))
        de = ((e_query.float().view(-1) - e_nbr.float().view(-1)) / 25.0).clamp(
            -4.0, 4.0
        )
        abs_de = de.abs()
        n_norm = num_atoms.float().view(-1, 1).to(phi_q.device) / 150.0
        x = torch.cat(
            [
                psi_nbr.float().to(phi_q.device),
                phi_q,
                de.unsqueeze(-1),
                abs_de.unsqueeze(-1),
                n_norm,
            ],
            dim=-1,
        )
        return self.ctx_net(x)

    def potential(
        self,
        z: torch.Tensor,
        z_init: torch.Tensor,
        ctx: torch.Tensor,
    ) -> torch.Tensor:
        dz = z - z_init
        inp = torch.cat([z, dz, ctx], dim=-1)
        # Mild quadratic trust anchor keeps ascent localized near the manifold
        quad_reg = 0.05 * dz.pow(2).sum(dim=-1)
        return self.potential_net(inp).squeeze(-1) - quad_reg

    def ascend(
        self,
        z_init: torch.Tensor,
        psi_nbr: torch.Tensor,
        e_query: torch.Tensor,
        e_nbr: torch.Tensor,
        num_atoms: torch.Tensor,
        *,
        create_graph: bool = False,
    ) -> torch.Tensor:
        """Run K gradient-ascent steps on ``U(z; ...)`` wrt ``z``."""
        with torch.enable_grad():
            ctx = self._context(psi_nbr, e_query, e_nbr, num_atoms)
            if not create_graph:
                ctx = ctx.detach()
            z = z_init.detach().clone().requires_grad_(True)
            z0_ref = z_init.detach() if not create_graph else z_init
            for step_idx in range(self.ascent_steps):
                u = self.potential(z, z0_ref, ctx)
                (grad_z,) = torch.autograd.grad(
                    u.sum(),
                    z,
                    create_graph=create_graph,
                    retain_graph=create_graph,
                )
                eta = F.softplus(self.raw_step_sizes[step_idx])
                step = eta * grad_z
                norms = step.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                step = step * torch.clamp(self.max_step_norm / norms, max=1.0)
                z = z + step
                if not create_graph and step_idx + 1 < self.ascent_steps:
                    z = z.detach().requires_grad_(True)
        return z if create_graph else z.detach()


def load_graph_energy_ascent_bundle(
    path: str | Path, device: torch.device
) -> dict | None:
    p = Path(path)
    if not p.is_file():
        return None
    ckpt = torch.load(p, map_location=device, weights_only=False)
    graph_dim = int(ckpt["graph_dim"])
    latent_dim = int(ckpt["latent_dim"])
    scorer = GraphEnergyCompatibilityScorer(
        graph_dim=graph_dim, hidden_dim=int(ckpt.get("scorer_hidden", 256))
    ).to(device)
    scorer.load_state_dict(ckpt["scorer_state"])
    scorer.eval()

    ascent = LatentEnergyAscentPotential(
        latent_dim=latent_dim,
        graph_dim=graph_dim,
        hidden_dim=int(ckpt.get("ascent_hidden", 384)),
        ascent_steps=int(ckpt.get("ascent_steps", 5)),
    ).to(device)
    ascent.load_state_dict(ckpt["ascent_state"])
    ascent.eval()
    return {
        "scorer": scorer,
        "ascent": ascent,
        "use_graph_scorer": bool(ckpt.get("use_graph_scorer", False)),
        "use_latent_ascent": bool(ckpt.get("use_latent_ascent", False)),
        "metrics": ckpt.get("metrics", {}),
    }
