"""CSPNet-signature stand-in for UMAVelocityDecoder (no FairChem) for tests."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_scatter import scatter


class StubDecoder(nn.Module):
    """CSPNet-signature stand-in for UMAVelocityDecoder (no UMA).

    Exposes ``last_node_features`` / ``last_node_valid`` like
    ``FineTunableUMAVelocityDecoder`` so the REPA path can be exercised.
    """

    def __init__(self, latent_dim=256, cemb_dim=384, type_out_dim=28, node_dim=384, **kwargs):
        super().__init__()
        self.time_dim = int(latent_dim)
        self.cemb_dim = int(cemb_dim)
        self.node_dim = int(node_dim)
        width = 3 + type_out_dim + self.time_dim + self.cemb_dim
        self.node_proj = nn.Linear(width, self.node_dim)
        self.coord_out = nn.Linear(width, 3)
        self.type_out = nn.Linear(width, type_out_dim)
        self.lattice_out = nn.Linear(width, 6)
        self.uma_grad_enabled = True
        self.last_node_features = None
        self.last_node_valid = None

    def forward(self, t, atom_types, frac_coords, lattices_rep, num_atoms,
                node2graph, lattices_mat=None, cemb=None, guide_indicator=None):
        assert cemb is not None and cemb.shape == (num_atoms.shape[0], self.cemb_dim)
        h = torch.cat(
            [
                frac_coords,
                atom_types.float(),
                t.repeat_interleave(num_atoms, dim=0),
                cemb.repeat_interleave(num_atoms, dim=0),
            ],
            dim=-1,
        )
        self.last_node_features = self.node_proj(h)
        self.last_node_valid = torch.ones(h.shape[0], dtype=torch.bool, device=h.device)
        lattice = self.lattice_out(scatter(h, node2graph, dim=0, reduce="mean"))
        return lattice.view(lattices_rep.shape), self.coord_out(h), self.type_out(h)
