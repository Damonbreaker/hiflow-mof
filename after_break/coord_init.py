"""Random fractional coordinates with a minimum interatomic distance.

Uniform random positions often put atoms on top of each other, which gives the
frozen UMA decoder out-of-distribution inputs at t=0. Atoms are placed one at a
time: each draws ``num_candidates`` uniform positions and keeps the first one
that is at least ``d_min`` Å (minimum image under PBC) from every atom already
placed, or the farthest candidate when none qualifies (e.g. a cell that is too
small for ``N`` atoms at that spacing).
"""

from __future__ import annotations

import torch


@torch.no_grad()
def min_distance_frac_coords(
    lattice_mat: torch.Tensor,
    num_atoms: torch.Tensor,
    *,
    d_min: float = 1.0,
    num_candidates: int = 32,
) -> torch.Tensor:
    """Return ``[sum(num_atoms), 3]`` fractional coordinates in ``[0, 1)``.

    ``lattice_mat`` is ``[B, 3, 3]`` with lattice vectors as rows
    (cartesian = frac @ lattice).
    """
    if lattice_mat.dim() != 3 or lattice_mat.shape[1:] != (3, 3):
        raise ValueError(
            f"lattice_mat must be [B,3,3], got {tuple(lattice_mat.shape)}"
        )
    device = lattice_mat.device
    dtype = lattice_mat.dtype
    num_atoms = num_atoms.to(device=device, dtype=torch.long)
    batch_size = int(num_atoms.numel())
    n_max = int(num_atoms.max().item()) if batch_size else 0
    placed = torch.zeros(batch_size, n_max, 3, device=device, dtype=dtype)
    if n_max == 0:
        return placed.reshape(0, 3)

    batch_index = torch.arange(batch_size, device=device)
    for i in range(n_max):
        candidates = torch.rand(
            batch_size, num_candidates, 3, device=device, dtype=dtype
        )
        if i == 0:
            placed[:, 0] = candidates[:, 0]
            continue
        diff = candidates[:, :, None, :] - placed[:, None, :i, :]
        diff = diff - torch.round(diff)
        cart = torch.einsum("bkic,bcd->bkid", diff, lattice_mat)
        nearest = cart.norm(dim=-1).min(dim=-1).values  # [B, K]
        ok = nearest >= d_min
        first_ok = torch.where(
            ok.any(dim=1),
            ok.float().argmax(dim=1),
            nearest.argmax(dim=1),
        )
        placed[:, i] = candidates[batch_index, first_ok]

    mask = (
        torch.arange(n_max, device=device)[None, :] < num_atoms[:, None]
    )
    return placed[mask]
