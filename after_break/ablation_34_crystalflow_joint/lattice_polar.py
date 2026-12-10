"""CrystalFlow polar-decomposition lattice parameterisation (Luo et al., Nat. Commun. 2025), differentiable PyTorch.

Convention (the one of the paper): ``L = [a b c]`` has the lattice vectors as COLUMNS, so a Cartesian rotation acts as
``L -> R L`` and a Cartesian position is ``r = L f`` with fractional ``f``. (ASE ``Atoms.cell`` stores the vectors as ROWS:
use :func:`cell_rows_to_L` / :func:`L_to_cell_rows`.)

Polar decomposition ``L = Q P`` with ``Q in SO(3)`` and ``P = (L^T L)^{1/2}`` symmetric positive definite:

    SVD  L = U S V^T   =>   Q = U V^T,   P = V S V^T,   log P = V log(S) V^T,
    k_i = <log P, B_i>_F    (i = 1..6),                       L = Q exp(sum_i k_i B_i)

with the orthonormal symmetric basis B_1..B_3 = diag(e_i), B_4 = (e1 e2^T + e2 e1^T)/sqrt2, B_5 = (e1 e3^T + e3 e1^T)/sqrt2,
B_6 = (e2 e3^T + e3 e2^T)/sqrt2. ``P`` (hence ``k``) depends on ``L`` only through the metric ``L^T L``, so
``k(R L) = k(L)`` exactly: ``k`` is a rotation-invariant 6-vector, ``Q`` carries the orientation and stays FIXED while ``k``
is flowed. ``det Q = +1`` requires a right-handed lattice (``det L > 0``): use :func:`right_handed_cell` first (flipping ``c``
leaves every Cartesian atom position unchanged because fractional coordinates are computed afterwards).

Internals run in float64 (SVD / matrix_exp) and are cast back, so float32 round trips stay at ~1e-6.
"""
from __future__ import annotations

import math

import torch

SQ2 = math.sqrt(2.0)


def sym_basis(dtype: torch.dtype = torch.float64, device=None) -> torch.Tensor:
    """(6, 3, 3) orthonormal basis B_1..B_6 of symmetric 3x3 matrices (Frobenius inner product)."""
    B = torch.zeros(6, 3, 3, dtype=dtype, device=device)
    B[0, 0, 0] = B[1, 1, 1] = B[2, 2, 2] = 1.0
    for n, (i, j) in zip((3, 4, 5), ((0, 1), (0, 2), (1, 2))):
        B[n, i, j] = B[n, j, i] = 1.0 / SQ2
    return B


def k_to_sym(k: torch.Tensor) -> torch.Tensor:
    """sum_i k_i B_i  (..., 6) -> (..., 3, 3)."""
    return torch.einsum("...i,ijk->...jk", k, sym_basis(k.dtype, k.device))


def sym_to_k(M: torch.Tensor) -> torch.Tensor:
    """k_i = <M, B_i>_F  (..., 3, 3) -> (..., 6)."""
    return torch.einsum("...jk,ijk->...i", M, sym_basis(M.dtype, M.device))


def lattice_to_polar(L: torch.Tensor, *, check_handedness: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """``L (...,3,3)`` (columns = lattice vectors) -> ``(Q (...,3,3) in SO(3), k (...,6))``."""
    dt = L.dtype
    L64 = L.to(torch.float64)
    if check_handedness and bool((torch.linalg.det(L64) <= 0).any()):
        raise ValueError("left-handed / degenerate lattice (det L <= 0): call right_handed_cell() first so that det Q = +1")
    U, S, Vh = torch.linalg.svd(L64)
    Q = U @ Vh
    logP = Vh.transpose(-1, -2) @ torch.diag_embed(torch.log(S.clamp_min(1e-12))) @ Vh
    return Q.to(dt), sym_to_k(logP).to(dt)


def polar_to_lattice(Q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """``(Q, k) -> L = Q expm(sum_i k_i B_i)`` via ``torch.linalg.matrix_exp`` (differentiable in k and Q)."""
    dt = torch.promote_types(Q.dtype, k.dtype)
    L = Q.to(torch.float64) @ torch.linalg.matrix_exp(k_to_sym(k.to(torch.float64)))
    return L.to(dt)


# ------------------------------------------------------------------ helpers -----------------------------------------
def cell_rows_to_L(cell: torch.Tensor) -> torch.Tensor:
    """ASE-style cell (rows = a, b, c) -> column convention."""
    return cell.transpose(-1, -2)


def L_to_cell_rows(L: torch.Tensor) -> torch.Tensor:
    return L.transpose(-1, -2)


def right_handed_cell(cell_rows):
    """Flip ``c -> -c`` for left-handed cells (numpy or torch, rows = vectors). Returns ``(cell, flipped_bool)``.

    The Cartesian structure is unchanged as long as fractional coordinates are recomputed from Cartesian positions
    afterwards (``f = L^{-1} r``).
    """
    if isinstance(cell_rows, torch.Tensor):
        det = torch.linalg.det(cell_rows)
        flip = det < 0
        out = cell_rows.clone()
        out[..., 2, :] = torch.where(flip[..., None], -out[..., 2, :], out[..., 2, :])
        return out, flip
    import numpy as np

    c = np.array(cell_rows, dtype=np.float64, copy=True)
    flip = bool(np.linalg.det(c) < 0)
    if flip:
        c[2] = -c[2]
    return c, flip


def wrap_frac(d: torch.Tensor) -> torch.Tensor:
    """Minimum-image wrap of a fractional difference into [-0.5, 0.5]."""
    return d - torch.round(d)


def random_rotations(n: int, dtype=torch.float64, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    """Haar-uniform SO(3) (QR of a Gaussian matrix, sign-fixed, det = +1)."""
    A = torch.randn(n, 3, 3, dtype=dtype, device=device, generator=generator)
    Qm, Rm = torch.linalg.qr(A)
    Qm = Qm * torch.sign(torch.diagonal(Rm, dim1=-2, dim2=-1)).unsqueeze(-2)
    det = torch.linalg.det(Qm)
    Qm[:, :, 0] = Qm[:, :, 0] * det.unsqueeze(-1)
    return Qm


def lattice_params(L: torch.Tensor) -> torch.Tensor:
    """(..., 6) = (a, b, c, alpha, beta, gamma [deg]) of a column-convention lattice."""
    v = L.transpose(-1, -2)
    n = v.norm(dim=-1)
    def ang(i, j):
        c = (v[..., i, :] * v[..., j, :]).sum(-1) / (n[..., i] * n[..., j])
        return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))
    return torch.cat([n, torch.stack([ang(1, 2), ang(0, 2), ang(0, 1)], dim=-1)], dim=-1)
