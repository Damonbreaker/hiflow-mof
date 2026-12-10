"""Bridge global lattice-head outputs into CrystalFlow polar lattice space.

Normalization spaces
--------------------
Global lattice head (CDVAE / joint training):
  physical [lengths, angles]
    -> optional scale_length: lengths / N^(1/3)
    -> StandardScaler (train split): ``scaled_lattice`` [6]
  The head predicts ``scaled_lattice`` directly.

CrystalFlow CSP (flow loss / CSPNet):
  Uses **physical lattice polar** ``batch.lattice_polar`` [6] — no StandardScaler.
  Flow source/target velocities live in this polar space.

These are **different representations**, so the global-head prediction must be
**denormalized** (inverse StandardScaler + un-scale lengths) and then converted
to CrystalFlow polar via ``lattice_params_to_matrix_torch`` +
``lattice_polar_decompose_torch``. There is no second StandardScaler in
CrystalFlow; "renormalize for flow" means **convert to polar physical**, not
apply another scaler.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from diffcsp.common.data_utils import (
    lattice_params_to_matrix_torch,
    lattice_polar_decompose_torch,
)


@dataclass
class FlowLatticeSource:
    """Physical + CrystalFlow-native lattice tensors for flow t=0."""

    lengths: torch.Tensor
    angles: torch.Tensor
    lattice_mat: torch.Tensor
    lattice_polar: torch.Tensor


def scaled_global_lattice_to_physical(
    scaled_lattice: torch.Tensor,
    num_atoms: torch.Tensor,
    lattice_scaler,
    *,
    lattice_scale_method: str = "scale_length",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse global-head StandardScaler target -> physical lengths (Å) + angles (deg)."""
    if lattice_scaler is None:
        raise RuntimeError("lattice_scaler is required to decode global lattice predictions")
    if scaled_lattice.dim() == 1:
        scaled_lattice = scaled_lattice.unsqueeze(0)
    if num_atoms.dim() == 0:
        num_atoms = num_atoms.unsqueeze(0)

    lattice_scaler.match_device(scaled_lattice)
    unscaled = lattice_scaler.inverse_transform(scaled_lattice)
    lengths = unscaled[:, :3]
    if lattice_scale_method == "scale_length":
        lengths = lengths * num_atoms.view(-1, 1).float().pow(1.0 / 3.0)
    angles = unscaled[:, 3:]
    return lengths, angles


def physical_lattice_to_flow_polar(
    lengths: torch.Tensor,
    angles: torch.Tensor,
    *,
    clamp_for_matrix: bool = True,
) -> FlowLatticeSource:
    """Physical lengths/angles -> CrystalFlow lattice matrix + polar rep."""
    if lengths.dim() == 1:
        lengths = lengths.unsqueeze(0)
    if angles.dim() == 1:
        angles = angles.unsqueeze(0)

    build_lengths = lengths.clamp_min(1e-3) if clamp_for_matrix else lengths
    build_angles = angles.clamp(30.0, 150.0) if clamp_for_matrix else angles
    lattice_mat = lattice_params_to_matrix_torch(build_lengths, build_angles)
    lattice_polar = lattice_polar_decompose_torch(lattice_mat)
    return FlowLatticeSource(
        lengths=lengths,
        angles=angles,
        lattice_mat=lattice_mat,
        lattice_polar=lattice_polar,
    )


def global_head_lattice_to_flow_source(
    scaled_lattice: torch.Tensor,
    num_atoms: torch.Tensor,
    lattice_scaler,
    *,
    lattice_scale_method: str = "scale_length",
    clamp_for_matrix: bool = True,
) -> FlowLatticeSource:
    """Full bridge: global-head ``scaled_lattice`` -> CrystalFlow t=0 polar lattice."""
    lengths, angles = scaled_global_lattice_to_physical(
        scaled_lattice,
        num_atoms,
        lattice_scaler,
        lattice_scale_method=lattice_scale_method,
    )
    return physical_lattice_to_flow_polar(
        lengths, angles, clamp_for_matrix=clamp_for_matrix
    )
