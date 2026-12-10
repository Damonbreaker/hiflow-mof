"""CrystalFlow velocity decoder using frozen UMA-S-1p2 instead of CSPNet.

Corrupted (flow-interpolated) structures are snapped to integer Z via
``TypeTableModule.decode_types``, encoded with frozen UMA (odac, l0+l1+l2 →
``[N,384]``), fused with repeated VAE ``z`` and sinusoidal time, then three
heads predict lattice / coord / type velocities — same CFM contract as CSPNet.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import Optional

import torch
import torch.nn as nn
from torch_scatter import scatter

from cdvae.pl_modules.encoder_uma import UMAEncoderWrap
from diffcsp.common.data_utils import lattices_to_params_shape
from diffcsp.pl_modules.type_module import TypeTableModule


def _build_mlp(in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    d_in = in_dim
    for _ in range(max(n_layers - 1, 0)):
        layers.extend([nn.Linear(d_in, hidden_dim), nn.SiLU()])
        d_in = hidden_dim
    layers.append(nn.Linear(d_in, out_dim))
    return nn.Sequential(*layers)


class UMAVelocityDecoder(nn.Module):
    """Drop-in replacement for CSPNet as ``CSPFlow.decoder``.

    ``forward`` signature matches CSPNet so Hydra can swap the target without
    changing CFM training / sampling code in ``diffcsp.pl_modules.flow``.
    """

    def __init__(
        self,
        *,
        node_dim: int = 384,
        time_dim: int = 256,
        cemb_dim: int = 384,
        lattice_dim: int = 6,
        type_out_dim: int = 28,
        fusion_hidden_dim: int = 512,
        fusion_layers: int = 2,
        pred_type: bool = True,
        # Accepted for CSPNet / Hydra compatibility (unused or remapped).
        latent_dim: Optional[int] = None,
        type_encoding: Optional[nn.Module] = None,
        hidden_dim: int = 512,
        max_atoms: int = 100,
        num_layers: int = 6,
        act_fn: str = "silu",
        dis_emb: str = "sin",
        num_freqs: int = 128,
        rec_emb: str = "none",
        num_millers: int = 5,
        edge_style: str = "fc",
        max_neighbors: int = 20,
        cutoff: float = 7.0,
        ln: bool = True,
        ip: bool = False,
        smooth: bool = True,
        pred_scalar: bool = False,
        # UMA backbone (frozen).
        uma_model_name: str = "uma-s-1p2",
        uma_task_name: str = "odac",
        uma_node_dim: int = 128,
        uma_representation: str = "l0_l1_l2",
        uma_device: str = "cuda",
        freeze_uma: bool = True,
        **kwargs,
    ):
        super().__init__()
        del (
            hidden_dim,
            max_atoms,
            num_layers,
            act_fn,
            dis_emb,
            num_freqs,
            rec_emb,
            num_millers,
            edge_style,
            max_neighbors,
            cutoff,
            ln,
            ip,
            smooth,
            pred_scalar,
            kwargs,
        )

        # CSPFlow instantiates decoder with latent_dim = flow.latent_dim + time_dim.
        # That value is the time-embedding width when flow.latent_dim == 0.
        if latent_dim is not None and int(latent_dim) > 0:
            time_dim = int(latent_dim)

        self.node_dim = int(node_dim)
        self.time_dim = int(time_dim)
        self.cemb_dim = int(cemb_dim)
        self.lattice_dim = int(lattice_dim)
        self.type_out_dim = int(type_out_dim)
        self.pred_type = bool(pred_type)

        if type_encoding is None:
            self.type_encoding: Optional[TypeTableModule] = TypeTableModule()
        else:
            self.type_encoding = type_encoding

        self.uma = UMAEncoderWrap(
            num_targets=self.node_dim,
            model_name=uma_model_name,
            task_name=uma_task_name,
            freeze=freeze_uma,
            node_dim=uma_node_dim,
            node_feature_dim=self.node_dim,
            representation=uma_representation,
            readout="mean",
            device=uma_device,
        )

        fuse_in = self.node_dim + self.cemb_dim + self.time_dim
        self.fusion = _build_mlp(
            fuse_in,
            fusion_hidden_dim,
            self.node_dim,
            n_layers=fusion_layers,
        )
        self.coord_out = nn.Linear(self.node_dim, 3, bias=False)
        self.lattice_out = nn.Linear(self.node_dim, self.lattice_dim, bias=False)
        if self.pred_type:
            self.type_out = nn.Linear(self.node_dim, self.type_out_dim, bias=False)
        else:
            self.type_out = None

    def _resolve_atomic_numbers(self, atom_types: torch.Tensor) -> torch.Tensor:
        """Map continuous table features or integer Z to ASE atomic numbers."""
        if atom_types.dtype in (torch.long, torch.int32, torch.int64):
            z = atom_types.long()
        else:
            if self.type_encoding is None:
                raise ValueError(
                    "Continuous atom_types require type_encoding for decode_types"
                )
            with torch.no_grad():
                z = self.type_encoding.decode_types(atom_types.detach()).long()
        # decode_types can yield 0 (Xx). Keep Z in a range FairChem UMA embeds
        # and ODAC MOFs actually use (H..Np); map junk → carbon.
        z = torch.clamp(z, min=1, max=94)
        z = torch.where(z > 0, z, torch.full_like(z, 6))
        return z

    def _uma_node_features(
        self,
        *,
        atom_types: torch.Tensor,
        frac_coords: torch.Tensor,
        lattices_mat: torch.Tensor,
        num_atoms: torch.Tensor,
    ) -> torch.Tensor:
        """Frozen UMA forward on corrupted geometry → stacked ``[ΣN, 384]``.

        Flow-interpolated lattices on large ODAC cells can make FairChem's
        on-the-fly graph build hit CUDA ``indexSelect`` asserts. Encode
        per-crystal and fall back to zeros on failure so training continues.
        """
        lengths, angles = lattices_to_params_shape(lattices_mat)
        # Stronger guards than MPTS: ODAC cells + polar noise are nastier.
        lengths = lengths.clamp(1.0, 200.0)
        angles = angles.clamp(45.0, 135.0)
        z = self._resolve_atomic_numbers(atom_types)
        frac = frac_coords % 1.0

        device = frac_coords.device
        dtype = frac_coords.dtype
        outs: list[torch.Tensor] = []
        offset = 0
        with torch.no_grad():
            for i, n_t in enumerate(num_atoms):
                n = int(n_t.item())
                data_i = SimpleNamespace(
                    atom_types=z[offset : offset + n],
                    frac_coords=frac[offset : offset + n],
                    lengths=lengths[i : i + 1],
                    angles=angles[i : i + 1],
                    num_atoms=num_atoms[i : i + 1],
                )
                try:
                    nodes = self.uma.encode_nodes(data_i)[0]
                    if nodes.shape[0] != n or nodes.shape[-1] != self.node_dim:
                        raise RuntimeError(
                            f"UMA nodes shape {tuple(nodes.shape)} != "
                            f"({n}, {self.node_dim})"
                        )
                    outs.append(nodes.to(device=device, dtype=dtype))
                except Exception:
                    # Avoid killing the whole batch on one bad interpolant.
                    outs.append(
                        torch.zeros(
                            (n, self.node_dim), device=device, dtype=dtype
                        )
                    )
                offset += n
        return torch.cat(outs, dim=0)

    def forward(
        self,
        t: torch.Tensor,
        atom_types: torch.Tensor,
        frac_coords: torch.Tensor,
        lattices_rep: torch.Tensor,
        num_atoms: torch.Tensor,
        node2graph: torch.Tensor,
        lattices_mat: Optional[torch.Tensor] = None,
        cemb: Optional[torch.Tensor] = None,
        guide_indicator: Optional[torch.Tensor] = None,
    ):
        del guide_indicator  # CSPNet guide path unused; cemb is always fused.

        if lattices_mat is None:
            lattices_mat = lattices_rep
        if cemb is None:
            raise ValueError(
                "UMAVelocityDecoder requires source_cemb / cemb (VAE z) "
                f"with shape [B, {self.cemb_dim}]"
            )
        if tuple(cemb.shape) != (num_atoms.shape[0], self.cemb_dim):
            raise ValueError(
                f"cemb must have shape {(num_atoms.shape[0], self.cemb_dim)}, "
                f"got {tuple(cemb.shape)}"
            )
        if t.dim() != 2 or t.shape != (num_atoms.shape[0], self.time_dim):
            raise ValueError(
                f"t (time embedding) must be "
                f"{(num_atoms.shape[0], self.time_dim)}, got {tuple(t.shape)}"
            )

        h = self._uma_node_features(
            atom_types=atom_types,
            frac_coords=frac_coords,
            lattices_mat=lattices_mat,
            num_atoms=num_atoms,
        )
        if h.shape[0] != frac_coords.shape[0]:
            raise RuntimeError(
                f"UMA node count {h.shape[0]} != frac_coords {frac_coords.shape[0]}"
            )

        z_rep = cemb.repeat_interleave(num_atoms, dim=0)
        t_rep = t.repeat_interleave(num_atoms, dim=0)
        fused = self.fusion(torch.cat([h, z_rep, t_rep], dim=-1))

        coord_out = self.coord_out(fused)
        graph_features = scatter(fused, node2graph, dim=0, reduce="mean")
        lattice_out = self.lattice_out(graph_features).view(lattices_rep.shape)

        if self.pred_type:
            type_out = self.type_out(fused)
            return lattice_out, coord_out, type_out
        return lattice_out, coord_out
