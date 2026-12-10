"""Part B velocity decoder with the last UMA message-passing blocks trainable.

``UMAVelocityDecoder`` keeps UMA fully frozen and outside module registration.
Here the backbone is loaded eagerly, the last ``trainable_blocks`` eSCN blocks
plus the final norm are unfrozen and registered (optimizer, checkpoints, DDP),
and each corrupted crystal runs one ``backbone.forward`` with autograd.
Earlier blocks stay frozen, so autograd only records from the first trainable
block onward.

The decoder exposes the per-atom UMA features of x_t (``last_node_features``)
so ``UMASequentialFlow`` can add a REPA alignment loss against cached clean
UMA embeddings.

``coord_head="vector"`` replaces the coordinate head: the invariant features
(l0, |l1|, |l2|) carry no direction, so a linear map on them can only learn
the zero velocity (coord loss = Var(U[-1/2, 1/2)) = 1/12). The vector head
reads UMA's raw l=1 channels instead, like UMA's own force head.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from types import SimpleNamespace

import torch
import torch.nn as nn

from aligned_pipeline.uma_flow_decoder import UMAVelocityDecoder
from cdvae.pl_modules.encoder_uma import UMAEncoderWrap, _prepare_atoms
from diffcsp.common.data_utils import lattices_to_params_shape


def spherical_nodes(node: torch.Tensor, channel_dim: int) -> torch.Tensor:
    """Canonicalize an eSCN node embedding to ``[N, sph, C]``."""
    if node.ndim != 3:
        raise RuntimeError(f"expected UMA node_embedding [N,sph,C], got {tuple(node.shape)}")
    if node.shape[2] == channel_dim:
        return node
    if node.shape[1] == channel_dim:
        return node.transpose(1, 2)
    raise RuntimeError(
        f"could not identify UMA channel axis for {tuple(node.shape)} with C={channel_dim}"
    )


class L1VectorCoordHead(nn.Module):
    """Fractional coordinate velocity from UMA's l=1 node channels.

    ``v_cart_i = sum_c w_ic * l1_ic`` with invariant weights ``w = gate(fused)``
    (equivariant, as UMA's force head), then ``v_frac = v_cart @ inv(cell)``
    in the Cartesian frame of the ASE cell UMA was run on. ``axis_order`` /
    ``axis_sign`` map the l=1 components to (x, y, z):
    ``xyz[m] = axis_sign[m] * l1[axis_order[m]]``.

    The decoder sets ``l1`` ``[N, 3, C]`` and ``cell_inv`` ``[N, 3, 3]``
    before each call.
    """

    def __init__(
        self,
        in_dim: int,
        channels: int,
        axis_order: Sequence[int] = (0, 1, 2),
        axis_sign: Sequence[float] = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        if sorted(int(i) for i in axis_order) != [0, 1, 2] or len(axis_sign) != 3:
            raise ValueError(f"bad l=1 axis map: order={axis_order}, sign={axis_sign}")
        self.gate = nn.Linear(in_dim, channels)
        self.register_buffer(
            "axis_order", torch.tensor([int(i) for i in axis_order]), persistent=False
        )
        self.register_buffer(
            "axis_sign", torch.tensor([float(s) for s in axis_sign]), persistent=False
        )
        self.l1: torch.Tensor | None = None
        self.cell_inv: torch.Tensor | None = None

    def forward(self, fused: torch.Tensor) -> torch.Tensor:
        if self.l1 is None or self.cell_inv is None:
            raise RuntimeError("L1VectorCoordHead called before the decoder set l1/cell_inv")
        l1 = self.l1[:, self.axis_order, :] * self.axis_sign[None, :, None]
        v_cart = torch.einsum("nmc,nc->nm", l1, self.gate(fused))
        return torch.einsum("nm,nmk->nk", v_cart, self.cell_inv)


class FineTunableUMAEncoder(UMAEncoderWrap):
    """UMA backbone with the last ``trainable_blocks`` blocks + norm trainable."""

    def __init__(self, *, trainable_blocks: int = 2, **kwargs) -> None:
        kwargs["freeze"] = True
        kwargs.setdefault("readout", "mean")
        super().__init__(**kwargs)
        self.grad_enabled = True
        # When set, ``_encode_one_atoms`` keeps the raw l=1 channels [N, 3, C]
        # and the ASE cell (rows = lattice vectors) of the last crystal.
        self.keep_l1 = False
        self.last_l1: torch.Tensor | None = None
        self.last_cell: torch.Tensor | None = None

        self._ensure_loaded(torch.device("cpu"))
        backbone = self._backbone
        # Node embeddings only: with conservative force/stress regression on,
        # eSCN's forward forces enable_grad and makes positions require grad.
        backbone.regress_config = dataclasses.replace(
            backbone.regress_config, forces=False, stress=False, hessian=False
        )
        # Activation checkpointing recomputes blocks during backward and reads
        # the shared MOLE expert coefficients at that time; crystals are
        # encoded one by one before a single backward, so recomputation would
        # use the last crystal's coefficients.
        for module in backbone.modules():
            if hasattr(module, "activation_checkpoint_chunk_size"):
                module.activation_checkpoint_chunk_size = None

        num_blocks = len(backbone.blocks)
        k = int(trainable_blocks)
        if not 1 <= k <= num_blocks:
            raise ValueError(
                f"trainable_blocks must be in [1, {num_blocks}] for {self.model_name}, got {k}"
            )
        modules = [backbone.blocks[i] for i in range(num_blocks - k, num_blocks)]
        modules.append(backbone.norm)
        for module in modules:
            for param in module.parameters():
                param.requires_grad_(True)
        self.uma_trainable = nn.ModuleList(modules)
        self.num_uma_blocks = num_blocks
        self._backbone_device = torch.device("cpu")

    def _place_backbone(self, device: torch.device) -> None:
        if self._backbone_device != device:
            self._model.to(device)
            self._backbone_device = device
        self._torch_device = device
        self._sync_trainable_device(device)

    def _encode_one_atoms(self, atoms) -> torch.Tensor:
        _prepare_atoms(atoms, self.task_name)
        device = self._torch_device
        self._backbone.eval()
        atomic_data = self._AtomicData.from_ase(
            atoms, task_name=self.task_name, r_edges=False
        )
        batch = self._data_list_collater([atomic_data], otf_graph=True)
        if hasattr(batch, "to"):
            batch = batch.to(device)
        with torch.set_grad_enabled(self.grad_enabled and torch.is_grad_enabled()):
            out = self._backbone.forward(batch)
            node = None
            for key in ("node_embedding", "node_emb", "atomic_embedding"):
                if key in out:
                    node = out[key]
                    break
            if node is None:
                raise KeyError(f"UMA backbone missing node emb; keys={list(out.keys())}")
            if self.keep_l1:
                self.last_l1 = spherical_nodes(node, self.node_dim)[:, 1:4, :].float()
                self.last_cell = torch.as_tensor(
                    atoms.cell.array, dtype=torch.float32, device=self.last_l1.device
                )
            return self.irrep_fusion(node.float())

    def encode_nodes(self, data):
        self._place_backbone(data.frac_coords.device)
        return super().encode_nodes(data)


class FineTunableUMAVelocityDecoder(UMAVelocityDecoder):
    """``UMAVelocityDecoder`` whose UMA backbone tail is fine-tuned."""

    def __init__(
        self,
        *,
        uma_trainable_blocks: int = 2,
        uma_model_name: str = "uma-s-1p2",
        uma_task_name: str = "odac",
        uma_node_dim: int = 128,
        uma_representation: str = "l0_l1_l2",
        uma_device: str = "cuda",
        node_dim: int = 384,
        coord_head: str = "scalar",
        l1_axis_order: Sequence[int] = (0, 1, 2),
        l1_axis_sign: Sequence[float] = (1.0, 1.0, 1.0),
        **kwargs,
    ) -> None:
        if coord_head not in {"scalar", "vector"}:
            raise ValueError(f"coord_head must be 'scalar' or 'vector', got {coord_head!r}")
        kwargs.pop("freeze_uma", None)
        super().__init__(
            node_dim=node_dim,
            uma_model_name=uma_model_name,
            uma_task_name=uma_task_name,
            uma_node_dim=uma_node_dim,
            uma_representation=uma_representation,
            uma_device=uma_device,
            freeze_uma=True,
            **kwargs,
        )
        self.uma = FineTunableUMAEncoder(
            trainable_blocks=uma_trainable_blocks,
            num_targets=self.node_dim,
            model_name=uma_model_name,
            task_name=uma_task_name,
            node_dim=uma_node_dim,
            node_feature_dim=self.node_dim,
            representation=uma_representation,
            device=uma_device,
        )
        self.last_node_features: torch.Tensor | None = None
        self.last_node_valid: torch.Tensor | None = None

        self.coord_head = coord_head
        if coord_head == "vector":
            self.uma.keep_l1 = True
            self.coord_out = L1VectorCoordHead(
                self.node_dim, uma_node_dim, l1_axis_order, l1_axis_sign
            )

    @property
    def uma_grad_enabled(self) -> bool:
        return self.uma.grad_enabled

    @uma_grad_enabled.setter
    def uma_grad_enabled(self, value: bool) -> None:
        self.uma.grad_enabled = bool(value)

    def _uma_node_features(self, *, atom_types, frac_coords, lattices_mat, num_atoms):
        lengths, angles = lattices_to_params_shape(lattices_mat)
        lengths = lengths.clamp(1.0, 200.0)
        angles = angles.clamp(45.0, 135.0)
        z = self._resolve_atomic_numbers(atom_types)
        frac = frac_coords % 1.0

        device = frac_coords.device
        dtype = frac_coords.dtype
        vector = self.coord_head == "vector"
        channels = self.uma.node_dim
        outs: list[torch.Tensor] = []
        valid: list[torch.Tensor] = []
        l1s: list[torch.Tensor] = []
        cell_invs: list[torch.Tensor] = []
        offset = 0
        for i, n_t in enumerate(num_atoms):
            n = int(n_t.item())
            data_i = SimpleNamespace(
                atom_types=z[offset : offset + n].detach(),
                frac_coords=frac[offset : offset + n].detach(),
                lengths=lengths[i : i + 1].detach(),
                angles=angles[i : i + 1].detach(),
                num_atoms=num_atoms[i : i + 1],
            )
            ok = True
            try:
                nodes = self.uma.encode_nodes(data_i)[0]
                if nodes.shape != (n, self.node_dim):
                    raise RuntimeError(
                        f"UMA nodes shape {tuple(nodes.shape)} != ({n}, {self.node_dim})"
                    )
                nodes = nodes.to(device=device, dtype=dtype)
                if vector:
                    l1 = self.uma.last_l1
                    if l1 is None or l1.shape != (n, 3, channels):
                        raise RuntimeError(f"UMA l=1 shape {None if l1 is None else tuple(l1.shape)}")
                    l1 = l1.to(device=device, dtype=dtype)
                    cell_inv = torch.linalg.inv(self.uma.last_cell.double()).to(device=device, dtype=dtype)
            except Exception:
                ok = False
                nodes = torch.zeros((n, self.node_dim), device=device, dtype=dtype)
                if vector:
                    l1 = torch.zeros((n, 3, channels), device=device, dtype=dtype)
                    cell_inv = torch.eye(3, device=device, dtype=dtype)
            outs.append(nodes)
            valid.append(torch.full((n,), ok, device=device, dtype=torch.bool))
            if vector:
                l1s.append(l1)
                cell_invs.append(cell_inv.expand(n, 3, 3))
            offset += n
        h = torch.cat(outs, dim=0)
        self.last_node_features = h
        self.last_node_valid = torch.cat(valid, dim=0)
        if vector:
            self.coord_out.l1 = torch.cat(l1s, dim=0)
            self.coord_out.cell_inv = torch.cat(cell_invs, dim=0)
        return h
