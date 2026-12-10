"""
UMA s-1p2 encoder for CDVAE (replaces DimeNetPlusPlusWrap).

Contract (same as old DimeNet wrap):
  forward(data: PyG Batch) -> Tensor (B, num_targets)

Uses FairChem task=odac; graph built inside AtomicData / otf_graph.
CrystalNN / DimeNet edges are ignored.

Default readout is AtomAttentionCompressor (trainable); UMA backbone stays frozen.
After each forward, self.last_attn_loss holds batch-mean Shannon entropy of attention.

For l=0 + l=1 + l=2, irrep_invariants returns [N, 3*node_dim] = [N, 384] with
node_dim=128: l0 (128) + ||l1|| (128) + ||l2|| (128). Set node_feature_dim=384
to pass that tensor through unchanged (Identity adapter). The joint training
config may use node_feature_dim=256 with a trainable fusion MLP instead.
"""
from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from ase import Atoms
from ase.geometry import cellpar_to_cell


# uma-s-1p2 odac: 128 channels per irrep block; l0+l1+l2 invariant stack = 384.
UMA_CHANNEL_DIM = 128
UMA_L012_FEATURE_DIM = 3 * UMA_CHANNEL_DIM  # 128 + 128 + 128


class AtomAttentionCompressor(nn.Module):
    """
    Compress UMA node_emb_l0 [N, d] -> crystal vector [1, d] via attention.

    1. Mean pool:  t = mean(X)
    2. Project:    q = t W_q, K = X W_k, V = X W_v
    3. Attention:  a = softmax(q K^T / sqrt(d))
    4. Message:    m = a V
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.scale = math.sqrt(d_model)
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        atom_features: torch.Tensor,
        *,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if atom_features.dim() != 2:
            raise ValueError(f"Expected [N, d], got {tuple(atom_features.shape)}")
        if atom_features.size(-1) != self.d_model:
            raise ValueError(
                f"Expected d_model={self.d_model}, got {atom_features.size(-1)}"
            )

        target = atom_features.mean(dim=0, keepdim=True)
        query = self.W_q(target)
        keys = self.W_k(atom_features)
        values = self.W_v(atom_features)
        scores = (query @ keys.transpose(0, 1)) / self.scale
        attention_weights = F.softmax(scores, dim=-1)
        message = attention_weights @ values

        if return_attention:
            return message, attention_weights
        return message


def _attention_entropy(attn: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Shannon entropy H = -sum a log a for weights shape (1, N) or (N,)."""
    a = attn.reshape(-1)
    return -(a * (a + eps).log()).sum()


def irrep_invariants(
    node_embedding: torch.Tensor,
    *,
    channel_dim: int,
    representation: str,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Convert UMA scalar/vector/tensor node irreps into invariant features.

    FairChem eSCN outputs either ``[N, sph, C]`` or ``[N, C, sph]``. For
    ``lmax=2``, the first nine spherical components are packed as l=0 (1),
    l=1 (3), and l=2 (5). Norms across each irrep's spherical components are
    invariant under rotations, unlike raw l=1/l=2 coordinates.
    """
    if representation not in {"l0", "l0_l1_l2"}:
        raise ValueError(
            "representation must be 'l0' or 'l0_l1_l2', "
            f"got {representation!r}"
        )
    if node_embedding.ndim == 2:
        if representation != "l0":
            raise RuntimeError(
                "UMA returned scalar-only node embeddings "
                f"{tuple(node_embedding.shape)}; l0_l1_l2 requires "
                "at least 9 spherical components."
            )
        if node_embedding.shape[-1] != channel_dim:
            raise RuntimeError(
                f"expected node width {channel_dim}, got "
                f"{node_embedding.shape[-1]}"
            )
        return node_embedding
    if node_embedding.ndim != 3:
        raise RuntimeError(
            "expected UMA node_embedding [N,sph,C] or [N,C,sph], got "
            f"{tuple(node_embedding.shape)}"
        )

    # Canonicalize to [N, sph, C] using the known scalar channel width.
    if node_embedding.shape[2] == channel_dim:
        spherical = node_embedding
    elif node_embedding.shape[1] == channel_dim:
        spherical = node_embedding.transpose(1, 2)
    else:
        raise RuntimeError(
            "could not identify UMA channel axis for node_embedding "
            f"{tuple(node_embedding.shape)} with channel_dim={channel_dim}"
        )

    if spherical.shape[1] < 1:
        raise RuntimeError("UMA returned no spherical node components")
    l0 = spherical[:, 0, :]
    if representation == "l0":
        return l0
    if spherical.shape[1] < 9:
        raise RuntimeError(
            "UMA l0_l1_l2 representation requires >=9 spherical components "
            f"(1+3+5); received shape {tuple(node_embedding.shape)}"
        )

    l1_norm = torch.sqrt(
        spherical[:, 1:4, :].square().sum(dim=1).clamp_min(eps)
    )
    l2_norm = torch.sqrt(
        spherical[:, 4:9, :].square().sum(dim=1).clamp_min(eps)
    )
    return torch.cat([l0, l1_norm, l2_norm], dim=-1)


class IrrepInvariantFusion(nn.Module):
    """Optional adapter after l=0/l=1/l=2 invariant stack.

    When output_dim == 3 * channel_dim (384 for uma-s-1p2), uses Identity so
    encode_nodes returns [N, 128+128+128] unchanged.
    """

    def __init__(
        self,
        channel_dim: int,
        output_dim: int,
        representation: str,
    ) -> None:
        super().__init__()
        self.channel_dim = int(channel_dim)
        self.output_dim = int(output_dim)
        self.representation = representation
        input_dim = (
            self.channel_dim
            if representation == "l0"
            else 3 * self.channel_dim
        )
        if input_dim == self.output_dim:
            self.adapter = nn.Identity()
        else:
            self.adapter = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, self.output_dim),
                nn.SiLU(),
                nn.Linear(self.output_dim, self.output_dim),
            )

    def forward(self, node_embedding: torch.Tensor) -> torch.Tensor:
        features = irrep_invariants(
            node_embedding,
            channel_dim=self.channel_dim,
            representation=self.representation,
        )
        return self.adapter(features)


def _batch_to_atoms_list(data) -> List[Atoms]:
    """Split a PyG crystal batch into ASE Atoms (one structure each)."""
    atom_types = data.atom_types.detach().cpu().numpy()
    frac = data.frac_coords.detach().cpu().numpy()
    # A one-crystal batch stores lengths as [3], not [1, 3]. Indexing [i]
    # then returns one number and L[1] raises.
    lengths = data.lengths.detach().cpu().reshape(-1, 3).numpy()
    angles = data.angles.detach().cpu().reshape(-1, 3).numpy()
    num_atoms = data.num_atoms.detach().cpu().reshape(-1).tolist()

    atoms_list: List[Atoms] = []
    offset = 0
    for i, n in enumerate(num_atoms):
        n = int(n)
        Z = atom_types[offset : offset + n]
        F = frac[offset : offset + n]
        F = F % 1.0
        L = lengths[i].reshape(-1)[:3]
        A = angles[i].reshape(-1)[:3]
        cell = cellpar_to_cell(
            [float(L[0]), float(L[1]), float(L[2]),
             float(A[0]), float(A[1]), float(A[2])]
        )
        atoms_list.append(
            Atoms(
                numbers=Z,
                scaled_positions=F,
                cell=cell,
                pbc=True,
            )
        )
        offset += n
    return atoms_list


def _prepare_atoms(atoms: Atoms, task_name: str) -> None:
    try:
        from fairchem.core.units.mlip_unit.api.inference import validate_uma_atoms_data
        validate_uma_atoms_data(atoms, task_name)
        return
    except Exception:
        pass
    if "charge" not in atoms.info:
        atoms.info["charge"] = 0
    if "spin" not in atoms.info:
        atoms.info["spin"] = 1 if task_name == "omol" else 0


class UMAEncoderWrap(nn.Module):
    """
    Frozen UMA backbone → invariant irrep fusion → attention/mean/sum readout.

    Hydra / CDVAE pass num_targets=latent_dim (384 for l0_l1_l2 joint training).
    Sets self.last_attn_loss after each forward (0 for non-attention readout).
    """

    def __init__(
        self,
        num_targets: int,
        model_name: str = "uma-s-1p2",
        task_name: str = "odac",
        freeze: bool = True,
        node_dim: int = 128,
        node_feature_dim: Optional[int] = None,
        representation: str = "l0",
        readout: str = "attention",
        device: str = "cuda",
        checkpoint: Optional[str] = None,
    ):
        super().__init__()
        self.num_targets = int(num_targets)
        self.model_name = model_name
        self.task_name = task_name
        self.node_dim = int(node_dim)
        self.node_feature_dim = int(node_feature_dim or node_dim)
        self.representation = representation
        self.readout = readout
        self._device_str = device

        # Lazy-loaded so Hydra can instantiate on CPU import
        self._predictor = None
        self._backbone = None
        self._torch_device = None
        self._checkpoint = checkpoint or os.environ.get("UMA_CHECKPOINT")

        self.irrep_fusion = IrrepInvariantFusion(
            channel_dim=self.node_dim,
            output_dim=self.node_feature_dim,
            representation=self.representation,
        )
        if num_targets == self.node_feature_dim:
            self.proj = nn.Identity()
        else:
            self.proj = nn.Linear(self.node_feature_dim, num_targets)

        self.attn_pool = (
            AtomAttentionCompressor(self.node_feature_dim)
            if readout == "attention"
            else None
        )
        self.last_attn_loss: Optional[torch.Tensor] = None
        self._freeze = freeze

    def _ensure_loaded(self, runtime_device: torch.device) -> None:
        if self._backbone is not None:
            self._torch_device = runtime_device
            self._sync_trainable_device(runtime_device)
            return

        from fairchem.core.datasets import data_list_collater
        from fairchem.core.datasets.atomic_data import AtomicData
        # stash for forward
        self._AtomicData = AtomicData
        self._data_list_collater = data_list_collater

        device_str = self._device_str
        if runtime_device.type == "cpu":
            device_str = "cpu"

        ckpt = self._checkpoint
        if ckpt and os.path.isfile(ckpt):
            from fairchem.core.units.mlip_unit import load_predict_unit
            try:
                predictor = load_predict_unit(str(ckpt), device=device_str)
            except TypeError:
                predictor = load_predict_unit(str(ckpt))
        else:
            from fairchem.core import pretrained_mlip
            predictor = pretrained_mlip.get_predict_unit(
                self.model_name, device=device_str
            )

        model = predictor.model
        if hasattr(model, "module"):
            model = model.module
        model.to(runtime_device)
        model.eval()
        backbone = model.backbone
        backbone.eval()
        if self._freeze:
            for p in model.parameters():
                p.requires_grad_(False)

        # UMA-ALIGNED: keep the frozen pretrained model external to this
        # module's state_dict. Otherwise assigning nn.Module attributes here
        # registers the full UMA backbone and duplicates it in every CDVAE
        # checkpoint. Attention/projection layers remain normally registered.
        object.__setattr__(self, "_predictor", predictor)
        object.__setattr__(self, "_model", model)
        object.__setattr__(self, "_backbone", backbone)
        self._torch_device = runtime_device
        self._sync_trainable_device(runtime_device)

    def _sync_trainable_device(self, device: torch.device) -> None:
        """Move registered fusion/readout modules onto ``device``.

        The frozen UMA backbone is stored outside ``nn.Module`` registration, so
        callers must still move this wrapper (or rely on Lightning). Smoke tests
        and ad-hoc scripts often only move the batch; keep trainable heads aligned.
        """
        self.irrep_fusion.to(device)
        if self.attn_pool is not None:
            self.attn_pool.to(device)
        self.proj.to(device)

    def _encode_one_atoms(self, atoms: Atoms) -> torch.Tensor:
        """Return frozen invariant node features ``[N, node_feature_dim]``."""
        _prepare_atoms(atoms, self.task_name)
        device = self._torch_device
        self._backbone.eval()

        atomic_data = self._AtomicData.from_ase(
            atoms,
            task_name=self.task_name,
            r_edges=False,
        )
        batch = self._data_list_collater([atomic_data], otf_graph=True)
        if hasattr(batch, "to"):
            batch = batch.to(device)

        with torch.no_grad():
            # Prefer predictor.predict path on CUDA (FairChem graph/device quirks)
            if device.type == "cuda" and hasattr(self._predictor, "predict"):
                try:
                    self._predictor.predict(batch)
                except Exception:
                    pass
            out = self._backbone.forward(batch)

        node = None
        for key in ("node_embedding", "node_emb", "atomic_embedding"):
            if key in out:
                node = out[key]
                break
        if node is None:
            raise KeyError(f"UMA backbone missing node emb; keys={list(out.keys())}")

        # Detach frozen UMA output before the trainable invariant fusion
        # adapter. l=1/l=2 norms retain geometry while making global heads
        # rotation invariant.
        return self.irrep_fusion(node.detach().float())

    def forward(self, data) -> torch.Tensor:
        """
        data: torch_geometric Batch from CrystDataset
        returns: (B, num_targets)
        """
        device = data.frac_coords.device
        node_features = self.encode_nodes(data)
        crystal_embs = []
        entropies = []

        for node_l0 in node_features:
            if self.readout == "attention":
                assert self.attn_pool is not None
                message, attn = self.attn_pool(node_l0, return_attention=True)
                crystal = message.squeeze(0)
                entropies.append(_attention_entropy(attn))
            elif self.readout == "mean":
                crystal = node_l0.mean(dim=0)
            elif self.readout == "sum":
                crystal = node_l0.sum(dim=0)
            else:
                raise NotImplementedError(f"readout={self.readout}")
            crystal_embs.append(crystal)

        if entropies:
            self.last_attn_loss = torch.stack(entropies).mean()
        else:
            self.last_attn_loss = torch.zeros(
                (), device=device, dtype=data.frac_coords.dtype
            )

        hidden = torch.stack(crystal_embs, dim=0)
        return self.proj(hidden)

    def encode_nodes(self, data) -> List[torch.Tensor]:
        """Return one frozen-UMA, trainable-fusion ``[N_i, D]`` tensor.

        The joint global-head/CrystalFlow model performs its own residual
        attention-VAE compression, so it consumes these invariant node features
        before any legacy readout in this wrapper.
        """
        device = data.frac_coords.device
        self._ensure_loaded(device)
        self._sync_trainable_device(device)
        node_features = []
        for atoms in _batch_to_atoms_list(data):
            node_l0 = self._encode_one_atoms(atoms)
            node_features.append(
                node_l0.to(
                    device=device,
                    dtype=data.frac_coords.dtype,
                )
            )
        return node_features

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
