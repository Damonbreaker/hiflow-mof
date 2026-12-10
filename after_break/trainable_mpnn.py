"""Trainable crystal encoders in place of the frozen UMA node cache.

The graph is the crystal: atomic numbers, fractional coordinates, and the cell.
Node features stay per atom so the existing mean, sum, and attention pools
still see atoms. A projection makes every backbone emit 384 dimensions.

- ``mace``: MACE-MP medium, about 4.7M parameters, correlation order 3.
  Dense, so a batch of several crystals fits on one GPU. Forward runs in
  train mode with forces turned off; weight gradients still flow.
- ``uma``: the local uma-s-1p2 checkpoint. This is UMA-S. About 50M
  parameters are active on one configuration; the checkpoint stores the
  experts for the other tasks as well. It is not a dense 1.4B model.
  Forces and activation checkpointing are off, and the forward stays in
  eval so the mixture-of-experts routing matches inference. Every backbone
  weight still requires grad.
- ``escn`` and ``equiformer_v2``: fairchem 1 checkpoints
  (``ESCN_CHECKPOINT``, ``EQUIFORMER_V2_CHECKPOINT``). Stage-2 jobs may run
  under ``FAIRCHEM1_PYTHON``. Joint jobs run under ``JOINT_PYTHON`` and load
  eSCN via ``fairchem_v1_bootstrap`` (fairchem 1.10 site + fairchem 2 UMA).
  eSCN contributes invariant energy-block features; EquiformerV2 l=0 channels.
  Both are batch 1.

The job exits if a fairchem checkpoint is missing or the forward has no
node tensor. It does not train on a scalar energy.
"""

from __future__ import annotations

import dataclasses
import os

import torch
from torch import nn

from cdvae.pl_modules.encoder_uma import UMAEncoderWrap, _batch_to_atoms_list, _prepare_atoms


KINDS = ("mace", "uma", "lora_uma", "escn", "equiformer_v2", "nequip")


def _mace_configuration(configuration_cls, atoms):
    import inspect

    fields = {
        "atomic_numbers": atoms.numbers,
        "positions": atoms.positions,
        "energy": None,
        "forces": None,
        "stress": None,
        "cell": atoms.cell.array,
        "pbc": tuple(bool(flag) for flag in atoms.pbc),
    }
    params = inspect.signature(configuration_cls).parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()):
        return configuration_cls(**fields)
    return configuration_cls(**{key: value for key, value in fields.items() if key in params})


class TrainableCrystalEncoder(nn.Module):
    """One pretrained MPNN. ``node_features`` is ``[N, out_dim]`` with grad."""

    def __init__(
        self,
        kind: str,
        out_dim: int = 384,
        checkpoint: str = "",
        uma_task: str = "odac",
    ) -> None:
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"encoder kind must be one of {KINDS}, got {kind!r}")
        self.kind = kind
        self.out_dim = int(out_dim)
        self.checkpoint = str(checkpoint or "")
        self.uma_task = str(uma_task or "odac")
        self._ready = False
        if kind == "mace":
            self.impl = _MACENodes(self.out_dim, self.checkpoint)
        elif kind in {"uma", "lora_uma"}:
            self.impl = _FairchemNodes(
                self.out_dim,
                self.checkpoint,
                self.uma_task,
                "uma",
                lora=(kind == "lora_uma"),
            )
        elif kind == "nequip":
            self.impl = _NequIPNodes(self.out_dim, self.checkpoint)
        else:
            from after_break.fairchem_v1_encoder import FairchemV1Nodes

            self.impl = FairchemV1Nodes(self.out_dim, self.checkpoint, kind)

    def materialize(self, device: torch.device) -> None:
        self.impl.materialize(device)
        if not self._ready:
            trainable = sum(p.numel() for p in self.impl.parameters() if p.requires_grad)
            print(
                f"[ab15] {self.kind} trainable_params={trainable} node_dim={self.out_dim}",
                flush=True,
            )
            self._ready = True

    def node_features(self, batch) -> torch.Tensor:
        self.materialize(batch.frac_coords.device)
        nodes = self.impl.node_features(batch)
        if nodes.ndim != 2 or int(nodes.shape[-1]) != self.out_dim:
            raise RuntimeError(
                f"{self.kind} node features must be [N, {self.out_dim}], got {tuple(nodes.shape)}"
            )
        if nodes.shape[0] != int(batch.num_nodes):
            raise RuntimeError(
                f"{self.kind} returned {nodes.shape[0]} nodes, batch has {int(batch.num_nodes)}"
            )
        return nodes


def _accept_e3nn04_mace_pickle() -> None:
    """Let e3nn 0.5 unpickle a MACE-MP-0 file written by e3nn 0.4.

    e3nn 0.4 stored each codegen blob as raw bytes. e3nn 0.5 unpacks
    ``(buffer_type, buffer)``. Unpacking the bytes object raises
    ``ValueError: too many values to unpack (expected 2)``.
    """
    import e3nn
    from e3nn.util.codegen._mixin import CodeGenMixin

    if getattr(CodeGenMixin, "_ab15_old_codegen", False):
        return
    if str(getattr(e3nn, "__version__", "")).startswith("0.4"):
        CodeGenMixin._ab15_old_codegen = True
        print(f"[ab15] mace e3nn {e3nn.__version__} {e3nn.__file__}", flush=True)
        return
    original = CodeGenMixin.__setstate__

    def __setstate__(self, state):
        state = dict(state)
        blobs = state.get("__codegen__")
        if isinstance(blobs, dict):
            rewritten = {}
            for name, blob in blobs.items():
                if isinstance(blob, (bytes, bytearray)):
                    rewritten[name] = ("torchscript", bytes(blob))
                else:
                    rewritten[name] = blob
            state["__codegen__"] = rewritten
        return original(self, state)

    CodeGenMixin.__setstate__ = __setstate__
    CodeGenMixin._ab15_old_codegen = True
    print(f"[ab15] patched e3nn {e3nn.__version__} codegen unpickle", flush=True)


class _MACENodes(nn.Module):
    def __init__(self, out_dim: int, checkpoint: str) -> None:
        super().__init__()
        self.out_dim = out_dim
        self.checkpoint = checkpoint
        self.project: nn.Linear | None = None

    def materialize(self, device: torch.device) -> None:
        if getattr(self, "backbone", None) is None:
            _accept_e3nn04_mace_pickle()
            from mace.calculators import mace_mp

            model_arg = self.checkpoint if self.checkpoint else "medium"
            calc = mace_mp(model=model_arg, device=str(device), default_dtype="float32")
            backbone = calc.models[0].to(device)
            for param in backbone.parameters():
                param.requires_grad_(True)
            self.backbone = backbone
            self._cutoff = float(backbone.r_max)
            self._numbers = [int(z) for z in backbone.atomic_numbers]
        else:
            self.backbone.to(device)
        if self.project is None:
            width = int(self._probe(device).shape[-1])
            self.project = nn.Linear(width, self.out_dim).to(device)
        else:
            self.project.to(device)

    def _graphs(self, batch, device: torch.device):
        from mace.data import AtomicData, Configuration
        from mace.tools import AtomicNumberTable
        from mace.tools.torch_geometric.batch import Batch

        # AtomicData subclasses MACE's own Data, not the env's torch_geometric.data.Data.
        # The env DataLoader rejects it with "invalid type: AtomicData".
        table = AtomicNumberTable(self._numbers)
        graphs = [
            AtomicData.from_config(
                _mace_configuration(Configuration, atoms),
                z_table=table,
                cutoff=self._cutoff,
            )
            for atoms in _batch_to_atoms_list(batch)
        ]
        return Batch.from_data_list(graphs).to(device)

    def _forward(self, graph):
        payload = graph.to_dict() if hasattr(graph, "to_dict") else graph
        try:
            return self.backbone(
                payload,
                training=True,
                compute_force=False,
                compute_virials=False,
                compute_stress=False,
            )
        except TypeError:
            return self.backbone(payload, training=True, compute_force=False)

    def _probe(self, device: torch.device) -> torch.Tensor:
        from torch_geometric.data import Data

        dummy = Data(
            atom_types=torch.tensor([6, 8]),
            frac_coords=torch.tensor([[0.1, 0.1, 0.1], [0.3, 0.2, 0.2]], dtype=torch.float32),
            lengths=torch.tensor([[8.0, 8.0, 8.0]]),
            angles=torch.tensor([[90.0, 90.0, 90.0]]),
            num_atoms=torch.tensor([2]),
        ).to(device)
        return self._raw_nodes(dummy)

    def _raw_nodes(self, batch) -> torch.Tensor:
        graph = self._graphs(batch, batch.frac_coords.device)
        self.backbone.train()
        out = self._forward(graph)
        if not isinstance(out, dict) or "node_feats" not in out:
            keys = sorted(out) if isinstance(out, dict) else type(out).__name__
            raise RuntimeError(f"MACE forward has no node_feats: {keys}")
        return out["node_feats"]

    def node_features(self, batch) -> torch.Tensor:
        assert self.project is not None
        return self.project(self._raw_nodes(batch).float())


class _FairchemNodes(UMAEncoderWrap):
    """UMA through the fairchem unit loader (full FT or LoRA)."""

    def __init__(
        self,
        out_dim: int,
        checkpoint: str,
        task_name: str,
        kind: str,
        lora: bool = False,
        lora_rank: int = 8,
        lora_alpha: float = 16.0,
    ) -> None:
        if not checkpoint or not os.path.isfile(checkpoint):
            raise FileNotFoundError(
                f"{kind} checkpoint is missing: {checkpoint or '(empty path)'}"
            )
        super().__init__(
            num_targets=out_dim,
            model_name=kind,
            task_name=task_name,
            freeze=False,
            node_dim=128,
            node_feature_dim=out_dim,
            representation="l0_l1_l2",
            readout="mean",
            device="cpu",
            checkpoint=checkpoint,
        )
        self.kind = kind
        self._lora = bool(lora)
        self._lora_rank = int(lora_rank)
        self._lora_alpha = float(lora_alpha)
        self._lora_ready = False
        self._flat: nn.Linear | None = None
        self._probed = False

    def materialize(self, device: torch.device) -> None:
        self._ensure_loaded(device)
        backbone = self._backbone
        if getattr(backbone, "regress_config", None) is not None:
            backbone.regress_config = dataclasses.replace(
                backbone.regress_config, forces=False, stress=False, hessian=False
            )
        for module in backbone.modules():
            if hasattr(module, "activation_checkpoint_chunk_size"):
                module.activation_checkpoint_chunk_size = None
        if self._lora and not self._lora_ready:
            from after_break.lora_utils import freeze_except_lora, inject_lora_linear

            n_repl = inject_lora_linear(
                backbone, rank=self._lora_rank, alpha=self._lora_alpha, max_layers=128
            )
            frozen, live = freeze_except_lora(backbone)
            print(
                f"[ab16] lora_uma injected {n_repl} Linear→LoRA "
                f"(rank={self._lora_rank}); lora_params={live} frozen={frozen}",
                flush=True,
            )
            self._lora_ready = True
        elif not self._lora:
            for param in backbone.parameters():
                param.requires_grad_(True)
        if getattr(self, "backbone", None) is None:
            self.backbone = backbone
        self.backbone.to(device)
        self._torch_device = device
        self._sync_trainable_device(device)
        if self._flat is not None:
            self._flat.to(device)
            for param in self._flat.parameters():
                param.requires_grad_(True)
        if not self._probed:
            from ase import Atoms

            probe = Atoms(
                numbers=[6, 8],
                positions=[[0.0, 0.0, 0.0], [1.2, 0.0, 0.0]],
                cell=[8.0, 8.0, 8.0],
                pbc=True,
            )
            with torch.no_grad():
                nodes = self._encode_one_atoms(probe)
            print(
                f"[ab15] {self.kind} probe nodes {tuple(nodes.shape)}",
                flush=True,
            )
            self._probed = True

    def _encode_one_atoms(self, atoms) -> torch.Tensor:
        _prepare_atoms(atoms, self.task_name)
        self.backbone.eval()
        atomic_data = self._AtomicData.from_ase(
            atoms, task_name=self.task_name, r_edges=False
        )
        graph = self._data_list_collater([atomic_data], otf_graph=True)
        if hasattr(graph, "to"):
            graph = graph.to(self._torch_device)
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            out = self.backbone.forward(graph)
        return self._nodes_from_output(out)

    def _nodes_from_output(self, out) -> torch.Tensor:
        node = None
        if isinstance(out, dict):
            for key in ("node_embedding", "node_emb", "atomic_embedding", "node_feats"):
                if key in out and torch.is_tensor(out[key]):
                    node = out[key]
                    break
            if node is None:
                raise RuntimeError(
                    f"{self.kind} forward has no node tensor: {sorted(out)}"
                )
        elif torch.is_tensor(out):
            node = out
        else:
            raise RuntimeError(f"{self.kind} forward returned {type(out).__name__}")
        node = node.float()
        if node.ndim == 3:
            return self.irrep_fusion(node)
        if node.ndim == 2:
            if self._flat is None:
                self._flat = nn.Linear(int(node.shape[-1]), self.num_targets).to(node.device)
            return self._flat(node)
        raise RuntimeError(f"{self.kind} node tensor rank {node.ndim} is not 2 or 3")

    def node_features(self, batch) -> torch.Tensor:
        self.materialize(batch.frac_coords.device)
        parts = [self._encode_one_atoms(atoms) for atoms in _batch_to_atoms_list(batch)]
        return torch.cat(parts, dim=0)


class _NequIPNodes(nn.Module):
    """Trainable radial message-passing encoder (NequIP/Allegro stand-in).

    If ``checkpoint`` points to a deployed NequIP/Allegro ``.pth``, we load it.
    Otherwise we train a small periodic edge-MLP MPNN from scratch so Stage 2
    jobs can run without a separate Allegro install.
    """

    def __init__(self, out_dim: int, checkpoint: str = "", cutoff: float = 6.0) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.checkpoint = str(checkpoint or "")
        self.cutoff = float(cutoff)
        self._ready = False
        self.embed = nn.Embedding(100, 64)
        self.edge_mlp = nn.Sequential(
            nn.Linear(1 + 64 * 2, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.out = nn.Sequential(
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, self.out_dim),
        )
        self._deployed = None

    def materialize(self, device: torch.device) -> None:
        if self._ready:
            self.to(device)
            return
        if self.checkpoint and os.path.isfile(self.checkpoint):
            try:
                from nequip.scripts.deploy import load_deployed_model

                model, _ = load_deployed_model(self.checkpoint, device=str(device))
                self._deployed = model
                print(f"[ab17] loaded deployed NequIP/Allegro {self.checkpoint}", flush=True)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[ab17] deploy load failed ({exc}); using builtin radial MPNN",
                    flush=True,
                )
                self._deployed = None
        else:
            print(
                "[ab17] no NEQUIP deploy ckpt; training builtin radial MPNN "
                f"(cutoff={self.cutoff} A, out={self.out_dim})",
                flush=True,
            )
        self.to(device)
        for param in self.parameters():
            param.requires_grad_(True)
        self._ready = True

    def _cart(self, batch) -> torch.Tensor:
        # lengths/angles -> approx Cartesian via fractional * diag(lengths)
        # (good enough for a radius graph; not a full lattice transform).
        lengths = batch.lengths.view(-1, 3)
        scale = lengths[batch.batch]
        return batch.frac_coords.float() * scale

    def _radius_edges(self, pos: torch.Tensor, batch_index: torch.Tensor):
        """Per-graph radius edges without torch_cluster (max 32 neighbors)."""
        src_all, dst_all = [], []
        for g in batch_index.unique().tolist():
            idx = (batch_index == int(g)).nonzero(as_tuple=False).view(-1)
            if int(idx.numel()) < 2:
                continue
            p = pos[idx]
            dist = torch.cdist(p, p)
            dist.fill_diagonal_(float("inf"))
            k = min(32, int(idx.numel()) - 1)
            topv, topi = dist.topk(k, largest=False, dim=-1)
            mask = topv < self.cutoff
            rows = torch.arange(idx.numel(), device=pos.device).unsqueeze(1).expand_as(topi)
            s = idx[rows[mask]]
            d = idx[topi[mask]]
            src_all.append(s)
            dst_all.append(d)
        if not src_all:
            # isolated atoms: self messages via zeros path
            n = pos.shape[0]
            eye = torch.arange(n, device=pos.device)
            return eye, eye
        return torch.cat(src_all), torch.cat(dst_all)

    def _builtin_nodes(self, batch) -> torch.Tensor:
        pos = self._cart(batch)
        z = (batch.atom_types.long().view(-1) - 1).clamp(0, 99)
        h = self.embed(z)
        src, dst = self._radius_edges(pos, batch.batch.long())
        dist = (pos[src] - pos[dst]).norm(dim=-1, keepdim=True).clamp(min=1e-6)
        msg = self.edge_mlp(torch.cat([dist, h[src], h[dst]], dim=-1))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        return self.out(h + agg)

    def node_features(self, batch) -> torch.Tensor:
        self.materialize(batch.frac_coords.device)
        if self._deployed is not None:
            raise RuntimeError(
                "Deployed NequIP forward is not wired for CDVAE batches yet; "
                "unset NEQUIP checkpoint to use the builtin radial MPNN, or "
                "extend _NequIPNodes for your deploy format."
            )
        return self._builtin_nodes(batch)
