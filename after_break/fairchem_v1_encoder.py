"""eSCN and EquiformerV2 from fairchem 1 checkpoints.

The UMA / joint environment is fairchem 2 and does not register eSCN. Joint
training needs both stacks in one process: UMA flow (fairchem 2) + eSCN prior
(fairchem 1.10). ``fairchem_v1_bootstrap`` loads the fairchem1 tree from
``FAIRCHEM1_SITE`` / ``FAIRCHEM1_PYTHON`` and swaps it in only while building
or running the eSCN graph path.

Node features are the invariant channels the pretrained network already
computes. Forces stay off. The weights still require grad.
"""

from __future__ import annotations

import inspect
import os

import torch
from ase import Atoms
from torch import nn

from cdvae.pl_modules.encoder_uma import _batch_to_atoms_list


def _invariant_channels(value) -> torch.Tensor:
    if hasattr(value, "embedding"):
        value = value.embedding
    if value.ndim == 3:
        return value[:, 0, :]
    return value


def _strip_module(key: str) -> str:
    while key.startswith("module."):
        key = key[len("module.") :]
    return key


def _need_dual_stack() -> bool:
    """True when the live env is fairchem 2 but we still want eSCN."""
    if os.environ.get("FAIRCHEM1_SITE") or os.environ.get("FAIRCHEM1_PYTHON"):
        return True
    try:
        from fairchem.core.common.registry import registry

        registry.get_model_class("escn")
        return False
    except Exception:
        return True


def _model_class(kind: str):
    import e3nn  # noqa: F401

    if kind == "escn":
        import fairchem.core.models.escn.escn  # noqa: F401
        names = ("escn",)
    else:
        import fairchem.core.models.equiformer_v2.equiformer_v2  # noqa: F401
        names = ("equiformer_v2", "equiformer_v2_backbone")
    from fairchem.core.common.registry import registry

    last_error = None
    for name in names:
        try:
            return registry.get_model_class(name)
        except Exception as exc:  # registry raises KeyError or ValueError
            last_error = exc
    raise RuntimeError(
        f"fairchem 1 has no {kind} class ({names}). {last_error}"
    )


# Both ODAC S2EF checkpoints use sphere_channels = 128. A sizing
# forward during setup runs on CPU and leaves SO(3) grids and Wigner
# caches there. The training batch is on CUDA, and bmm then mixes them.
_NODE_IN = 128


def _on_device(value: torch.Tensor, device: torch.device) -> bool:
    if value.device.type != device.type:
        return False
    if value.device.type == "cuda":
        return (value.device.index or 0) == (device.index or 0)
    return True


def _move_plain_tensors(module: nn.Module, device: torch.device) -> None:
    """Move tensors fairchem stores as attributes, not parameters."""
    for child in module.modules():
        owned = {id(tensor) for tensor in child.parameters(recurse=False)}
        owned.update(id(tensor) for tensor in child.buffers(recurse=False))
        cached = getattr(child, "mask_indices_cache", None)
        if torch.is_tensor(cached) and not _on_device(cached, device):
            child.mask_indices_cache = None
            child.lmax_cache = None
            child.mmax_cache = None
        rescale = getattr(child, "rotate_inv_rescale_cache", None)
        if torch.is_tensor(rescale) and not _on_device(rescale, device):
            child.rotate_inv_rescale_cache = None
        grid = getattr(child, "to_grid_mat", None)
        if (
            torch.is_tensor(grid)
            and not _on_device(grid, device)
            and hasattr(child, "initialized")
        ):
            child.initialized = False
        for name, value in list(vars(child).items()):
            if name.startswith("_") or not torch.is_tensor(value):
                continue
            if id(value) in owned or _on_device(value, device):
                continue
            setattr(child, name, value.to(device))


class FairchemV1Nodes(nn.Module):
    def __init__(self, out_dim: int, checkpoint: str, kind: str) -> None:
        super().__init__()
        if kind not in {"escn", "equiformer_v2"}:
            raise ValueError(f"fairchem 1 encoder kind must be escn or equiformer_v2, got {kind}")
        self.out_dim = int(out_dim)
        self.checkpoint = checkpoint
        self.kind = kind
        self.project: nn.Linear | None = None
        self._a2g = None

    def materialize(self, device: torch.device) -> None:
        if getattr(self, "backbone", None) is None:
            self.backbone = self._load()
            for param in self.backbone.parameters():
                param.requires_grad_(True)
        if self.project is None:
            self.project = nn.Linear(_NODE_IN, self.out_dim)
            print(
                f"[ab15] {self.kind} fairchem1 node_in={_NODE_IN}",
                flush=True,
            )
        self._place(device)

    def _place(self, device: torch.device) -> None:
        self.backbone.to(device)
        if self.project is not None:
            self.project.to(device)
        _move_plain_tensors(self.backbone, device)

    def _load(self) -> nn.Module:
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        attributes = dict(checkpoint["config"]["model_attributes"])
        attributes["otf_graph"] = True

        def _build():
            model_cls = _model_class(self.kind)
            accepted = inspect.signature(model_cls.__init__).parameters
            kwargs = {key: value for key, value in attributes.items() if key in accepted}
            if "regress_forces" in accepted:
                kwargs["regress_forces"] = True
            model = model_cls(**kwargs)
            state = {
                _strip_module(key): value
                for key, value in checkpoint["state_dict"].items()
            }
            missing, unexpected = model.load_state_dict(state, strict=False)
            loaded = len(state) - len(unexpected)
            print(
                f"[ab15] {self.kind} loaded {loaded} tensors, "
                f"missing {len(missing)}, unexpected {len(unexpected)}",
                flush=True,
            )
            if loaded < 10:
                raise RuntimeError(
                    f"{self.kind} checkpoint did not match {model_cls.__name__}. "
                    f"First unexpected keys: {unexpected[:8]}"
                )
            model.regress_forces = False
            return model

        if _need_dual_stack():
            from after_break.fairchem_v1_bootstrap import fairchem1_active

            with fairchem1_active():
                return _build()
        return _build()

    def _graph(self, atoms: Atoms, device: torch.device):
        from torch_geometric.data import Batch

        def _make():
            from fairchem.core.preprocessing import AtomsToGraphs

            if self._a2g is None:
                self._a2g = AtomsToGraphs(
                    r_energy=False,
                    r_forces=False,
                    r_distances=False,
                    r_pbc=True,
                    r_edges=False,
                )
            return Batch.from_data_list([self._a2g.convert(atoms)])

        if _need_dual_stack():
            from after_break.fairchem_v1_bootstrap import fairchem1_active

            with fairchem1_active():
                graph = _make()
        else:
            graph = _make()
        return graph.to(device)

    def _raw_nodes(self, atoms: Atoms, device: torch.device) -> torch.Tensor:
        self._place(device)
        graph = self._graph(atoms, device)
        self.backbone.eval()
        captured: dict[str, torch.Tensor] = {}
        handle = None
        if hasattr(self.backbone, "energy_block"):

            def _keep(_module, args):
                captured["nodes"] = args[0]

            handle = self.backbone.energy_block.register_forward_pre_hook(_keep)

        def _forward():
            with torch.set_grad_enabled(torch.is_grad_enabled()):
                return self.backbone(graph)

        try:
            # eSCN forward may import fairchem helpers; keep v1 active if dual.
            if _need_dual_stack():
                from after_break.fairchem_v1_bootstrap import fairchem1_active

                with fairchem1_active():
                    output = _forward()
            else:
                output = _forward()
        finally:
            if handle is not None:
                handle.remove()
        if isinstance(output, dict) and "node_embedding" in output:
            nodes = _invariant_channels(output["node_embedding"])
        elif "nodes" in captured:
            # EquiformerV2's energy block receives the node embedding.
            # eSCN's energy block receives one row per sphere sample, so a
            # 144-atom crystal arrives as 144*128 rows. Fold those samples
            # back to one vector per atom.
            nodes = _invariant_channels(captured["nodes"])
            n_atoms = len(atoms)
            if (
                nodes.ndim == 2
                and n_atoms > 0
                and nodes.shape[0] != n_atoms
                and nodes.shape[0] % n_atoms == 0
            ):
                samples = nodes.shape[0] // n_atoms
                nodes = nodes.view(n_atoms, samples, -1).mean(dim=1)
        else:
            keys = sorted(output) if isinstance(output, dict) else type(output).__name__
            raise RuntimeError(f"{self.kind} forward has no node features: {keys}")
        if nodes.ndim != 2:
            raise RuntimeError(f"{self.kind} node tensor rank {nodes.ndim}, shape {tuple(nodes.shape)}")
        if int(nodes.shape[-1]) != _NODE_IN:
            raise RuntimeError(
                f"{self.kind} node width is {int(nodes.shape[-1])}, expected {_NODE_IN}"
            )
        return nodes

    def node_features(self, batch) -> torch.Tensor:
        assert self.project is not None
        device = batch.frac_coords.device
        parts = [
            self.project(self._raw_nodes(atoms, device).float())
            for atoms in _batch_to_atoms_list(batch)
        ]
        return torch.cat(parts, dim=0)
