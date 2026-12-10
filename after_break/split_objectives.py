"""Four separate Stage-2 objectives. Each job trains only one of them.

The frozen UMA nodes are pooled, then a residual predictor conditioned on the
query energy is trained to land on the true crystal's code (JEPA). Heads
never see the true code. They see a distance between the predicted code and
the neighbor code, which is what inference will have.

Objective 1 uses mean pooling and walks the neighbor code toward the teacher
by cosine-similarity ascent. Objective 2 reads ΔN from the elementwise
absolute difference and its L1 norm. Objective 3 reads the lattice change
from the Euclidean residual. Objective 4 reads composition from a cosine
map or a continuous Jaccard map of the two codes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_scatter import scatter

from after_break.attention_jepa import ExtensiveAttentionPool, NeighborNodeBank
from after_break.energy_condition import TotalEnergyEmbedding
from after_break.jepa_prior import NeighborTable
from after_break.seq_prior import AttentionNodePool, UMAGlobalPrior
from aligned_pipeline.joint_model import build_mlp
from aligned_pipeline.lattice_bridge import scaled_global_lattice_to_physical
from cdvae.pl_modules.n_predict import bitwise_predict, build_n_head, compute_n_loss


def _unit(z: torch.Tensor) -> torch.Tensor:
    return F.normalize(z, dim=-1, eps=1e-6)


class SplitObjectivePrior(UMAGlobalPrior):
    """One objective per run. The hydra config selects which."""

    def __init__(
        self,
        objective: str = "ascent",
        pool_kind: str = "mean",
        distance: str = "cosine",
        neighbor_table_path: str = "",
        train_embeddings_path: str = "",
        train_crystal_path: str = "",
        n_loss: str = "categorical",
        delta_min: int = -30,
        delta_max: int = 30,
        absolute_n_max: int = 150,
        ascent_steps: int = 4,
        cost_latent: float = 1.0,
        energy_n_basis: int = 50,
        energy_total_mean: float = -710.1373047201959,
        energy_total_std: float = 222.73313439663238,
        **kwargs,
    ) -> None:
        objective = str(objective)
        pool_kind = str(pool_kind)
        distance = str(distance)
        if objective not in {"ascent", "delta_n", "delta_lattice", "delta_composition"}:
            raise ValueError(f"unknown objective {objective!r}")
        if pool_kind not in {"mean", "sum", "attn"}:
            raise ValueError(f"unknown pool_kind {pool_kind!r}")
        if distance not in {"cosine", "l1", "euclidean", "jaccard"}:
            raise ValueError(f"unknown distance {distance!r}")
        requested = str(n_loss)
        kwargs["n_loss"] = "bitwise"
        kwargs.setdefault("normalize_uma_input", False)
        kwargs.setdefault("pool", "mean")
        kwargs.setdefault("encode_num_atoms", False)
        kwargs.setdefault("n_cond", "none")
        kwargs.setdefault("prop_cond", "none")
        kwargs.setdefault("max_sane_loss", 1.0e4)
        super().__init__(**kwargs)
        self.hparams.objective = objective
        self.hparams.pool_kind = pool_kind
        self.hparams.distance = distance
        self.hparams.n_loss = requested
        self.hparams.delta_min = int(delta_min)
        self.hparams.delta_max = int(delta_max)
        self.hparams.absolute_n_max = int(absolute_n_max)
        self.hparams.ascent_steps = int(ascent_steps)
        self.hparams.cost_latent = float(cost_latent)
        self.hparams.neighbor_table_path = str(neighbor_table_path)
        self.hparams.train_embeddings_path = str(train_embeddings_path)
        self.hparams.train_crystal_path = str(train_crystal_path)

        latent_dim = int(self.hparams.latent_dim)
        hidden_dim = int(self.hparams.hidden_dim)
        n_layers = int(self.hparams.fc_num_layers)
        node_dim = int(self.hparams.node_feature_dim)
        self.query_energy = TotalEnergyEmbedding(
            float(energy_total_mean),
            float(energy_total_std),
            n_basis=int(energy_n_basis),
        )
        energy_dim = self.query_energy.out_dim
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim + energy_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        self.ascent_lr = nn.Parameter(torch.tensor(0.1))
        self.sum_attn = None
        self.softmax_attn = None
        if pool_kind == "attn" and objective == "delta_n":
            # Extensive gates. Softmax attention is a mean and drops the count.
            self.sum_attn = ExtensiveAttentionPool(node_dim, energy_dim, hidden_dim)
        elif pool_kind == "attn":
            self.softmax_attn = AttentionNodePool(node_dim)

        head_in = latent_dim + 1
        if objective == "delta_composition" and distance == "jaccard":
            head_in = 2 * latent_dim + 1
        if objective == "delta_n":
            n_classes = int(delta_max) - int(delta_min) + 1
            if requested == "categorical":
                self.n_head = build_mlp(head_in, hidden_dim, n_layers, n_classes)
            elif requested == "bitwise":
                self.n_head = build_n_head(
                    "bitwise",
                    latent_dim=head_in,
                    hidden_dim=hidden_dim,
                    n_min=0,
                    n_max=int(delta_max) - int(delta_min),
                )
            else:
                raise ValueError(f"n_loss must be categorical or bitwise, got {requested!r}")
        if objective == "delta_lattice":
            self.lattice_head = build_mlp(head_in, hidden_dim, n_layers, 6)
        if objective == "delta_composition":
            self.composition_head = build_mlp(head_in, hidden_dim, n_layers, 100)
        self._table: NeighborTable | None = None
        self._bank: NeighborNodeBank | None = None
        self._geom: dict[str, torch.Tensor | list[str]] | None = None
        self._geom_index: dict[str, int] | None = None

    def setup(self, stage: str | None = None) -> None:
        del stage
        table_path = str(self.hparams.neighbor_table_path)
        if self._table is None:
            if not table_path or not Path(table_path).is_file():
                raise FileNotFoundError(f"neighbor table not found: {table_path}")
            self._table = NeighborTable.load(table_path)
        needs_nodes = self.hparams.pool_kind in {"sum", "attn"}
        embed_path = str(self.hparams.train_embeddings_path)
        if needs_nodes and self._bank is None:
            if not embed_path or not Path(embed_path).is_file():
                raise FileNotFoundError(f"UMA node cache not found: {embed_path}")
            self._bank = NeighborNodeBank(table_path, embed_path)
        needs_geom = self.hparams.objective in {"delta_lattice", "delta_composition"}
        crystal_path = str(self.hparams.train_crystal_path)
        if needs_geom and self._geom is None:
            if not crystal_path or not Path(crystal_path).is_file():
                raise FileNotFoundError(f"train crystals not found: {crystal_path}")
            self._geom = _load_geometry(crystal_path)
            self._geom_index = {
                str(material_id): row
                for row, material_id in enumerate(self._geom["ids"])
            }

    def _ids(self, batch) -> list[str]:
        raw = getattr(batch, "material_id", None)
        count = int(batch.num_graphs)
        if isinstance(raw, str):
            return [raw]
        ids = [str(item) for item in raw]
        if len(ids) != count:
            raise RuntimeError(f"material_id length {len(ids)} != batch graphs {count}")
        return ids

    def _energy_features(self, batch) -> torch.Tensor:
        raw = batch.get("energy_total") if hasattr(batch, "get") else None
        if raw is None:
            raise RuntimeError("batch is missing energy_total")
        return self.query_energy(raw.reshape(-1).float())

    def _encode_nodes(
        self,
        nodes: torch.Tensor,
        batch_index: torch.Tensor,
        *,
        sample: bool,
    ) -> torch.Tensor:
        nodes = self.compressor.input_norm(nodes)
        kind = str(self.hparams.pool_kind)
        n_max = float(self.hparams.absolute_n_max)
        if kind == "mean":
            pooled = scatter(nodes, batch_index, dim=0, reduce="mean")
        elif kind == "sum":
            pooled = scatter(nodes, batch_index, dim=0, reduce="sum") / max(n_max, 1.0)
        elif self.sum_attn is not None:
            pooled = self.sum_attn(nodes, batch_index, None, n_max)
            return pooled
        else:
            pooled = self.softmax_attn(nodes, batch_index)
        mu = self.compressor.fc_mu(pooled)
        if sample and str(self.hparams.objective) == "ascent":
            logvar = self.compressor.fc_logvar(pooled)
            return self.compressor.reparameterize(mu, logvar)
        return mu

    def _neighbor_code(self, ids: list[str], device, *, sample: bool) -> tuple[torch.Tensor, torch.Tensor]:
        assert self._table is not None
        if str(self.hparams.pool_kind) == "mean":
            pooled, neighbor_n = self._table.gather(ids)
            pooled = pooled.to(device=device, dtype=torch.float32)
            neighbor_n = neighbor_n.to(device=device)
            mu = self.compressor.fc_mu(pooled)
            if sample and str(self.hparams.objective) == "ascent":
                logvar = self.compressor.fc_logvar(pooled)
                return self.compressor.reparameterize(mu, logvar), neighbor_n
            return mu, neighbor_n
        assert self._bank is not None
        nodes, batch_index, neighbor_n = self._bank.gather(ids)
        nodes = nodes.to(device=device)
        batch_index = batch_index.to(device=device)
        return self._encode_nodes(nodes, batch_index, sample=sample), neighbor_n.to(device)

    def _predict(self, z_neighbor: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        features = torch.cat([z_neighbor, energy.to(dtype=z_neighbor.dtype)], dim=-1)
        return z_neighbor + self.predictor(features)

    def _ascend(self, z: torch.Tensor, proposal: torch.Tensor) -> torch.Tensor:
        """Walk ``z`` toward ``proposal`` by the gradient of cosine similarity."""
        step = F.softplus(self.ascent_lr)
        moved = z
        for _ in range(int(self.hparams.ascent_steps)):
            unit_z = _unit(moved)
            unit_u = _unit(proposal)
            cosine = (unit_z * unit_u).sum(dim=-1, keepdim=True)
            grad = unit_u - cosine * unit_z
            moved = moved + step * grad
        return moved

    def _distance_features(self, z_hat: torch.Tensor, z_neighbor: torch.Tensor) -> torch.Tensor:
        kind = str(self.hparams.distance)
        if kind == "l1":
            absolute = (z_hat - z_neighbor).abs()
            l1 = absolute.mean(dim=-1, keepdim=True)
            return torch.cat([absolute, l1], dim=-1)
        if kind == "euclidean":
            residual = z_hat - z_neighbor
            l2 = residual.norm(dim=-1, keepdim=True)
            return torch.cat([residual, l2], dim=-1)
        if kind == "cosine":
            cosine = (_unit(z_hat) * _unit(z_neighbor)).sum(dim=-1, keepdim=True)
            return torch.cat([_unit(z_hat) - _unit(z_neighbor), 1.0 - cosine], dim=-1)
        left = F.softplus(z_hat)
        right = F.softplus(z_neighbor)
        smaller = torch.minimum(left, right)
        larger = torch.maximum(left, right)
        jaccard = 1.0 - smaller.sum(dim=-1, keepdim=True) / larger.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.cat([smaller, larger, jaccard], dim=-1)

    def _delta_label(self, true_n: torch.Tensor, neighbor_n: torch.Tensor):
        raw = true_n.long().view(-1) - neighbor_n.long().view(-1)
        clipped = raw.clamp(int(self.hparams.delta_min), int(self.hparams.delta_max))
        label = clipped - int(self.hparams.delta_min)
        return raw, label

    def _delta_loss(self, logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if str(self.hparams.n_loss) == "categorical":
            return F.cross_entropy(logits, label.long())
        result = compute_n_loss(
            "bitwise",
            logits,
            label,
            n_min=0,
            n_max=int(self.hparams.delta_max) - int(self.hparams.delta_min),
            train=True,
        )
        return result.loss.mean()

    def _predict_delta(self, logits: torch.Tensor) -> torch.Tensor:
        if str(self.hparams.n_loss) == "categorical":
            return logits.argmax(dim=-1) + int(self.hparams.delta_min)
        code = bitwise_predict(
            logits, 0, int(self.hparams.delta_max) - int(self.hparams.delta_min)
        )
        return code + int(self.hparams.delta_min)

    def _neighbor_rows(self, ids: list[str]) -> torch.Tensor:
        assert self._table is not None and self._geom_index is not None
        rows = []
        for material_id in ids:
            neighbor_id = self._table.train_ids[self._table.query_neighbor[str(material_id)]]
            if neighbor_id not in self._geom_index:
                raise KeyError(f"train crystals have no neighbor {neighbor_id}")
            rows.append(self._geom_index[neighbor_id])
        return torch.tensor(rows, dtype=torch.long)

    def _scaled_from_rows(self, rows: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        assert self._geom is not None
        lengths = self._geom["lengths"][rows].to(device=reference.device, dtype=reference.dtype)
        angles = self._geom["angles"][rows].to(device=reference.device, dtype=reference.dtype)
        counts = self._geom["num_atoms"][rows].to(device=reference.device)
        if self.lattice_scale_method == "scale_length":
            lengths = lengths / counts.float().view(-1, 1).pow(1.0 / 3.0)
        self.lattice_scaler.match_device(reference)
        return self.lattice_scaler.transform(torch.cat([lengths, angles], dim=-1))

    def _composition_loss(self, batch, logits: torch.Tensor):
        per_atom = logits.repeat_interleave(batch.num_atoms, dim=0)
        target = (batch.atom_types.long() - 1).clamp(0, 99)
        loss = F.cross_entropy(per_atom, target)
        top1 = (per_atom.argmax(dim=-1) == target).float().mean()
        return loss, top1

    def _reject_reason(self, tensors, losses) -> str | None:
        names = ("proposal", "z_true", "z_neighbor", "loss")
        for name, tensor in zip(names, tensors):
            if torch.is_tensor(tensor) and not torch.isfinite(tensor).all():
                return f"nonfinite {name}"
        for key, value in losses.items():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                return f"nonfinite {key}"
        if float(losses["loss"].detach()) > float(self.hparams.max_sane_loss):
            return f"loss {float(losses['loss'].detach()):.3g} above {self.hparams.max_sane_loss:g}"
        return None

    def _shared_step(self, batch, prefix: str):
        if self._table is None:
            self.setup()
        device = batch.num_atoms.device
        sample = prefix == "train" and str(self.hparams.objective) == "ascent"
        ids = self._ids(batch)
        true_nodes = batch.get("uma_node_features")
        if true_nodes is None:
            raise RuntimeError("batch is missing uma_node_features")
        z_true = self._encode_nodes(true_nodes.float(), batch.batch.long(), sample=sample)
        z_neighbor, neighbor_n = self._neighbor_code(ids, device, sample=sample)
        energy = self._energy_features(batch).to(device=device, dtype=z_neighbor.dtype)
        proposal = self._predict(z_neighbor, energy)
        latent_loss = F.mse_loss(proposal, z_true.detach())
        objective = str(self.hparams.objective)
        losses: dict[str, torch.Tensor] = {"latent_loss": latent_loss}

        if objective == "ascent":
            moved = self._ascend(z_neighbor, proposal)
            cosine = (_unit(moved) * _unit(z_true.detach())).sum(dim=-1).mean()
            before = (_unit(z_neighbor) * _unit(z_true.detach())).sum(dim=-1).mean()
            cosine_distance = 1.0 - cosine
            losses["cosine_distance"] = cosine_distance
            losses["cosine_before"] = 1.0 - before
            loss = cosine_distance + float(self.hparams.cost_latent) * latent_loss
        elif objective == "delta_n":
            features = self._distance_features(proposal, z_neighbor)
            logits = self.n_head(features)
            raw, label = self._delta_label(batch.num_atoms, neighbor_n)
            n_loss = self._delta_loss(logits, label)
            pred = self._predict_delta(logits)
            losses["n_loss"] = n_loss
            losses["delta_mae"] = (pred - raw).abs().float().mean()
            losses["delta_accuracy"] = (pred == raw).float().mean()
            losses["copy_mae"] = raw.abs().float().mean()
            loss = n_loss + float(self.hparams.cost_latent) * latent_loss
        elif objective == "delta_lattice":
            features = self._distance_features(proposal, z_neighbor)
            pred_delta = self.lattice_head(features)
            true_scaled = self._lattice_target(batch, pred_delta)
            neighbor_scaled = self._scaled_from_rows(self._neighbor_rows(ids), pred_delta)
            target = true_scaled - neighbor_scaled
            lattice_loss = F.mse_loss(pred_delta, target)
            restored = neighbor_scaled + pred_delta
            lengths, angles = scaled_global_lattice_to_physical(
                restored,
                batch.num_atoms,
                self.lattice_scaler,
                lattice_scale_method=self.lattice_scale_method,
            )
            losses["lattice_loss"] = lattice_loss
            losses["lattice_mae_lengths"] = (lengths - batch.lengths).abs().mean()
            losses["lattice_mae_angles"] = (angles - batch.angles).abs().mean()
            loss = lattice_loss + float(self.hparams.cost_latent) * latent_loss
        else:
            features = self._distance_features(proposal, z_neighbor)
            logits = self.composition_head(features)
            composition_loss, top1 = self._composition_loss(batch, logits)
            losses["composition_loss"] = composition_loss
            losses["composition_top1"] = top1
            loss = composition_loss + float(self.hparams.cost_latent) * latent_loss

        losses["loss"] = loss
        watched = (proposal, z_true, z_neighbor, loss)
        reason = self._reject_reason(watched, losses)
        if reason is not None:
            finite = {
                key: value
                for key, value in losses.items()
                if torch.is_tensor(value) and torch.isfinite(value).all()
            }
            if prefix != "train" and finite:
                self.log_dict(
                    {f"{prefix}_{key}": value for key, value in finite.items()},
                    on_step=False,
                    on_epoch=True,
                    prog_bar=False,
                    batch_size=batch.num_graphs,
                )
            if not getattr(self, "_reported_reject", False):
                print(f"[ab15] skipped {prefix} batch because {reason}", flush=True)
                self._reported_reject = True
            self.log(
                f"{prefix}_nonfinite_skipped",
                torch.ones((), device=device),
                on_step=False,
                on_epoch=True,
                batch_size=batch.num_graphs,
            )
            return None
        self.log_dict(
            {f"{prefix}_{key}": value for key, value in losses.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch.num_graphs,
        )
        return losses["loss"]

    def training_step(self, batch: Any, batch_idx: int):
        del batch_idx
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int):
        del batch_idx
        return self._shared_step(batch, "val")

    def test_step(self, batch: Any, batch_idx: int):
        del batch_idx
        return self._shared_step(batch, "test")


def _load_geometry(path: str) -> dict[str, torch.Tensor | list[str]]:
    rows = torch.load(path, map_location="cpu", weights_only=False)
    ids: list[str] = []
    lengths = []
    angles = []
    counts = []
    hists = []
    fracs = []
    atomic_numbers = []
    for row in rows:
        frac, atom_types, length, angle, _a, _b, num_atoms, _c = row["graph_arrays"]
        n = int(num_atoms)
        ids.append(str(row["mp_id"]))
        lengths.append(torch.as_tensor(length, dtype=torch.float32).view(3))
        angles.append(torch.as_tensor(angle, dtype=torch.float32).view(3))
        counts.append(n)
        z = torch.as_tensor(atom_types, dtype=torch.long).view(-1)
        atomic_numbers.append(z)
        fracs.append(torch.as_tensor(frac, dtype=torch.float32).view(-1, 3))
        hists.append(torch.bincount((z.clamp(1, 100) - 1), minlength=100).float())
    offsets = torch.zeros(len(ids) + 1, dtype=torch.long)
    if counts:
        offsets[1:] = torch.tensor(counts, dtype=torch.long).cumsum(0)
    return {
        "ids": ids,
        "lengths": torch.stack(lengths),
        "angles": torch.stack(angles),
        "num_atoms": torch.tensor(counts, dtype=torch.long),
        "composition": torch.stack(hists),
        "atomic_numbers": torch.cat(atomic_numbers) if atomic_numbers else torch.zeros(0, dtype=torch.long),
        "frac_coords": torch.cat(fracs) if fracs else torch.zeros(0, 3),
        "offsets": offsets,
    }
