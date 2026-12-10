"""Stage 1: energy-conditioned attention JEPA for the atom-count change.

UMA node features stay frozen. One attention pool is shared. The teacher
reads the true crystal. The student reads the energy-nearest neighbor and
the query energy. A residual predictor maps the student code onto the
teacher code, and one linear decoder reads ΔN from that code.

The pool is a sum of gated node features, not a softmax. Softmax weights
add up to one and delete the atom count, which is the quantity this stage
has to keep. Dividing by the dataset maximum count keeps the scale stable
without turning the sum back into a mean.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_scatter import scatter

from after_break.energy_condition import TotalEnergyEmbedding
from after_break.jepa_prior import NeighborTable
from after_break.seq_prior import UMAGlobalPrior


class ExtensiveAttentionPool(nn.Module):
    """Positive per-node gates, then a sum. Output is ``[B, D]``."""

    def __init__(self, d_model: int, energy_dim: int, hidden_dim: int) -> None:
        super().__init__()
        d_model = int(d_model)
        self.node = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, d_model),
        )
        self.teacher_gate = nn.Linear(d_model, 1)
        self.student_gate = nn.Linear(d_model + int(energy_dim), 1)
        nn.init.zeros_(self.teacher_gate.weight)
        nn.init.zeros_(self.teacher_gate.bias)
        nn.init.zeros_(self.student_gate.weight)
        nn.init.zeros_(self.student_gate.bias)

    def forward(
        self,
        nodes: torch.Tensor,
        batch_index: torch.Tensor,
        energy: torch.Tensor | None,
        n_max: float,
    ) -> torch.Tensor:
        hidden = self.node(nodes)
        if energy is None:
            gate = F.softplus(self.teacher_gate(hidden))
        else:
            energy_per_node = energy[batch_index]
            gate = F.softplus(self.student_gate(torch.cat([hidden, energy_per_node], dim=-1)))
        pooled = scatter(gate * hidden, batch_index, dim=0, reduce="sum")
        return pooled / max(float(n_max), 1.0)


class NeighborNodeBank:
    """CPU store of the training UMA nodes, indexed by the neighbor table."""

    def __init__(self, table_path: str, embeddings_path: str) -> None:
        table = NeighborTable.load(table_path)
        self.train_ids = list(table.train_ids)
        self.query_neighbor = dict(table.query_neighbor)
        payload = torch.load(embeddings_path, map_location="cpu", weights_only=False)
        embeddings = payload.get("node_embeddings")
        material_ids = payload.get("material_ids")
        if embeddings is None or material_ids is None:
            raise ValueError(f"{embeddings_path} needs node_embeddings and material_ids")
        self.nodes = {
            str(material_id): torch.as_tensor(embedding, dtype=torch.float32).contiguous()
            for material_id, embedding in zip(material_ids, embeddings, strict=True)
        }

    def gather(self, query_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        chunks = []
        batch_index = []
        counts = []
        for row, query_id in enumerate(query_ids):
            key = str(query_id)
            if key not in self.query_neighbor:
                raise KeyError(f"neighbor table has no query {key}")
            neighbor_id = self.train_ids[self.query_neighbor[key]]
            features = self.nodes.get(neighbor_id)
            if features is None:
                raise KeyError(f"no UMA nodes for neighbor {neighbor_id}")
            chunks.append(features)
            batch_index.append(torch.full((features.shape[0],), row, dtype=torch.long))
            counts.append(int(features.shape[0]))
        return (
            torch.cat(chunks, dim=0),
            torch.cat(batch_index, dim=0),
            torch.tensor(counts, dtype=torch.long),
        )


class AttentionJEPAPrior(UMAGlobalPrior):
    """Teacher on the true crystal, student on the neighbor plus query energy."""

    def __init__(
        self,
        neighbor_table_path: str = "",
        train_embeddings_path: str = "",
        cost_latent: float = 1.0,
        cost_delta: float = 1.0,
        absolute_n_max: int = 150,
        energy_n_basis: int = 50,
        energy_total_mean: float = -710.1373047201959,
        energy_total_std: float = 222.73313439663238,
        **kwargs,
    ) -> None:
        kwargs.setdefault("normalize_uma_input", False)
        kwargs.setdefault("pool", "mean")
        kwargs.setdefault("encode_num_atoms", False)
        kwargs.setdefault("n_cond", "none")
        kwargs.setdefault("prop_cond", "none")
        kwargs.setdefault("max_sane_loss", 1.0e4)
        super().__init__(**kwargs)
        latent_dim = int(self.hparams.latent_dim)
        hidden_dim = int(self.hparams.hidden_dim)
        self.hparams.neighbor_table_path = str(neighbor_table_path)
        self.hparams.train_embeddings_path = str(train_embeddings_path)
        self.hparams.cost_latent = float(cost_latent)
        self.hparams.cost_delta = float(cost_delta)
        self.hparams.absolute_n_max = int(absolute_n_max)
        self.query_energy = TotalEnergyEmbedding(
            float(energy_total_mean),
            float(energy_total_std),
            n_basis=int(energy_n_basis),
        )
        self.pool_attn = ExtensiveAttentionPool(
            int(self.hparams.node_feature_dim),
            self.query_energy.out_dim,
            hidden_dim,
        )
        self.predictor = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        self.delta_head = nn.Linear(latent_dim, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)
        self._bank: NeighborNodeBank | None = None

    def setup(self, stage: str | None = None) -> None:
        del stage
        if self._bank is not None:
            return
        table_path = str(self.hparams.neighbor_table_path)
        embed_path = str(self.hparams.train_embeddings_path)
        if not table_path or not Path(table_path).is_file():
            raise FileNotFoundError(f"neighbor table not found: {table_path}")
        if not embed_path or not Path(embed_path).is_file():
            raise FileNotFoundError(f"UMA node cache not found: {embed_path}")
        self._bank = NeighborNodeBank(table_path, embed_path)

    def _ids(self, batch) -> list[str]:
        raw = getattr(batch, "material_id", None)
        count = int(batch.num_graphs)
        if isinstance(raw, str):
            return [raw]
        ids = [str(item) for item in raw]
        if len(ids) != count:
            raise RuntimeError(f"material_id length {len(ids)} != batch graphs {count}")
        return ids

    def _energy(self, batch) -> torch.Tensor:
        raw = batch.get("energy_total") if hasattr(batch, "get") else None
        if raw is None:
            raise RuntimeError("batch is missing energy_total")
        return raw.reshape(-1).float()

    def _true_nodes(self, batch) -> tuple[torch.Tensor, torch.Tensor]:
        features = batch.get("uma_node_features")
        if features is None:
            raise RuntimeError("batch is missing uma_node_features")
        return features.float(), batch.batch.long()

    def _shared_step(self, batch, prefix: str):
        if self._bank is None:
            self.setup()
        device = batch.num_atoms.device
        ids = self._ids(batch)
        neighbor_nodes, neighbor_batch, neighbor_n = self._bank.gather(ids)
        neighbor_nodes = neighbor_nodes.to(device=device)
        neighbor_batch = neighbor_batch.to(device=device)
        neighbor_n = neighbor_n.to(device=device)
        true_nodes, true_batch = self._true_nodes(batch)
        energy = self.query_energy(self._energy(batch).to(device)).to(dtype=true_nodes.dtype)
        n_max = float(self.hparams.absolute_n_max)

        z_true = self.pool_attn(true_nodes, true_batch, None, n_max)
        z_student = self.pool_attn(neighbor_nodes, neighbor_batch, energy, n_max)
        z_hat = z_student + self.predictor(z_student)
        delta = batch.num_atoms.view(-1).float() - neighbor_n.float()
        pred_student = self.delta_head(z_hat).view(-1)
        pred_teacher = self.delta_head(z_true).view(-1)
        latent_loss = F.mse_loss(z_hat, z_true.detach())
        n_loss = F.l1_loss(pred_student, delta) + F.l1_loss(pred_teacher, delta)
        loss = float(self.hparams.cost_latent) * latent_loss + float(self.hparams.cost_delta) * n_loss
        rounded = pred_student.detach().round()
        losses = {
            "loss": loss,
            "n_loss": n_loss,
            "latent_loss": latent_loss,
            "delta_mae": (pred_student.detach() - delta).abs().mean(),
            "delta_accuracy": (rounded == delta).float().mean(),
            "copy_mae": delta.abs().mean(),
        }
        if not self._step_is_sane((z_hat, z_true, pred_student), losses):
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
