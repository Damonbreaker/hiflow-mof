"""Stage 2 that predicts the true crystal from its energy-nearest neighbor.

Both crystals use the same mean-pool VAE on cached UMA nodes. A residual
predictor reads the neighbor code and the query total energy and is trained
to land on the true crystal's posterior mean. Lattice, composition, and the
atom-count change are read from that predicted code, which is also the code
generation will have. The true code is anchored by the same lattice and
composition losses so the KL term cannot erase it.

``ΔN`` is an integer in ``[delta_min, delta_max]`` (default −30…+30).
``n_loss=categorical`` is a 61-way softmax. ``n_loss=bitwise`` is the
existing bitwise head on the shifted index ``ΔN - delta_min``.

Ablation 10 turns on ``count_sees_neighbor_n`` and ``anchor_absolute_n``.
The ΔN head then reads the neighbor count beside the predicted code, and a
second head reads the true posterior mean and is trained on the absolute
count. Both stay off by default, so an ablation 9 resume still matches.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch_scatter import scatter

from after_break.energy_condition import TotalEnergyEmbedding
from after_break.seq_prior import UMAGlobalPrior
from aligned_pipeline.joint_model import build_mlp
from cdvae.pl_modules.n_predict import bitwise_predict, build_n_head, compute_n_loss


def nearest_train_indices(
    query_energy: torch.Tensor,
    train_energy: torch.Tensor,
    exclude: torch.Tensor | None = None,
    chunk: int = 2048,
    query_group: torch.Tensor | None = None,
    train_group: torch.Tensor | None = None,
) -> torch.Tensor:
    """Index of the nearest training energy for each query.

    ``exclude[q]`` is one training row to ignore (the query itself), or ``-1``.
    ``query_group`` and ``train_group`` ban every training row in the same
    group, which is how a whole MOF is left out. Distances are computed in
    chunks so the full query-by-train matrix is never materialized.
    """
    query_energy = query_energy.float().view(-1)
    train_energy = train_energy.float().view(-1)
    if train_energy.numel() == 0:
        raise ValueError("training energy cloud is empty")
    if exclude is not None and int(exclude.numel()) != int(query_energy.numel()):
        raise ValueError(
            f"exclude length {int(exclude.numel())} != queries {int(query_energy.numel())}"
        )
    if (query_group is None) != (train_group is None):
        raise ValueError("query_group and train_group must be passed together")
    if query_group is not None:
        query_group = query_group.long().view(-1)
        train_group = train_group.long().view(-1)
        if int(query_group.numel()) != int(query_energy.numel()):
            raise ValueError("query_group length does not match the queries")
        if int(train_group.numel()) != int(train_energy.numel()):
            raise ValueError("train_group length does not match the training cloud")
    chosen = []
    width = max(int(chunk), 1)
    for start in range(0, int(query_energy.numel()), width):
        stop = min(start + width, int(query_energy.numel()))
        dist = (query_energy[start:stop, None] - train_energy[None, :]).abs()
        if exclude is not None:
            banned = exclude[start:stop].long()
            rows = torch.arange(stop - start)
            valid = banned >= 0
            dist[rows[valid], banned[valid]] = float("inf")
        if query_group is not None:
            groups = query_group[start:stop]
            same = groups[:, None] == train_group[None, :]
            same = same & (groups[:, None] >= 0)
            dist = dist.masked_fill(same, float("inf"))
        if not bool(torch.isfinite(dist).any(dim=1).all()):
            raise ValueError("every training crystal was excluded for a query")
        chosen.append(dist.argmin(dim=1))
    return torch.cat(chosen)


def _mof_groups(names: list[str], codes: dict[str, int]) -> list[int]:
    groups = []
    for name in names:
        key = str(name)
        if key not in codes:
            codes[key] = len(codes)
        groups.append(codes[key])
    return groups


def assemble_neighbor_table(
    train: dict,
    val: dict,
    test: dict,
    embeddings: dict[str, torch.Tensor],
    chunk: int = 2048,
    exclude_same_mof: bool = False,
) -> dict:
    """Train pools plus one energy-nearest training neighbor per crystal id.

    ``train``, ``val``, and ``test`` are property-cloud payloads. A crystal
    that also sits in the training split is not allowed to be its own neighbor.
    With ``exclude_same_mof``, every frame of the query ``mof_name`` is left
    out, so the neighbor is a different framework.
    """
    train_ids = [str(item) for item in train["material_ids"]]
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("duplicate training material ids")
    train_index = {material_id: index for index, material_id in enumerate(train_ids)}
    rows = []
    sums = []
    for material_id in train_ids:
        features = embeddings.get(material_id)
        if features is None:
            raise KeyError(f"training crystal {material_id} has no UMA embedding")
        if features.ndim != 2 or int(features.shape[-1]) != 384:
            raise ValueError(
                f"{material_id}: expected [N, 384], got {tuple(features.shape)}"
            )
        rows.append(features.float().mean(dim=0))
        sums.append(features.float().sum(dim=0))
    train_pool = torch.stack(rows)
    train_sum = torch.stack(sums)
    train_energy = train["energy_total"].float().view(-1)

    query_ids: list[str] = []
    query_energy: list[float] = []
    query_exclude: list[int] = []
    query_group: list[int] = []
    train_group: torch.Tensor | None = None
    if exclude_same_mof:
        for payload, split in ((train, "train"), (val, "val"), (test, "test")):
            if "mof_name" not in payload:
                raise ValueError(f"{split} payload has no mof_name")
            if len(payload["mof_name"]) != len(payload["material_ids"]):
                raise ValueError(f"{split} mof_name and material_ids differ in length")
        codes: dict[str, int] = {}
        train_group_list = _mof_groups([str(name) for name in train["mof_name"]], codes)
        train_group = torch.tensor(train_group_list, dtype=torch.long)
    for payload, is_train in ((test, False), (val, False), (train, True)):
        names = payload.get("mof_name")
        for row, (material_id, energy) in enumerate(
            zip(payload["material_ids"], payload["energy_total"].tolist())
        ):
            material_id = str(material_id)
            banned = train_index[material_id] if (is_train or material_id in train_index) else -1
            query_ids.append(material_id)
            query_energy.append(float(energy))
            query_exclude.append(int(banned))
            if exclude_same_mof:
                query_group.append(codes[str(names[row])] if str(names[row]) in codes else -1)
    neighbor = nearest_train_indices(
        torch.tensor(query_energy),
        train_energy,
        torch.tensor(query_exclude, dtype=torch.long),
        chunk=chunk,
        query_group=torch.tensor(query_group, dtype=torch.long) if exclude_same_mof else None,
        train_group=train_group,
    )
    by_id: dict[str, int] = {}
    for material_id, index in zip(query_ids, neighbor.tolist()):
        by_id[material_id] = int(index)
    unique_ids = list(by_id)
    return {
        "train_ids": train_ids,
        "train_pool": train_pool,
        "train_sum": train_sum,
        "train_num_atoms": train["num_atoms"].long().view(-1),
        "train_energy": train_energy,
        "query_ids": unique_ids,
        "query_neighbor": torch.tensor(
            [by_id[material_id] for material_id in unique_ids], dtype=torch.long
        ),
    }


class NeighborTable:
    """Mean-pooled training UMA nodes and the energy-nearest training neighbor."""

    def __init__(self, payload: dict) -> None:
        self.train_ids = [str(item) for item in payload["train_ids"]]
        self.train_pool = payload["train_pool"].float().cpu()
        raw_sum = payload.get("train_sum")
        self.train_sum = None if raw_sum is None else raw_sum.float().cpu()
        self.train_num_atoms = payload["train_num_atoms"].long().cpu().view(-1)
        self.query_neighbor = {
            str(query): int(index)
            for query, index in zip(payload["query_ids"], payload["query_neighbor"].tolist())
        }
        if self.train_pool.ndim != 2:
            raise ValueError(
                f"train_pool must be [M, D], got {tuple(self.train_pool.shape)}"
            )
        if self.train_pool.shape[0] != len(self.train_ids):
            raise ValueError("train_pool and train_ids differ in length")
        if self.train_num_atoms.numel() != len(self.train_ids):
            raise ValueError("train_num_atoms and train_ids differ in length")
        if self.train_sum is not None and tuple(self.train_sum.shape) != tuple(self.train_pool.shape):
            raise ValueError(
                f"train_sum {tuple(self.train_sum.shape)} != train_pool {tuple(self.train_pool.shape)}"
            )

    @classmethod
    def load(cls, path: str | Path) -> "NeighborTable":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        return cls(payload)

    def gather(self, material_ids: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        indices = []
        for material_id in material_ids:
            key = str(material_id)
            if key not in self.query_neighbor:
                raise KeyError(f"neighbor table has no query {key}")
            indices.append(self.query_neighbor[key])
        index = torch.tensor(indices, dtype=torch.long)
        return self.train_pool[index], self.train_num_atoms[index]

    def gather_sum(self, material_ids: list[str]) -> torch.Tensor:
        """Raw sum of each neighbor's UMA node features, ``[B, 384]``."""
        if self.train_sum is None:
            raise KeyError(
                "neighbor table has no train_sum; rebuild it for the sum-pool ablation"
            )
        indices = [self.query_neighbor[str(material_id)] for material_id in material_ids]
        return self.train_sum[torch.tensor(indices, dtype=torch.long)]


class JEPANeighborPrior(UMAGlobalPrior):
    """Neighbor code + query energy → predicted true code → three heads."""

    def __init__(
        self,
        neighbor_table_path: str = "",
        delta_min: int = -30,
        delta_max: int = 30,
        cost_latent: float = 1.0,
        n_loss: str = "categorical",
        energy_n_basis: int = 50,
        energy_total_mean: float = -710.1373047201959,
        energy_total_std: float = 222.73313439663238,
        # Ablation 10: the ΔN head also reads the neighbor count. The query
        # energy stays inside the predictor. Default off so ablation 9
        # checkpoints still match this module.
        count_sees_neighbor_n: bool = False,
        # Training-only absolute count on the true posterior mean, so that
        # code has to store N. Generation does not encode the true crystal.
        anchor_absolute_n: bool = False,
        absolute_n_min: int = 1,
        absolute_n_max: int = 150,
        # Ablation 12. The aligned code is built from concat(mean, sum/Nmax).
        # Lattice and composition stay on a readout of the mean. ΔN reads
        # predicted_sum − neighbor_sum. Default off, so earlier checkpoints
        # keep a 384-d mean encoder.
        sum_pool: bool = False,
        cost_sum: float = 1.0,
        **kwargs,
    ) -> None:
        requested = str(n_loss)
        if requested not in {"categorical", "bitwise"}:
            raise ValueError(
                f"n_loss must be 'categorical' or 'bitwise', got {requested!r}"
            )
        delta_min = int(delta_min)
        delta_max = int(delta_max)
        if delta_max < delta_min:
            raise ValueError(f"delta window {delta_min}..{delta_max} is empty")
        # Bitwise head codes the shifted index 0 … (delta_max - delta_min).
        kwargs["n_loss"] = "bitwise"
        kwargs["n_min"] = 0
        kwargs["n_max"] = delta_max - delta_min
        kwargs["freeze_n_head"] = False
        kwargs["n_hierarchy"] = False
        kwargs["encode_num_atoms"] = False
        kwargs["n_cond"] = "none"
        kwargs["prop_cond"] = "none"
        kwargs.setdefault("normalize_uma_input", False)
        super().__init__(**kwargs)
        if bool(self.hparams.normalize_uma_input):
            raise ValueError(
                "normalize_uma_input must be false: neighbor pools are means "
                "of the raw cached UMA nodes"
            )
        self.hparams.n_loss = requested
        self.hparams.delta_min = delta_min
        self.hparams.delta_max = delta_max
        self.hparams.cost_latent = float(cost_latent)
        self.hparams.neighbor_table_path = str(neighbor_table_path)
        self.hparams.n_min = 0
        self.hparams.n_max = delta_max - delta_min
        self.hparams.count_sees_neighbor_n = bool(count_sees_neighbor_n)
        self.hparams.anchor_absolute_n = bool(anchor_absolute_n)
        self.hparams.absolute_n_min = int(absolute_n_min)
        self.hparams.absolute_n_max = int(absolute_n_max)
        self.hparams.sum_pool = bool(sum_pool)
        self.hparams.cost_sum = float(cost_sum)
        if self.hparams.sum_pool and self.hparams.count_sees_neighbor_n:
            raise ValueError("sum_pool already feeds the neighbor into ΔN; do not also append N")

        latent_dim = int(self.hparams.latent_dim)
        hidden_dim = int(self.hparams.hidden_dim)
        n_layers = int(self.hparams.fc_num_layers)
        delta_in = latent_dim + (1 if self.hparams.count_sees_neighbor_n else 0)
        n_classes = delta_max - delta_min + 1
        if requested == "categorical":
            self.n_head = build_mlp(delta_in, hidden_dim, n_layers, n_classes)
        elif self.hparams.count_sees_neighbor_n:
            self.n_head = build_n_head(
                "bitwise",
                latent_dim=delta_in,
                hidden_dim=hidden_dim,
                n_min=0,
                n_max=delta_max - delta_min,
            )
        self.anchor_n_head = None
        if self.hparams.anchor_absolute_n:
            if requested == "categorical":
                self.anchor_n_head = build_mlp(
                    latent_dim, hidden_dim, n_layers, int(absolute_n_max) + 1
                )
            else:
                self.anchor_n_head = build_n_head(
                    "bitwise",
                    latent_dim=latent_dim,
                    hidden_dim=hidden_dim,
                    n_min=int(absolute_n_min),
                    n_max=int(absolute_n_max),
                )
        node_dim = int(self.compressor.d_model)
        self.fc_mu_cat = None
        self.fc_logvar_cat = None
        self.sum_readout = None
        self.mean_readout = None
        if self.hparams.sum_pool:
            if latent_dim != node_dim:
                raise ValueError(
                    f"sum_pool reads a {node_dim}-d sum with a {latent_dim}-d head"
                )
            self.fc_mu_cat = nn.Linear(2 * node_dim, latent_dim)
            self.fc_logvar_cat = nn.Linear(2 * node_dim, latent_dim)
            self.sum_readout = nn.Linear(latent_dim, node_dim)
            self.mean_readout = nn.Linear(latent_dim, latent_dim)
        # Separate from ``energy_cond``: that slot tells the lattice and
        # composition heads to concatenate Gaussian features. Those heads
        # read the predicted code only.
        self.query_energy = TotalEnergyEmbedding(
            float(energy_total_mean),
            float(energy_total_std),
            n_basis=int(energy_n_basis),
        )
        self.predictor = build_mlp(
            int(self.hparams.latent_dim) + self.query_energy.out_dim,
            int(self.hparams.hidden_dim),
            int(self.hparams.fc_num_layers),
            int(self.hparams.latent_dim),
        )
        # A zero residual makes the first prediction the neighbor code.
        last = self.predictor[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self._neighbor_table: NeighborTable | None = None

    def _table(self) -> NeighborTable:
        if self._neighbor_table is None:
            path = str(self.hparams.neighbor_table_path)
            if not path:
                raise RuntimeError("model.neighbor_table_path is empty")
            if not Path(path).is_file():
                raise FileNotFoundError(
                    f"neighbor table not found: {path}. "
                    "Run ablation 9 prepare before Stage 2."
                )
            self._neighbor_table = NeighborTable.load(path)
        return self._neighbor_table

    def _ids(self, batch) -> list[str]:
        raw = getattr(batch, "material_id", None)
        count = int(batch.num_graphs)
        if raw is None:
            raise RuntimeError(
                "JEPA batches need material_id from TaggedCrystDataset"
            )
        if isinstance(raw, str):
            if count != 1:
                raise RuntimeError(
                    f"one material_id string for a batch of {count} crystals"
                )
            return [raw]
        ids = [str(item) for item in raw]
        if len(ids) != count:
            raise RuntimeError(
                f"material_id length {len(ids)} != batch graphs {count}"
            )
        return ids

    def _query_energy(self, batch) -> torch.Tensor:
        raw = batch.get("energy_total") if hasattr(batch, "get") else None
        if raw is None:
            raw = self._raw_energy_total(batch)
        return raw.reshape(-1).float()

    def _sum_nodes(self, batch) -> torch.Tensor:
        """Sum of the same cached nodes the mean pool uses, ``[B, 384]``."""
        features = batch.get("uma_node_features")
        if features is None:
            raise ValueError("sum pool needs cached uma_node_features")
        x = self.compressor.input_norm(features)
        return scatter(x, batch.batch, dim=0, reduce="sum")

    def _scale_sum(self, raw_sum: torch.Tensor) -> torch.Tensor:
        scale = max(float(self.hparams.absolute_n_max), 1.0)
        return raw_sum / scale

    def _posterior_cat(
        self, mean: torch.Tensor, scaled_sum: torch.Tensor, *, sample: bool
    ):
        pooled = torch.cat([mean, scaled_sum.to(dtype=mean.dtype)], dim=-1)
        mu = self.fc_mu_cat(pooled)
        logvar = self.fc_logvar_cat(pooled)
        z = self.compressor.reparameterize(mu, logvar) if sample else mu
        return z, mu, logvar

    def _posterior(self, pooled: torch.Tensor, *, sample: bool):
        mu = self.compressor.fc_mu(pooled)
        logvar = self.compressor.fc_logvar(pooled)
        if sample:
            z = self.compressor.reparameterize(mu, logvar)
        else:
            z = mu
        return z, mu, logvar

    def _predict_code(
        self, z_neighbor: torch.Tensor, energy_total: torch.Tensor
    ) -> torch.Tensor:
        features = torch.cat(
            [z_neighbor, self.query_energy(energy_total).to(dtype=z_neighbor.dtype)],
            dim=-1,
        )
        return z_neighbor + self.predictor(features)

    def _delta_input(self, z_hat: torch.Tensor, neighbor_n: torch.Tensor) -> torch.Tensor:
        """ΔN head input. Neighbor count is appended only when configured."""
        if not bool(self.hparams.get("count_sees_neighbor_n", False)):
            return z_hat
        scale = max(float(self.hparams.absolute_n_max), 1.0)
        count = neighbor_n.float().view(-1, 1) / scale
        return torch.cat([z_hat, count.to(dtype=z_hat.dtype, device=z_hat.device)], dim=-1)

    def _structure_heads(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Lattice and composition only. The count heads have their own inputs."""
        return {
            "scaled_lattice": self.lattice_head(z),
            "composition_logits": self.composition_head(z),
        }

    def _absolute_n_loss(self, logits: torch.Tensor, true_n: torch.Tensor) -> torch.Tensor:
        """CDVAE categorical CE, or bitwise, on the absolute atom count."""
        n_min = int(self.hparams.absolute_n_min)
        n_max = int(self.hparams.absolute_n_max)
        target = true_n.long().view(-1).clamp(n_min, n_max)
        if str(self.hparams.n_loss) == "categorical":
            return F.cross_entropy(logits, target)
        result = compute_n_loss(
            "bitwise", logits, target, n_min=n_min, n_max=n_max, train=True
        )
        loss = result.loss.mean()
        if bool(self.hparams.normalize_bit_weights):
            n_bits = int(logits.shape[-1])
            loss = loss * n_bits / float(2**n_bits - 1)
        return loss

    def _absolute_n_accuracy(self, logits: torch.Tensor, true_n: torch.Tensor) -> torch.Tensor:
        n_min = int(self.hparams.absolute_n_min)
        n_max = int(self.hparams.absolute_n_max)
        target = true_n.long().view(-1)
        if str(self.hparams.n_loss) == "categorical":
            pred = logits.argmax(dim=-1)
        else:
            pred = bitwise_predict(logits, n_min, n_max)
        return (pred == target).float().mean()

    def _delta_label(
        self, true_n: torch.Tensor, neighbor_n: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = true_n.long().view(-1) - neighbor_n.long().view(-1)
        clipped = raw.clamp(int(self.hparams.delta_min), int(self.hparams.delta_max))
        label = clipped - int(self.hparams.delta_min)
        return raw, clipped, label

    def _predict_delta(self, n_logits: torch.Tensor) -> torch.Tensor:
        if str(self.hparams.n_loss) == "categorical":
            return n_logits.argmax(dim=-1) + int(self.hparams.delta_min)
        code = bitwise_predict(
            n_logits, 0, int(self.hparams.delta_max) - int(self.hparams.delta_min)
        )
        return code + int(self.hparams.delta_min)

    def _delta_loss(self, n_logits: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        if str(self.hparams.n_loss) == "categorical":
            return F.cross_entropy(n_logits, label.long())
        result = compute_n_loss(
            "bitwise",
            n_logits,
            label,
            n_min=0,
            n_max=int(self.hparams.n_max),
            train=True,
        )
        loss = result.loss.mean()
        if bool(self.hparams.normalize_bit_weights):
            n_bits = int(n_logits.shape[-1])
            loss = loss * n_bits / float(2**n_bits - 1)
        return loss

    def _property_losses(self, batch, out) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lattice_loss = F.mse_loss(
            out["scaled_lattice"],
            self._lattice_target(batch, out["scaled_lattice"]),
        )
        per_atom_logits = out["composition_logits"].repeat_interleave(
            batch.num_atoms, dim=0
        )
        target = (batch.atom_types.long() - 1).clamp(0, 99)
        per_atom = F.cross_entropy(per_atom_logits, target, reduction="none")
        composition_loss = scatter(per_atom, batch.batch, reduce="mean").mean()
        return lattice_loss, composition_loss, per_atom_logits

    @staticmethod
    def _kld(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return torch.mean(-0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))

    def _shared_step(self, batch, prefix: str):
        if bool(self.hparams.get("sum_pool", False)):
            return self._shared_step_sum(batch, prefix)
        sample = prefix == "train"
        ids = self._ids(batch)
        neighbor_pool, neighbor_n = self._table().gather(ids)
        neighbor_pool = neighbor_pool.to(device=batch.num_atoms.device, dtype=torch.float32)
        neighbor_n = neighbor_n.to(device=batch.num_atoms.device)
        energy = self._query_energy(batch).to(device=neighbor_pool.device)

        true_pool = self._pool_nodes(batch)
        z_true, mu_true, logvar_true = self._posterior(true_pool, sample=sample)
        z_neighbor, mu_neighbor, logvar_neighbor = self._posterior(
            neighbor_pool, sample=sample
        )
        z_hat = self._predict_code(z_neighbor, energy)
        out = self._structure_heads(z_hat)
        out["n_logits"] = self.n_head(self._delta_input(z_hat, neighbor_n))
        anchor = self._structure_heads(mu_true)

        raw_delta, _, label = self._delta_label(batch.num_atoms, neighbor_n)
        n_loss = self._delta_loss(out["n_logits"], label)
        n_anchor = out["n_logits"].sum() * 0.0
        n_anchor_accuracy = torch.zeros((), device=z_hat.device)
        if self.anchor_n_head is not None:
            anchor_logits = self.anchor_n_head(mu_true)
            out["anchor_n_logits"] = anchor_logits
            n_anchor = self._absolute_n_loss(anchor_logits, batch.num_atoms)
            n_anchor_accuracy = self._absolute_n_accuracy(anchor_logits, batch.num_atoms)
        lattice_loss, composition_loss, per_atom_logits = self._property_losses(batch, out)
        lattice_anchor, composition_anchor, _ = self._property_losses(batch, anchor)
        latent_loss = F.mse_loss(z_hat, mu_true.detach())
        kld_loss = 0.5 * (
            self._kld(mu_neighbor, logvar_neighbor) + self._kld(mu_true, logvar_true)
        )
        beta = self._beta_effective() if prefix == "train" else float(self.hparams.beta)
        loss = (
            self.hparams.cost_composition * (composition_loss + composition_anchor)
            + self.hparams.cost_lattice * (lattice_loss + lattice_anchor)
            + self.hparams.cost_natom * (n_loss + n_anchor)
            + beta * kld_loss
            + float(self.hparams.cost_latent) * latent_loss
        )
        pred_delta = self._predict_delta(out["n_logits"])
        pred_n = neighbor_n + pred_delta
        losses = {
            "loss": loss,
            "n_loss": n_loss,
            "n_anchor_loss": n_anchor,
            "n_anchor_accuracy": n_anchor_accuracy,
            "lattice_loss": lattice_loss,
            "composition_loss": composition_loss,
            "lattice_anchor": lattice_anchor,
            "composition_anchor": composition_anchor,
            "latent_loss": latent_loss,
            "kld_loss": kld_loss,
            "beta": torch.tensor(beta, device=loss.device),
            "n_accuracy": (pred_n == batch.num_atoms.view(-1)).float().mean(),
            "delta_accuracy": (pred_delta == raw_delta).float().mean(),
            "delta_mae": (pred_delta - raw_delta).abs().float().mean(),
            "composition_top1": (
                per_atom_logits.argmax(dim=-1) == (batch.atom_types.long() - 1).clamp(0, 99)
            ).float().mean(),
        }
        watched = (z_hat, mu_true, mu_neighbor, logvar_true, logvar_neighbor, *out.values())
        if not self._step_is_sane(watched, losses):
            self.log(
                f"{prefix}_nonfinite_skipped",
                torch.ones((), device=self.device),
                on_step=False,
                on_epoch=True,
                batch_size=batch.num_graphs,
            )
            return None
        if prefix != "train":
            losses.update(self._diagnostics(batch, out))
        self.log_dict(
            {f"{prefix}_{key}": value for key, value in losses.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch.num_graphs,
        )
        return losses["loss"]

    def _shared_step_sum(self, batch, prefix: str):
        """Aligned code sees mean and sum. Lattice stays on the mean channel."""
        sample = prefix == "train"
        ids = self._ids(batch)
        neighbor_mean, neighbor_n = self._table().gather(ids)
        neighbor_sum = self._table().gather_sum(ids)
        device = batch.num_atoms.device
        neighbor_mean = neighbor_mean.to(device=device, dtype=torch.float32)
        neighbor_sum = self._scale_sum(neighbor_sum.to(device=device, dtype=torch.float32))
        neighbor_n = neighbor_n.to(device=device)
        energy = self._query_energy(batch).to(device=device)

        true_mean = self._pool_nodes(batch)
        true_sum = self._scale_sum(self._sum_nodes(batch))
        mu_mean = self.compressor.fc_mu(true_mean)
        _z_true, mu_true, logvar_true = self._posterior_cat(
            true_mean, true_sum, sample=sample
        )
        z_neighbor, mu_neighbor, logvar_neighbor = self._posterior_cat(
            neighbor_mean, neighbor_sum, sample=sample
        )
        z_hat = self._predict_code(z_neighbor, energy)
        sum_hat = self.sum_readout(z_hat)
        mean_hat = self.mean_readout(z_hat)
        out = self._structure_heads(mean_hat)
        out["n_logits"] = self.n_head(sum_hat - neighbor_sum)
        anchor = self._structure_heads(mu_mean)

        raw_delta, _, label = self._delta_label(batch.num_atoms, neighbor_n)
        n_loss = self._delta_loss(out["n_logits"], label)
        sum_loss = F.mse_loss(sum_hat, true_sum)
        mean_loss = F.mse_loss(mean_hat, mu_mean.detach())
        lattice_loss, composition_loss, per_atom_logits = self._property_losses(batch, out)
        lattice_anchor, composition_anchor, _ = self._property_losses(batch, anchor)
        latent_loss = F.mse_loss(z_hat, mu_true.detach())
        kld_loss = 0.5 * (
            self._kld(mu_neighbor, logvar_neighbor) + self._kld(mu_true, logvar_true)
        )
        beta = self._beta_effective() if prefix == "train" else float(self.hparams.beta)
        loss = (
            self.hparams.cost_composition * (composition_loss + composition_anchor)
            + self.hparams.cost_lattice * (lattice_loss + lattice_anchor)
            + self.hparams.cost_natom * n_loss
            + float(self.hparams.cost_sum) * sum_loss
            + float(self.hparams.cost_latent) * (latent_loss + mean_loss)
            + beta * kld_loss
        )
        pred_delta = self._predict_delta(out["n_logits"])
        pred_n = neighbor_n + pred_delta
        losses = {
            "loss": loss,
            "n_loss": n_loss,
            "sum_loss": sum_loss,
            "mean_loss": mean_loss,
            "lattice_loss": lattice_loss,
            "composition_loss": composition_loss,
            "lattice_anchor": lattice_anchor,
            "composition_anchor": composition_anchor,
            "latent_loss": latent_loss,
            "kld_loss": kld_loss,
            "beta": torch.tensor(beta, device=loss.device),
            "n_accuracy": (pred_n == batch.num_atoms.view(-1)).float().mean(),
            "delta_accuracy": (pred_delta == raw_delta).float().mean(),
            "delta_mae": (pred_delta - raw_delta).abs().float().mean(),
            "composition_top1": (
                per_atom_logits.argmax(dim=-1) == (batch.atom_types.long() - 1).clamp(0, 99)
            ).float().mean(),
        }
        watched = (z_hat, mu_true, mu_mean, sum_hat, mean_hat, *out.values())
        if not self._step_is_sane(watched, losses):
            self.log(
                f"{prefix}_nonfinite_skipped",
                torch.ones((), device=self.device),
                on_step=False,
                on_epoch=True,
                batch_size=batch.num_graphs,
            )
            return None
        if prefix != "train":
            losses.update(self._diagnostics(batch, out))
        self.log_dict(
            {f"{prefix}_{key}": value for key, value in losses.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=batch.num_graphs,
        )
        return losses["loss"]

    def training_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "val")

    def test_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "test")
