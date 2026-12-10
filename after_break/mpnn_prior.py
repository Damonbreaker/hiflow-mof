"""Ablation 7 and the four objectives with a trainable MPNN encoder.

The heads, the energy features, and the objective losses stay as they are.
The 384-d node features come from MACE, UMA-S, eSCN, or EquiformerV2, and
those weights train. The neighbor index is still the ablation-12 cross-MOF
table. The neighbor crystal is read from train.pt and encoded by the same
MPNN.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch_geometric.data import Batch, Data
from torch_scatter import scatter

from after_break.jepa_prior import NeighborTable
from after_break.mpnn_prior_optim import encoder_param_groups
from after_break.seq_prior import UMAGlobalPrior
from after_break.split_objectives import SplitObjectivePrior, _load_geometry
from after_break.trainable_mpnn import TrainableCrystalEncoder


class TrainableMPNNPrior(UMAGlobalPrior):
    """Ablation 7 Stage 2. Composition and lattice on a trainable code."""

    def __init__(
        self,
        encoder_kind: str = "mace",
        encoder_checkpoint: str = "",
        encoder_lr: float = 1e-5,
        uma_task: str = "odac",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.hparams.encoder_kind = str(encoder_kind)
        self.hparams.encoder_checkpoint = str(encoder_checkpoint)
        self.hparams.encoder_lr = float(encoder_lr)
        self.crystal_encoder = TrainableCrystalEncoder(
            str(encoder_kind),
            out_dim=int(self.hparams.latent_dim),
            checkpoint=str(encoder_checkpoint),
            uma_task=str(uma_task),
        )

    def setup(self, stage: str | None = None) -> None:
        del stage
        self.crystal_encoder.materialize(next(self.parameters()).device)

    def _pool_nodes(self, batch) -> torch.Tensor:
        """Live MPNN nodes → mean or trainable attention pool (same as Stage 1)."""
        nodes = self.compressor.input_norm(self.crystal_encoder.node_features(batch))
        if self.node_pool is None:
            return scatter(nodes, batch.batch, dim=0, reduce="mean")
        return self.node_pool(nodes, batch.batch)

    def ensure_attention_pool(self) -> None:
        """Swap mean pool for ``AttentionNodePool`` (identity init ≈ mean)."""
        from after_break.seq_prior import AttentionNodePool

        d_model = int(self.hparams.node_feature_dim)
        if self.node_pool is None:
            self.node_pool = AttentionNodePool(d_model)
        self.hparams.pool = "attn"

    def configure_optimizers(self):
        return encoder_param_groups(self)


class TrainableObjectivePrior(SplitObjectivePrior):
    """One objective. True crystal and cross-MOF neighbor share the MPNN."""

    def __init__(
        self,
        encoder_kind: str = "mace",
        encoder_checkpoint: str = "",
        encoder_lr: float = 1e-5,
        uma_task: str = "odac",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.hparams.encoder_kind = str(encoder_kind)
        self.hparams.encoder_checkpoint = str(encoder_checkpoint)
        self.hparams.encoder_lr = float(encoder_lr)
        self.crystal_encoder = TrainableCrystalEncoder(
            str(encoder_kind),
            out_dim=int(self.hparams.latent_dim),
            checkpoint=str(encoder_checkpoint),
            uma_task=str(uma_task),
        )

    def setup(self, stage: str | None = None) -> None:
        del stage
        table_path = str(self.hparams.neighbor_table_path)
        if self._table is None:
            if not table_path or not Path(table_path).is_file():
                raise FileNotFoundError(f"neighbor table not found: {table_path}")
            self._table = NeighborTable.load(table_path)
        crystal_path = str(self.hparams.train_crystal_path)
        if self._geom is None:
            if not crystal_path or not Path(crystal_path).is_file():
                raise FileNotFoundError(f"train crystals not found: {crystal_path}")
            self._geom = _load_geometry(crystal_path)
            self._geom_index = {
                str(material_id): row
                for row, material_id in enumerate(self._geom["ids"])
            }
        self.crystal_encoder.materialize(next(self.parameters()).device)

    def _shared_step(self, batch, prefix: str):
        batch.uma_node_features = self.crystal_encoder.node_features(batch)
        return super()._shared_step(batch, prefix)

    def _neighbor_code(self, ids: list[str], device, *, sample: bool):
        neighbor = self._neighbor_batch(ids).to(device)
        nodes = self.crystal_encoder.node_features(neighbor)
        code = self._encode_nodes(nodes, neighbor.batch.long(), sample=sample)
        return code, neighbor.num_atoms.to(device)

    def _neighbor_batch(self, ids: list[str]) -> Batch:
        assert self._table is not None and self._geom is not None
        rows = self._neighbor_rows(ids)
        geom = self._geom
        crystals = []
        for row in rows.tolist():
            start = int(geom["offsets"][row])
            stop = int(geom["offsets"][row + 1])
            count = stop - start
            crystals.append(
                Data(
                    atom_types=geom["atomic_numbers"][start:stop],
                    frac_coords=geom["frac_coords"][start:stop],
                    lengths=geom["lengths"][row].view(1, 3),
                    angles=geom["angles"][row].view(1, 3),
                    num_atoms=torch.tensor([count]),
                    num_nodes=count,
                )
            )
        return Batch.from_data_list(crystals)

    def configure_optimizers(self):
        return encoder_param_groups(self)
