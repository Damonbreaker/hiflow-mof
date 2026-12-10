"""Jointly train UMA global heads and CrystalFlow in one Lightning module."""

from __future__ import annotations

from typing import Any

import hydra
import lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_scatter import scatter

from aligned_pipeline.attention_vae import (
    MeanVAECompressor,
    VAEAtomCompressor,
    attention_entropy,
)
from aligned_pipeline.composition import composition_logits_to_atom_types
from aligned_pipeline.lattice_bridge import global_head_lattice_to_flow_source
from cdvae.pl_modules.n_predict import (
    bitwise_predict,
    build_n_head,
    compute_n_loss,
)


def build_mlp(
    in_dim: int,
    hidden_dim: int,
    num_hidden_layers: int,
    out_dim: int,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = in_dim
    for _ in range(num_hidden_layers):
        layers.extend([nn.Linear(current, hidden_dim), nn.ReLU()])
        current = hidden_dim
    layers.append(nn.Linear(current, out_dim))
    return nn.Sequential(*layers)


class JointUMAGlobalFlow(pl.LightningModule):
    """Frozen UMA → global VAE heads → live-source CrystalFlow."""

    def __init__(
        self,
        encoder,
        flow,
        latent_dim: int = 384,
        hidden_dim: int = 384,
        fc_num_layers: int = 1,
        normalize_uma_input: bool = False,
        n_min: int = 1,
        n_max: int = 20,
        n_loss: str = "bitwise",
        cost_natom: float = 1.0,
        cost_lattice: float = 10.0,
        cost_composition: float = 1.0,
        beta: float = 0.01,
        lambda_flow: float = 1.0,
        pool: str = "attention",
        optim=None,
        data=None,
        logging=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["encoder", "flow"])
        self._optim_cfg = optim
        self._data_cfg = data

        self.encoder = hydra.utils.instantiate(
            encoder,
            num_targets=latent_dim,
            _recursive_=False,
        )
        node_feature_dim = int(self.encoder.node_feature_dim)
        pool_mode = str(pool).lower()
        if pool_mode == "mean":
            self.compressor = MeanVAECompressor(
                d_model=node_feature_dim,
                latent_dim=latent_dim,
                normalize_input=normalize_uma_input,
            )
        elif pool_mode == "attention":
            self.compressor = VAEAtomCompressor(
                d_model=node_feature_dim,
                latent_dim=latent_dim,
                normalize_input=normalize_uma_input,
            )
        else:
            raise ValueError(
                f"pool must be 'attention' or 'mean', got {pool!r}"
            )
        self.n_head = build_n_head(
            n_loss,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            n_min=n_min,
            n_max=n_max,
        )
        self.lattice_head = build_mlp(
            latent_dim, hidden_dim, fc_num_layers, 6
        )
        self.composition_head = build_mlp(
            latent_dim, hidden_dim, fc_num_layers, 100
        )
        self.flow = hydra.utils.instantiate(
            flow,
            optim=optim,
            data=data,
            logging=logging,
            _recursive_=False,
        )
        if self.flow.source_mode != "live":
            raise ValueError(
                "Joint model requires CrystalFlow source_mode='live'"
            )
        self.type_bridge = str(self.hparams.get("type_bridge", "none"))
        self.type_source_composition_prob = float(
            self.hparams.get("type_source_composition_prob", 0.5)
        )
        if self.type_bridge not in {
            "none",
            "hard",
            "soft",
            "mix",
            "mix_soft",
            "blend",
        }:
            raise ValueError(
                "type_bridge must be one of 'none', 'hard', 'soft', 'mix', "
                "'mix_soft', or 'blend'; "
                f"got {self.type_bridge!r}"
            )
        if not 0.0 <= self.type_source_composition_prob <= 1.0:
            raise ValueError(
                "type_source_composition_prob must be in [0, 1], got "
                f"{self.type_source_composition_prob}"
            )
        if self.type_bridge != "none" and not getattr(self.flow, "pred_type", False):
            raise ValueError(
                "type_bridge requires flow.decoder.pred_type=true and "
                "flow.cost_type > 0"
            )

        # Assigned by diffcsp.run from the training datamodule.
        self.lattice_scaler = None
        self.scaler = None
        self.scalers = None

    def configure_optimizers(self):
        optimizer = hydra.utils.instantiate(
            self._optim_cfg.optimizer,
            params=(p for p in self.parameters() if p.requires_grad),
            _convert_="partial",
        )
        if not self._optim_cfg.use_lr_scheduler:
            return optimizer
        scheduler = hydra.utils.instantiate(
            self._optim_cfg.lr_scheduler, optimizer=optimizer
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "frequency": 5,
                "monitor": "val_loss",
            },
        }

    def _encode(self, batch):
        cached_features = batch.get("uma_node_features")
        if cached_features is None:
            node_features = self.encoder.encode_nodes(batch)
        else:
            if cached_features.ndim != 2 or cached_features.shape != (
                batch.num_nodes,
                self.compressor.d_model,
            ):
                raise ValueError(
                    "uma_node_features must have shape "
                    f"{(batch.num_nodes, self.compressor.d_model)}, got "
                    f"{tuple(cached_features.shape)}"
                )
            node_features = [
                cached_features[batch.batch == graph_index]
                for graph_index in range(batch.num_graphs)
            ]
        outputs = [self.compressor(nodes) for nodes in node_features]
        z = torch.cat([item[0] for item in outputs], dim=0)
        mu = torch.cat([item[1] for item in outputs], dim=0)
        logvar = torch.cat([item[2] for item in outputs], dim=0)
        entropy = torch.stack(
            [attention_entropy(item[3]) for item in outputs]
        ).mean()
        return z, mu, logvar, entropy

    def _decode_lattice(
        self, scaled_prediction: torch.Tensor, num_atoms: torch.Tensor
    ):
        flow_src = self._flow_lattice_source(scaled_prediction, num_atoms)
        safe_lengths = flow_src.lengths.clamp_min(1e-3)
        safe_angles = flow_src.angles.clamp(30.0, 150.0)
        return flow_src.lengths, flow_src.angles, safe_lengths, safe_angles

    def _flow_lattice_source(
        self, scaled_prediction: torch.Tensor, num_atoms: torch.Tensor
    ):
        """CrystalFlow t=0 lattice from global head (denorm + polar, not random)."""
        if self.lattice_scaler is None:
            raise RuntimeError("lattice_scaler has not been attached")
        return global_head_lattice_to_flow_source(
            scaled_prediction,
            num_atoms,
            self.lattice_scaler,
            lattice_scale_method=self._data_cfg.lattice_scale_method,
            clamp_for_matrix=True,
        )

    def _lattice_target(self, batch, reference: torch.Tensor):
        if batch.get("scaled_lattice") is not None:
            return batch.scaled_lattice.to(
                device=reference.device, dtype=reference.dtype
            )
        target_lengths = batch.lengths
        if self._data_cfg.lattice_scale_method == "scale_length":
            target_lengths = target_lengths / batch.num_atoms.view(
                -1, 1
            ).float().pow(1.0 / 3.0)
        target = torch.cat([target_lengths, batch.angles], dim=-1)
        self.lattice_scaler.match_device(reference)
        return self.lattice_scaler.transform(target)

    def _global_forward(self, batch):
        z, mu, logvar, attn_entropy = self._encode(batch)
        n_logits = self.n_head(z)
        scaled_lattice = self.lattice_head(z)
        composition_logits = self.composition_head(
            z.repeat_interleave(batch.num_atoms, dim=0)
        )
        flow_lattice = self._flow_lattice_source(scaled_lattice, batch.num_atoms)
        source_lattice_mat = flow_lattice.lattice_mat
        source_lattice_polar = flow_lattice.lattice_polar
        return {
            "z": z,
            "mu": mu,
            "logvar": logvar,
            "attn_entropy": attn_entropy,
            "n_logits": n_logits,
            "scaled_lattice": scaled_lattice,
            "lengths": flow_lattice.lengths,
            "angles": flow_lattice.angles,
            "composition_logits": composition_logits,
            "source_lattice_mat": source_lattice_mat,
            "source_lattice_polar": source_lattice_polar,
        }

    def _current_epoch(self) -> int:
        return int(self.trainer.current_epoch) if self._trainer is not None else 0

    @staticmethod
    def _shuffle_types_per_crystal(
        atom_types: torch.Tensor, num_atoms: torch.Tensor
    ) -> torch.Tensor:
        """Shuffle composition-allocated types within each crystal's atom slots."""
        chunks = []
        offset = 0
        for n_tensor in num_atoms:
            n = int(n_tensor.item())
            chunk = atom_types[offset : offset + n]
            chunks.append(chunk[torch.randperm(n, device=chunk.device)])
            offset += n
        return torch.cat(chunks, dim=0)

    def _type_source_features(
        self,
        composition_logits: torch.Tensor,
        num_atoms: torch.Tensor,
        *,
        use_composition: bool,
    ) -> torch.Tensor | None:
        """Build the t=0 DNG type state for random, hard, or soft composition.

        Composition logits used for the *flow type source* are detached so the
        flow type loss cannot backprop into the composition head (same idea as
        paper CDVAE ``pred_composition_probs.detach()`` when corrupting types).
        Composition is still trained by its own CE in ``_losses``.
        """
        if not getattr(self.flow, "pred_type", False):
            return None
        if self.flow.type_encoding is None:
            raise ValueError(
                "Joint type flow requires flow.type_encoding='table' so random "
                "and composition sources share the same feature space"
            )

        # Stop flow-type gradients from entering the composition head.
        composition_logits = composition_logits.detach()

        random_features = self.flow.type_encoding.get_rd_encoded_types(
            int(num_atoms.sum().item()), device=self.device
        )
        # Epoch zero uses the canonical CrystalFlow DNG source exactly: iid
        # Gaussian type features, before global composition predictions mature.
        if self.type_bridge == "none" or not use_composition:
            return random_features

        if self.type_bridge in {"soft", "mix_soft", "blend"}:
            type_ids = torch.arange(
                1, 101, device=self.device, dtype=torch.long
            )
            type_table = self.flow.type_encoding(type_ids)
            # Soft/blend type *source* only (logits already detached): temper +
            # clip logits so table features stay in-distribution. Does not touch
            # composition CE or the KLD/logvar path.
            temperature = float(self.hparams.get("type_soft_temperature", 1.0))
            temperature = max(temperature, 1e-3)
            logit_clip = float(self.hparams.get("type_soft_logit_clip", 0.0))
            soft_logits = composition_logits
            if logit_clip > 0.0:
                soft_logits = soft_logits.clamp(-logit_clip, logit_clip)
            composition_features = (
                F.softmax(soft_logits / temperature, dim=-1) @ type_table
            )
            if not torch.isfinite(composition_features).all():
                composition_features = torch.nan_to_num(
                    composition_features, nan=0.0, posinf=0.0, neginf=0.0
                )
        else:
            composition_types = composition_logits_to_atom_types(
                composition_logits, num_atoms
            )
            composition_types = self._shuffle_types_per_crystal(
                composition_types, num_atoms
            )
            composition_features = self.flow.type_encoding(composition_types)

        if self.type_bridge in {"hard", "soft"}:
            return composition_features

        if self.type_bridge == "blend":
            # Blend every slot in the continuous DNG feature space.  This
            # retains composition uncertainty instead of prematurely decoding
            # it to integer atom types.
            alpha = self.type_source_composition_prob
            return alpha * composition_features + (1.0 - alpha) * random_features

        # Each atom slot independently receives either a composition-derived
        # feature (hard for ``mix``, soft for ``mix_soft``) or Gaussian noise.
        use_comp = torch.rand(
            (random_features.shape[0], 1), device=self.device
        ) < self.type_source_composition_prob
        return torch.where(use_comp, composition_features, random_features)

    def forward(self, batch):
        global_out = self._global_forward(batch)
        self.flow._joint_current_epoch = self._current_epoch()
        type_source_features = self._type_source_features(
            global_out["composition_logits"],
            batch.num_atoms,
            use_composition=self._current_epoch() > 0,
        )
        type_source_kwargs = (
            {"source_atom_type_features": type_source_features}
            if type_source_features is not None
            else {}
        )
        # Detach live lattice sources so flow lattice loss cannot corrupt the
        # global lattice head (same CDVAE-style pattern as composition detach).
        # Lattice head is still trained by its own MSE in ``_losses``.
        flow_out = self.flow(
            batch,
            source_lattice_mat=global_out["source_lattice_mat"].detach(),
            source_lattice_polar=global_out["source_lattice_polar"].detach(),
            source_cemb=global_out["z"],
            **type_source_kwargs,
        )
        return {**global_out, "flow": flow_out}

    def _losses(self, batch, outputs):
        n_result = compute_n_loss(
            self.hparams.n_loss,
            outputs["n_logits"],
            batch.num_atoms,
            n_min=self.hparams.n_min,
            n_max=self.hparams.n_max,
            train=self.training,
        )
        n_loss = n_result.loss.mean()
        lattice_loss = F.mse_loss(
            outputs["scaled_lattice"],
            self._lattice_target(batch, outputs["scaled_lattice"]),
        )
        # ODAC can include Z up to Np(93); head is 100-way. Clamp so a bad
        # atom_types entry cannot CUDA-assert inside cross_entropy.
        comp_target = (batch.atom_types.long() - 1).clamp(0, 99)
        per_atom_composition = F.cross_entropy(
            outputs["composition_logits"],
            comp_target,
            reduction="none",
        )
        composition_loss = scatter(
            per_atom_composition, batch.batch, reduce="mean"
        ).mean()
        kld_loss = torch.mean(
            -0.5
            * torch.sum(
                1
                + outputs["logvar"]
                - outputs["mu"].pow(2)
                - outputs["logvar"].exp(),
                dim=1,
            )
        )
        global_loss = (
            self.hparams.cost_natom * n_loss
            + self.hparams.cost_lattice * lattice_loss
            + self.hparams.cost_composition * composition_loss
            + self.hparams.beta * kld_loss
        )
        flow_out = outputs["flow"]
        flow_loss = flow_out["loss"]
        total = global_loss + self.hparams.lambda_flow * flow_loss
        return {
            "loss": total,
            "global_loss": global_loss,
            "flow_loss": flow_loss,
            "n_loss": n_loss,
            "lattice_loss": lattice_loss,
            "composition_loss": composition_loss,
            "kld_loss": kld_loss,
            "attn_entropy": outputs["attn_entropy"],
            "flow_lattice_loss": flow_out["loss_lattice"],
            "flow_coord_loss": flow_out["loss_coord"],
            "flow_type_loss": flow_out["loss_type"],
            "flow_type_accuracy": flow_out.get(
                "type_accuracy", flow_out["loss_type"].new_zeros(())
            ),
            "n_accuracy": (
                n_result.n_pred == batch.num_atoms
            ).float().mean(),
        }

    def _tensors_finite(self, *tensors: torch.Tensor) -> bool:
        for tensor in tensors:
            if tensor is None or not torch.is_tensor(tensor):
                continue
            if not torch.isfinite(tensor).all():
                return False
        return True

    def _step_is_sane(self, outputs: dict, losses: dict) -> bool:
        """Reject steps that would poison weights; do not clamp logvar/KLD."""
        if not self._tensors_finite(
            outputs.get("z"),
            outputs.get("mu"),
            outputs.get("logvar"),
            outputs.get("composition_logits"),
            outputs.get("scaled_lattice"),
            outputs.get("source_lattice_mat"),
            outputs.get("source_lattice_polar"),
        ):
            return False
        for value in losses.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                return False
        # Finite-but-exploding losses usually precede irreversible NaNs.
        max_loss = float(self.hparams.get("max_sane_loss", 1.0e3))
        loss = losses["loss"]
        if torch.is_tensor(loss) and float(loss.detach()) > max_loss:
            return False
        return True

    def _shared_step(self, batch, prefix: str):
        outputs = self(batch)
        losses = self._losses(batch, outputs)
        if not self._step_is_sane(outputs, losses):
            # Do not log non-finite values into epoch aggregates (that made
            # wandb/epoch metrics look dead even when only one batch blew up).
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
        loss = self._shared_step(batch, "train")
        # Skip non-finite / exploding steps without clamping logvar or KLD.
        if loss is None:
            self.log(
                "train_nonfinite_skipped",
                torch.ones((), device=self.device),
                on_step=True,
                on_epoch=True,
                batch_size=batch.num_graphs,
            )
            return None
        return loss

    def validation_step(self, batch: Any, batch_idx: int):
        loss = self._shared_step(batch, "val")
        if loss is None:
            self.log(
                "val_nonfinite_skipped",
                torch.ones((), device=self.device),
                on_step=False,
                on_epoch=True,
                batch_size=batch.num_graphs,
            )
            return None
        return loss

    def on_before_optimizer_step(self, optimizer):
        # Finite loss can still yield NaN/Inf grads; drop the update instead of
        # poisoning Adam state / weights.
        bad = False
        for param in self.parameters():
            grad = param.grad
            if grad is not None and not torch.isfinite(grad).all():
                bad = True
                break
        if bad:
            optimizer.zero_grad(set_to_none=True)
            self.log(
                "train_nonfinite_grad_skipped",
                torch.ones((), device=self.device),
                on_step=True,
                on_epoch=True,
            )

    def test_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "test")

    @torch.no_grad()
    def reconstruct(self, batch, ode_steps: int = 100):
        """Reconstruct from an encoded test crystal using predicted global heads.

        The input crystal is used only to obtain ``z``. Atom count, lattice,
        composition/type source, coordinates, and final atom types are decoded
        from that latent, matching CDVAE's unconstrained reconstruction mode.
        """
        if ode_steps < 1:
            raise ValueError("ode_steps must be positive")

        z, _, _, _ = self._encode(batch)
        n_logits = self.n_head(z)
        num_atoms = bitwise_predict(
            n_logits, self.hparams.n_min, self.hparams.n_max
        )
        scaled_lattice = self.lattice_head(z)
        flow_lattice = self._flow_lattice_source(scaled_lattice, num_atoms)
        composition_logits = self.composition_head(
            z.repeat_interleave(num_atoms, dim=0)
        )
        source_atom_types = composition_logits_to_atom_types(
            composition_logits, num_atoms
        )

        offset = 0
        data_list = []
        for n_tensor in num_atoms:
            n = int(n_tensor.item())
            data_list.append(
                Data(
                    atom_types=source_atom_types[offset : offset + n],
                    num_atoms=torch.tensor([n]),
                    num_nodes=n,
                )
            )
            offset += n
        sample_batch = Batch.from_data_list(data_list).to(self.device)
        lattice_rep = (
            flow_lattice.lattice_polar
            if self.flow.lattice_polar
            else flow_lattice.lattice_mat
        )
        type_source_features = self._type_source_features(
            composition_logits, num_atoms, use_composition=True
        )
        type_source_kwargs = (
            {"init_atom_type_features": type_source_features}
            if type_source_features is not None
            else {}
        )
        final, trajectory = self.flow.sample(
            sample_batch,
            N=ode_steps,
            init_lattice_rep=lattice_rep,
            source_cemb=z,
            **type_source_kwargs,
        )
        source = {
            "num_atoms": num_atoms,
            "lattices": flow_lattice.lattice_mat,
            "atom_types": source_atom_types,
            "composition_logits": composition_logits,
        }
        return final, trajectory, source

    @torch.no_grad()
    def sample(self, num_samples: int, ode_steps: int = 100):
        """Generate de-novo crystals from predicted N, composition, and lattice.

        Inference path:
          composition logits [N,100] → softmax → largest-remainder counts →
          atom_types [N] on the batch → CSPNet fixed composition (same format
          as training ``batch.atom_types``).
        """
        if num_samples < 1 or ode_steps < 1:
            raise ValueError("num_samples and ode_steps must be positive")
        z = torch.randn(
            num_samples, self.hparams.latent_dim, device=self.device
        )
        n_logits = self.n_head(z)
        num_atoms = bitwise_predict(
            n_logits, self.hparams.n_min, self.hparams.n_max
        )
        scaled_lattice = self.lattice_head(z)
        flow_lattice = self._flow_lattice_source(scaled_lattice, num_atoms)
        composition_logits = self.composition_head(
            z.repeat_interleave(num_atoms, dim=0)
        )
        atom_types = composition_logits_to_atom_types(
            composition_logits, num_atoms
        )
        lattice_mat = flow_lattice.lattice_mat
        lattice_rep = (
            flow_lattice.lattice_polar
            if self.flow.lattice_polar
            else lattice_mat
        )
        offset = 0
        data_list = []
        for n in num_atoms:
            n_int = int(n.item())
            data_list.append(
                Data(
                    atom_types=atom_types[offset : offset + n_int],
                    num_atoms=torch.tensor([n_int]),
                    num_nodes=n_int,
                )
            )
            offset += n_int
        batch = Batch.from_data_list(data_list).to(self.device)
        type_source_features = self._type_source_features(
            composition_logits,
            num_atoms,
            use_composition=True,
        )
        type_source_kwargs = (
            {"init_atom_type_features": type_source_features}
            if type_source_features is not None
            else {}
        )
        final, trajectory = self.flow.sample(
            batch,
            N=ode_steps,
            init_lattice_rep=lattice_rep,
            source_cemb=z,
            **type_source_kwargs,
        )
        source = {
            "num_atoms": num_atoms,
            "lattices": lattice_mat,
            "atom_types": atom_types,
            "composition_logits": composition_logits,
        }
        return final, trajectory, source
