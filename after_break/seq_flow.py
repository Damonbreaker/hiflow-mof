"""Part B of the sequential pipeline: Part A prior → UMA-decoder flow.

Default (ablation 7 Stage 3): Part A is frozen, eval mode, no grad.
With ``joint_prior=true`` (ablation_7_joint): Part A stays trainable and the
step loss is ``L_flow + prior_loss_weight * L_stage2`` (composition, lattice,
KL, optional N), CDVAE-style. Neighbor-start geometry still uses a no-grad
decode; gradients into the prior come from Stage 2 heads and from ``z`` in
``cemb``.

Per training batch:
  cached UMA → z = mu + sigma*eps
  z + true N → lattice source, hard composition types (slot-aligned to target)
  property-cloud or min-distance fractional coordinates
CrystalFlow CFM interpolates source → target; the live UMA decoder predicts
type / coord / lattice velocities. ``uma_trainable_blocks`` / REPA unchanged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import hydra
import lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

from after_break.checkpoints import load_prior_run
from after_break.coord_init import min_distance_frac_coords
from after_break.type_align import align_types_to_target

UMA_TRAINABLE_TAG = "uma_trainable"


def repa_alignment_loss(
    student: torch.Tensor,
    teacher: torch.Tensor,
    atom_types: torch.Tensor,
    objective: str = "ea_nce",
    temperature: float = 0.1,
) -> torch.Tensor:
    """CrystalREPA loss between projected student and teacher atom features.

    ``ea_nce``: symmetric InfoNCE over all atoms in the batch where same-element
    off-diagonal pairs are dropped from the negatives. ``cosine``: 1 - cos.
    """
    s = F.normalize(student.float(), dim=-1)
    t = F.normalize(teacher.float(), dim=-1)
    if objective == "cosine":
        return (1.0 - (s * t).sum(dim=-1)).mean()
    logits = s @ t.T / float(temperature)
    same = atom_types[:, None] == atom_types[None, :]
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    target = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


class UMASequentialFlow(pl.LightningModule):
    """CrystalFlow DNG flow conditioned on a frozen ``UMAGlobalPrior``."""

    def __init__(
        self,
        flow,
        prior_run_dir: str,
        coord_init: str = "min_distance",
        coord_min_distance: float = 1.0,
        property_cloud_path: str = "",
        property_neighbors: int = 5,
        neighbor_weight: float = 0.6,
        property_sample: str = "nearest",
        property_pool_size: int = 50,
        property_pool_include_self: bool = False,
        max_sane_loss: float = 1.0e3,
        uma_lr: float = 1.0e-5,
        uma_freeze_epochs: int = 0,
        repa_weight: float = 0.0,
        repa_objective: str = "ea_nce",
        repa_temperature: float = 0.1,
        repa_hidden_dim: int = 512,
        joint_prior: bool = False,
        prior_loss_weight: float = 1.0,
        prior_lr: float = 1.0e-4,
        prior_encoder_lr: float | None = None,
        prior_pool: str = "keep",
        joint_train_n_head: bool = False,
        cond_dropout: float = 0.0,
        property_exclude: str = "none",
        retrieval_mode: str = "energy",
        property_n_tol: int = 0,
        require_same_topo: bool = False,
        scheduler_monitor: str = "val_loss",
        scheduler_frequency: int = 5,
        optim=None,
        data=None,
        logging=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["flow"])
        self._optim_cfg = optim
        self._data_cfg = data
        if coord_init not in {"min_distance", "uniform", "property_cloud"}:
            raise ValueError(
                "coord_init must be 'min_distance', 'uniform', or "
                f"'property_cloud', got {coord_init!r}"
            )
        if not 0.0 <= float(neighbor_weight) <= 1.0:
            raise ValueError(
                f"neighbor_weight must be in [0, 1], got {neighbor_weight}"
            )
        if int(property_neighbors) < 1:
            raise ValueError("property_neighbors must be positive")
        if str(property_sample) not in {"nearest", "pool_random"}:
            raise ValueError(
                "property_sample must be 'nearest' or 'pool_random', "
                f"got {property_sample!r}"
            )
        if int(property_pool_size) < 1:
            raise ValueError("property_pool_size must be positive")
        if str(property_exclude) not in {"none", "mof", "parent"}:
            raise ValueError(
                f"property_exclude must be none|mof|parent, got {property_exclude!r}"
            )
        if str(retrieval_mode) not in {"energy", "recipe"}:
            raise ValueError(
                f"retrieval_mode must be energy|recipe, got {retrieval_mode!r}"
            )
        if int(property_n_tol) < 0:
            raise ValueError(f"property_n_tol must be >= 0, got {property_n_tol}")
        if not 0.0 <= float(cond_dropout) < 1.0:
            raise ValueError(f"cond_dropout must be in [0, 1), got {cond_dropout}")
        if float(prior_loss_weight) < 0.0:
            raise ValueError(f"prior_loss_weight must be >= 0, got {prior_loss_weight}")
        self._property_cloud = None
        if repa_objective not in {"ea_nce", "cosine"}:
            raise ValueError(
                f"repa_objective must be 'ea_nce' or 'cosine', got {repa_objective!r}"
            )

        prior, _, prior_ckpt = load_prior_run(prior_run_dir, torch.device("cpu"))
        hydra.utils.log.info(f"Part A prior checkpoint: {prior_ckpt}")
        pool_mode = str(prior_pool or "keep")
        if pool_mode not in {"keep", "mean", "attn"}:
            raise ValueError(
                f"prior_pool must be 'keep', 'mean', or 'attn', got {pool_mode!r}"
            )
        if pool_mode == "attn" and hasattr(prior, "ensure_attention_pool"):
            prior.ensure_attention_pool()
            hydra.utils.log.info("joint_prior: prior_pool=attn (trainable AttentionNodePool)")
        elif pool_mode == "mean":
            prior.node_pool = None
            prior.hparams.pool = "mean"
        if hasattr(prior, "crystal_encoder"):
            # Live MPNN prior: materialize weights so joint grads reach the encoder.
            device = next(prior.parameters()).device
            prior.crystal_encoder.materialize(device)
        if bool(joint_prior):
            for param in prior.parameters():
                param.requires_grad_(True)
            freeze_n = bool(prior.hparams.get("freeze_n_head", False)) and not bool(
                joint_train_n_head
            )
            if freeze_n:
                for param in prior.n_head.parameters():
                    param.requires_grad_(False)
                hydra.utils.log.info("joint_prior: N head stays frozen")
            elif bool(joint_train_n_head):
                hydra.utils.log.info("joint_prior: N head trainable (joint_train_n_head)")
            self.prior = prior
            enc_lr = prior_encoder_lr
            if enc_lr is None and hasattr(prior, "hparams"):
                enc_lr = getattr(prior.hparams, "encoder_lr", None)
            hydra.utils.log.info(
                f"joint_prior: Stage 2 trainable, "
                f"prior_loss_weight={prior_loss_weight}, prior_lr={prior_lr}, "
                f"prior_encoder_lr={enc_lr}, prior_pool={pool_mode}, "
                f"prior_class={prior.__class__.__name__}"
            )
        else:
            for param in prior.parameters():
                param.requires_grad_(False)
            self.prior = prior.eval()

        self.flow = hydra.utils.instantiate(
            flow,
            optim=optim,
            data=data,
            logging=logging,
            _recursive_=False,
        )
        if self.flow.source_mode != "live":
            raise ValueError("Part B requires CrystalFlow source_mode='live'")
        if not getattr(self.flow, "pred_type", False) or self.flow.type_encoding is None:
            raise ValueError(
                "Part B requires flow.decoder.pred_type=true and "
                "flow.type_encoding='table'"
            )
        latent_dim = int(self.prior.hparams.latent_dim)
        extra = 0
        cond = getattr(self.prior, "energy_cond", None)
        if cond is not None:
            extra = int(cond.out_dim)
        expected = latent_dim + extra
        if int(self.flow.latent_cemb_dim or 0) != expected:
            raise ValueError(
                f"flow.latent_cemb_dim must be {expected} "
                f"(latent {latent_dim} + energy embedding {extra})"
            )

        self.repa_head = None
        if float(repa_weight) > 0:
            if not hasattr(self.flow.decoder, "last_node_features"):
                raise ValueError(
                    "repa_weight > 0 needs a decoder exposing last_node_features "
                    "(after_break.uma_finetune.FineTunableUMAVelocityDecoder)"
                )
            node_dim = int(self.flow.decoder.node_dim)
            self.repa_head = nn.Sequential(
                nn.Linear(node_dim, int(repa_hidden_dim)),
                nn.SiLU(),
                nn.Linear(int(repa_hidden_dim), node_dim),
            )
        num_uma = sum(
            p.numel() for n, p in self.named_parameters()
            if UMA_TRAINABLE_TAG in n and p.requires_grad
        )
        if num_uma:
            hydra.utils.log.info(
                f"Fine-tuning {num_uma:,} UMA parameters at lr={uma_lr} "
                f"(frozen for the first {uma_freeze_epochs} epochs)"
            )

        # Assigned by diffcsp.run from the training datamodule (unused here;
        # the prior carries its own lattice scaler).
        self.lattice_scaler = None
        self.scaler = None
        self.scalers = None

    def train(self, mode: bool = True):
        super().train(mode)
        if bool(self.hparams.get("joint_prior", False)):
            self.prior.train(mode)
        else:
            self.prior.eval()
        return self

    def on_fit_start(self):
        # TaggedCrystDataset supplies energy_total; scaler is a fallback.
        if self.scaler is not None and getattr(self.prior, "scaler", None) is None:
            self.prior.scaler = self.scaler
        if self.lattice_scaler is not None and self.prior.lattice_scaler is None:
            self.prior.lattice_scaler = self.lattice_scaler
        if hasattr(self.prior, "crystal_encoder"):
            self.prior.crystal_encoder.materialize(self.device)
            if bool(self.hparams.get("joint_prior", False)):
                for param in self.prior.crystal_encoder.parameters():
                    param.requires_grad_(True)
                hydra.utils.log.info(
                    "joint_prior: crystal_encoder on "
                    f"{self.device} with grads enabled"
                )

    def on_train_epoch_start(self):
        decoder = self.flow.decoder
        if hasattr(decoder, "uma_grad_enabled"):
            enabled = self.current_epoch >= int(self.hparams.uma_freeze_epochs)
            if decoder.uma_grad_enabled != enabled or self.current_epoch == 0:
                hydra.utils.log.info(
                    f"epoch {self.current_epoch}: UMA fine-tuning "
                    f"{'on' if enabled else 'off (warm-up)'}"
                )
            decoder.uma_grad_enabled = enabled

    def configure_optimizers(self):
        prior_encoder_params, prior_params, uma_params, other_params = [], [], [], []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("prior.crystal_encoder"):
                prior_encoder_params.append(param)
            elif name.startswith("prior."):
                prior_params.append(param)
            elif UMA_TRAINABLE_TAG in name:
                uma_params.append(param)
            else:
                other_params.append(param)
        param_groups = []
        if other_params:
            param_groups.append({"params": other_params})
        if prior_encoder_params:
            enc_lr = self.hparams.get("prior_encoder_lr", None)
            if enc_lr is None:
                enc_lr = getattr(self.prior.hparams, "encoder_lr", None)
            if enc_lr is None:
                enc_lr = self.hparams.prior_lr
            param_groups.append(
                {"params": prior_encoder_params, "lr": float(enc_lr)}
            )
        if prior_params:
            param_groups.append(
                {"params": prior_params, "lr": float(self.hparams.prior_lr)}
            )
        if uma_params:
            param_groups.append({"params": uma_params, "lr": float(self.hparams.uma_lr)})
        if not param_groups:
            raise RuntimeError("no trainable parameters")
        optimizer = hydra.utils.instantiate(
            self._optim_cfg.optimizer,
            params=param_groups,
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
                # Defaults reproduce every earlier run. Note ReduceLROnPlateau
                # patience counts scheduler steps, so with frequency 5 and
                # patience 30 the learning rate only drops after ~150 epochs
                # without improvement, i.e. effectively never before early stopping.
                "frequency": int(self.hparams.get("scheduler_frequency", 5)),
                "monitor": str(self.hparams.get("scheduler_monitor", "val_loss")),
            },
        }

    def _initial_coords(self, lattice_mat: torch.Tensor, num_atoms: torch.Tensor):
        if self.hparams.coord_init == "uniform":
            return torch.rand(int(num_atoms.sum().item()), 3, device=self.device)
        return min_distance_frac_coords(
            lattice_mat,
            num_atoms,
            d_min=float(self.hparams.coord_min_distance),
        )

    def _cloud(self):
        if self._property_cloud is None:
            path = str(self.hparams.property_cloud_path)
            if not path:
                raise RuntimeError(
                    "coord_init=property_cloud requires model.property_cloud_path"
                )
            from after_break.property_cloud import PropertyCloud

            self._property_cloud = PropertyCloud.load(path)
        return self._property_cloud

    def _id_list(self, batch) -> list[str]:
        raw = getattr(batch, "material_id", None)
        n = int(batch.num_graphs)
        if raw is None:
            raise RuntimeError(
                "property_cloud batches need material_id from TaggedCrystDataset"
            )
        if isinstance(raw, str):
            return [raw] * n
        return [str(item) for item in raw]

    def _lookup_recipe(self, cloud, material_id: str) -> dict[str, str] | None:
        idx = getattr(cloud, "_by_id", {}).get(str(material_id))
        if idx is None or not cloud.has_recipe:
            return None
        return cloud.recipe_of(idx)

    def _cloud_neighbors_for_item(
        self, cloud, batch, i: int, n: int, energy: float, material_id: str, exclude
    ) -> list[int]:
        """Energy- or recipe-matched neighbours (same-N for training sources)."""
        k = int(self.hparams.property_neighbors)
        mode = str(self.hparams.get("retrieval_mode", "energy"))
        sample_mode = str(self.hparams.get("property_sample", "nearest"))
        pool_size = int(self.hparams.get("property_pool_size", 50))
        n_tol = int(self.hparams.get("property_n_tol", 0))
        if mode == "recipe":
            recipe = self._lookup_recipe(cloud, material_id)
            if recipe is None:
                # Fall back to energy if this crystal lacks a recipe row.
                return cloud.nearest(
                    energy, k, num_atoms=n, exclude_id=exclude,
                    **self._exclude_kwargs(batch, i),
                )
            return cloud.nearest_recipe(
                recipe["topology"], recipe["metal_key"], recipe["linker_set"],
                k,
                energy=energy,
                num_atoms=n,
                n_tol=n_tol,
                exclude_id=exclude,
                **self._exclude_kwargs(batch, i),
            )
        if sample_mode == "pool_random":
            return cloud.sample_from_pool(
                energy,
                n_draw=max(k, 1),
                pool_size=max(pool_size, k),
                num_atoms=n,
                exclude_id=exclude,
            )
        return cloud.nearest(
            energy, k, num_atoms=n, exclude_id=exclude,
            **self._exclude_kwargs(batch, i),
        )

    @torch.no_grad()
    def _property_cloud_sources(self, batch, z, predicted) -> dict[str, Any]:
        """Start from a same-N train crystal (energy- or recipe-matched).

        The flow still targets this batch crystal, so the neighbor must have
        the same atom count (``property_n_tol`` may widen recipe search, but
        sources still require exact ``N`` match for the ODE). Coordinates are
        copied from that neighbor. Types and lattice parameters are
        ``neighbor_weight`` of the neighbor and the rest the Stage 2
        prediction. Validation uses the closest neighbor; training draws one
        of the k closest.
        """
        from after_break.property_cloud import blend_start

        cloud = self._cloud()
        if not hasattr(batch, "energy_total"):
            raise RuntimeError(
                "property_cloud batches need energy_total from TaggedCrystDataset"
            )
        k = int(self.hparams.property_neighbors)
        weight = float(self.hparams.neighbor_weight)
        include_self = bool(self.hparams.get("property_pool_include_self", False))
        pred_types = predicted["atom_types"]
        pred_lattice = predicted["lattice"]
        energies = batch.energy_total.detach().view(-1)
        ids = self._id_list(batch)
        device = pred_types.device

        frac_rows, type_rows, feat_rows = [], [], []
        mat_rows, polar_rows = [], []
        used = []
        gaps = []
        offset = 0
        for i, n_tensor in enumerate(batch.num_atoms):
            n = int(n_tensor.item())
            pred_slice = pred_types[offset : offset + n]
            counts = torch.tensor([n], device=device, dtype=torch.long)
            exclude = None if include_self else ids[i]
            neighbors = self._cloud_neighbors_for_item(
                cloud, batch, i, n, float(energies[i]), ids[i], exclude
            )
            # Training sources must keep exact N (flow state dim).
            neighbors = [
                j for j in neighbors if int(cloud.num_atoms[j]) == n
            ][:k]
            choice = (
                0
                if not self.training
                else (
                    int(torch.randint(len(neighbors), (1,)).item())
                    if neighbors
                    else None
                )
            )
            if neighbors and choice is not None:
                geo = cloud.geometry(neighbors[choice])
                blended = blend_start(
                    self.flow,
                    pred_slice,
                    pred_lattice.lengths[i],
                    pred_lattice.angles[i],
                    geo["atom_types"],
                    geo["lengths"],
                    geo["angles"],
                    geo["frac_coords"],
                    weight,
                )
                used.append(1.0)
                gaps.append(abs(float(geo["energy_total"]) - float(energies[i])))
            else:
                aligned = align_types_to_target(
                    pred_slice, batch.atom_types[offset : offset + n], counts
                )
                lattice_mat = pred_lattice.lattice_mat[i]
                blended = {
                    "atom_types": aligned,
                    "type_features": self.flow.type_encoding(aligned).float(),
                    "frac_coords": self._initial_coords(
                        lattice_mat.unsqueeze(0), counts
                    ),
                    "lattice_mat": lattice_mat,
                    "lattice_polar": pred_lattice.lattice_polar[i],
                }
                used.append(0.0)
                gaps.append(0.0)
            frac_rows.append(blended["frac_coords"])
            type_rows.append(blended["atom_types"])
            feat_rows.append(blended["type_features"])
            mat_rows.append(blended["lattice_mat"])
            polar_rows.append(blended["lattice_polar"])
            offset += n
        hit = torch.tensor(used, device=device, dtype=torch.float32)
        gap = torch.tensor(gaps, device=device, dtype=torch.float32)
        return {
            "z": z,
            "atom_types": torch.cat(type_rows, dim=0),
            "type_features": torch.cat(feat_rows, dim=0),
            "lattice_mat": torch.stack(mat_rows, dim=0),
            "lattice_polar": torch.stack(polar_rows, dim=0),
            "frac_coords": torch.cat(frac_rows, dim=0),
            "cloud_neighbor_used": hit.mean(),
            "cloud_energy_gap": gap.mean(),
        }

    def _exclude_kwargs(self, batch, i: int) -> dict[str, Any]:
        """Keep the target's own MOF (or whole parent family) out of its start pool.

        ``property_exclude`` none: Ablation 7 behaviour (only the frame itself).
        """
        mode = str(self.hparams.get("property_exclude", "none"))
        if mode == "none":
            return {}
        names = getattr(batch, "mof_name", None)
        if names is None:
            raise RuntimeError(
                "property_exclude needs batch.mof_name (TaggedCrystDataset with a "
                "mof_name CSV column)"
            )
        name = names[i] if isinstance(names, (list, tuple)) else str(names)
        if mode == "parent":
            from after_break.families import parent_id

            return {"exclude_group": name, "group_fn": parent_id}
        return {"exclude_group": name}

    def _batch_condition(self, batch, z: torch.Tensor):
        """Gaussian energy features, or ``None`` when this prior is unconditioned."""
        cond = getattr(self.prior, "energy_cond", None)
        if cond is None:
            return None
        energy = self.prior._raw_energy_total(batch)
        return cond(energy.to(device=z.device))

    def _assemble_sources(self, batch, z, prop_emb) -> dict[str, Any]:
        """Neighbor / min-distance flow sources. Hard decode stays no-grad."""
        with torch.no_grad():
            decoded = self.prior.predict_sources(
                z.detach(),
                num_atoms=batch.num_atoms,
                posterior=True,
                prop_emb=None if prop_emb is None else prop_emb.detach(),
            )
            if self.hparams.coord_init == "property_cloud":
                out = self._property_cloud_sources(batch, z.detach(), decoded)
            else:
                atom_types = align_types_to_target(
                    decoded["atom_types"], batch.atom_types, batch.num_atoms
                )
                lattice = decoded["lattice"]
                out = {
                    "z": z.detach(),
                    "atom_types": atom_types,
                    "type_features": self.flow.type_encoding(atom_types).float(),
                    "lattice_mat": lattice.lattice_mat,
                    "lattice_polar": lattice.lattice_polar,
                    "frac_coords": self._initial_coords(
                        lattice.lattice_mat, batch.num_atoms
                    ),
                }
        # Keep a grad-bearing z in the conditioner even when sources are detached.
        out["z"] = z
        if prop_emb is None:
            out["cemb"] = z
        else:
            prop = prop_emb.to(dtype=z.dtype, device=z.device)
            keep = self._cfg_keep_mask(batch, z)
            if keep is not None:
                prop = prop * keep.unsqueeze(-1)
                out["cfg_null_fraction"] = 1.0 - keep.float().mean()
            out["cemb"] = torch.cat([z, prop], dim=-1)
        return out

    def _cfg_keep_mask(self, batch, z: torch.Tensor):
        """1 keeps the property slice, 0 nulls it (classifier-free guidance).

        Nulled rows: random ``cond_dropout`` in training, and any crystal whose
        label is missing (``batch.prop_valid`` False). ``None`` when neither
        applies, which is the Ablation 7 behaviour.
        """
        drop = float(self.hparams.get("cond_dropout", 0.0))
        valid = getattr(batch, "prop_valid", None)
        if drop <= 0.0 and valid is None:
            return None
        n = int(z.shape[0])
        keep = torch.ones(n, device=z.device, dtype=z.dtype)
        if valid is not None:
            keep = keep * valid.to(device=z.device, dtype=z.dtype).view(-1)
        if drop > 0.0 and self.training:
            keep = keep * (torch.rand(n, device=z.device) >= drop).to(z.dtype)
        return keep

    def build_sources(self, batch) -> dict[str, Any]:
        """Part A sources for a training/validation batch (true atom count)."""
        joint = bool(self.hparams.get("joint_prior", False))
        if joint:
            z, mu, logvar = self.prior.encode(batch)
            prop_emb = self._batch_condition(batch, z)
            out = self._assemble_sources(batch, z, prop_emb)
            out["prior_mu"] = mu
            out["prior_logvar"] = logvar
            out["prior_prop_emb"] = prop_emb
            return out
        with torch.no_grad():
            z, _, _ = self.prior.encode(batch)
            prop_emb = self._batch_condition(batch, z)
            return self._assemble_sources(batch, z, prop_emb)

    def _prior_stage2_losses(self, batch, sources, prefix: str) -> dict[str, torch.Tensor]:
        """Ablation-7 Stage 2 objective on the same encode used for the flow."""
        prior = self.prior
        z = sources["z"]
        mu = sources["prior_mu"]
        logvar = sources["prior_logvar"]
        prop_emb = sources["prior_prop_emb"]
        n_cond_feat = None
        if str(prior.hparams.get("n_cond", "none")) == "energy_total":
            n_cond_feat = prior._energy_total_feature(batch)
        out = prior.heads(z, n_cond_feat, prop_emb=prop_emb)
        beta = (
            prior._beta_effective()
            if prefix == "train"
            else float(prior.hparams.beta)
        )
        return prior._losses(batch, z, mu, logvar, out, beta=beta)

    def forward(self, batch):
        sources = self.build_sources(batch)
        self.flow._joint_current_epoch = (
            int(self.trainer.current_epoch) if self._trainer is not None else 0
        )
        flow_out = self.flow(
            batch,
            source_lattice_mat=sources["lattice_mat"],
            source_lattice_polar=sources["lattice_polar"],
            source_atom_type_features=sources["type_features"],
            source_frac_coords=sources["frac_coords"],
            source_cemb=sources["cemb"],
        )
        return sources, flow_out

    def _repa_loss(self, batch) -> torch.Tensor:
        decoder = self.flow.decoder
        student = decoder.last_node_features
        teacher = batch.get("uma_node_features")
        if student is None or teacher is None:
            raise RuntimeError(
                "REPA needs decoder.last_node_features and batch.uma_node_features"
            )
        valid = decoder.last_node_valid
        if valid is None:
            valid = torch.ones(student.shape[0], dtype=torch.bool, device=student.device)
        if int(valid.sum()) < 2:
            return student.sum() * 0.0
        return repa_alignment_loss(
            self.repa_head(student[valid]),
            teacher[valid].to(student.dtype),
            batch.atom_types[valid],
            objective=self.hparams.repa_objective,
            temperature=float(self.hparams.repa_temperature),
        )

    def _shared_step(self, batch, prefix: str):
        sources, flow_out = self(batch)
        losses = {
            "loss": flow_out["loss"],
            "flow_loss": flow_out["loss"].detach(),
            "flow_lattice_loss": flow_out["loss_lattice"],
            "flow_coord_loss": flow_out["loss_coord"],
            "flow_type_loss": flow_out["loss_type"],
            "source_type_mismatch": (
                sources["atom_types"] != batch.atom_types
            ).float().mean(),
        }
        for key in ("cloud_neighbor_used", "cloud_energy_gap", "cfg_null_fraction"):
            if key in sources:
                losses[key] = sources[key]
        if self.repa_head is not None:
            losses["repa_loss"] = self._repa_loss(batch)
            # val/test loss stays flow-only for REPA unless joint_prior adds Stage 2.
            if prefix == "train":
                losses["loss"] = (
                    losses["loss"] + float(self.hparams.repa_weight) * losses["repa_loss"]
                )
        if bool(self.hparams.get("joint_prior", False)):
            prior_losses = self._prior_stage2_losses(batch, sources, prefix)
            losses["prior_loss"] = prior_losses["loss"]
            for key in (
                "composition_loss",
                "lattice_loss",
                "kld_loss",
                "n_loss",
                "composition_top1",
            ):
                if key in prior_losses:
                    losses[f"prior_{key}"] = prior_losses[key]
            weight = float(self.hparams.prior_loss_weight)
            losses["loss"] = losses["loss"] + weight * prior_losses["loss"]
        loss = losses["loss"]
        # Joint sums Stage 2 (~2) and flow (~1); keep headroom above frozen Stage 3.
        sane_cap = float(self.hparams.max_sane_loss)
        if bool(self.hparams.get("joint_prior", False)):
            sane_cap = max(sane_cap, 1.0e4)
        bad = (
            not bool(torch.isfinite(loss).all())
            or float(loss.detach()) > sane_cap
        )
        # Every rank must log the same keys each step, or the epoch-end
        # sync_dist reduction deadlocks under DDP.
        values = {
            key: (
                torch.nan_to_num(value.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                if bad
                else value
            )
            for key, value in losses.items()
        }
        values["nonfinite_skipped"] = torch.tensor(float(bad), device=self.device)
        self.log_dict(
            {f"{prefix}_{key}": value for key, value in values.items()},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            batch_size=1 if bad else batch.num_graphs,
            sync_dist=True,
        )
        if not bad:
            return loss
        if prefix != "train":
            return None
        # Under DDP every rank must run backward on the same parameters, so a
        # bad step becomes a zero-gradient step instead of a skip.
        return sum(p.sum() * 0.0 for p in self.parameters() if p.requires_grad)

    def training_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "train")

    def validation_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "val")

    def test_step(self, batch: Any, batch_idx: int):
        return self._shared_step(batch, "test")

    def on_before_optimizer_step(self, optimizer):
        for param in self.parameters():
            grad = param.grad
            if grad is not None and not torch.isfinite(grad).all():
                optimizer.zero_grad(set_to_none=True)
                return

    @torch.no_grad()
    def sample(
        self,
        num_samples: int,
        ode_steps: int = 100,
        latent_stats: dict[str, torch.Tensor] | None = None,
        num_atoms: torch.Tensor | None = None,
    ):
        """De-novo generation: z → Part A → Part B ODE.

        ``num_atoms=None`` uses the Stage 1 prediction. Pass a ``[num_samples]``
        tensor to keep those counts fixed (true-N diagnostic).
        """
        if num_samples < 1 or ode_steps < 1:
            raise ValueError("num_samples and ode_steps must be positive")
        if getattr(self.prior, "energy_cond", None) is not None:
            raise RuntimeError(
                "This prior conditions on total energy. "
                "Use after_break/scripts/generate_property_cloud.py "
                "and pass the query energy."
            )
        z = self.prior.sample_latent(num_samples, latent_stats)
        if num_atoms is not None:
            num_atoms = num_atoms.to(device=self.device, dtype=torch.long).view(-1)
            if int(num_atoms.numel()) != num_samples:
                raise ValueError(
                    f"num_atoms has {num_atoms.numel()} entries, expected {num_samples}"
                )
        sources = self.prior.predict_sources(z, num_atoms=num_atoms)
        num_atoms = sources["num_atoms"]
        atom_types = sources["atom_types"]

        data_list = []
        offset = 0
        for n_tensor in num_atoms:
            n = int(n_tensor.item())
            data_list.append(
                Data(
                    atom_types=atom_types[offset : offset + n],
                    num_atoms=torch.tensor([n]),
                    num_nodes=n,
                )
            )
            offset += n
        batch = Batch.from_data_list(data_list).to(self.device)

        lattice = sources["lattice"]
        lattice_rep = (
            lattice.lattice_polar if self.flow.lattice_polar else lattice.lattice_mat
        )
        final, trajectory = self.flow.sample(
            batch,
            N=ode_steps,
            init_lattice_rep=lattice_rep,
            init_atom_type_features=self.flow.type_encoding(atom_types).float(),
            init_frac_coords=self._initial_coords(lattice.lattice_mat, num_atoms),
            source_cemb=z,
        )
        source = {
            "z": z,
            "num_atoms": num_atoms,
            "lattices": lattice.lattice_mat,
            "atom_types": atom_types,
        }
        return final, trajectory, source


def load_latent_stats(prior_run_dir: str | Path) -> dict[str, torch.Tensor]:
    path = Path(prior_run_dir) / "latent_stats.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found; run after_break/scripts/fit_latent_stats.py first"
        )
    return torch.load(path, map_location="cpu", weights_only=False)
