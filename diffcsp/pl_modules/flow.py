# Training example:
#
# HYDRA_FULL_ERROR=1 python diffcsp/run.py \
# data=mp_20 model=flow \
# logging.wandb.group=mp_20 expname=flow-test-01

import copy
import math
import random
import logging
from typing import Any, Dict
from functools import partial, partialmethod, wraps
from inspect import getfullargspec
from itertools import pairwise
from operator import itemgetter

import numpy as np
import omegaconf
import lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch_geometric.utils import dense_to_sparse, to_dense_adj
from torch_scatter import scatter
from torch_scatter.composite import scatter_softmax
from tqdm import tqdm

import hydra
from diffcsp.common.data_utils import (
    EPSILON,
    cart_to_frac_coords,
    frac_to_cart_coords,
    lattice_params_to_matrix_torch,
    lattice_polar_build_torch,
    lattice_polar_decompose_torch,
    lengths_angles_to_volume,
    mard,
    min_distance_sqr_pbc,
)
from diffcsp.common.utils import PROJECT_ROOT
from diffcsp.pl_modules.diff_utils import d_log_p_wrapped_normal
from diffcsp.pl_modules.hungarian import HungarianMatcher
from diffcsp.pl_modules.lattice_utils import LatticeDecompNN
# from diffcsp.pl_modules.ode_solvers import str_to_solver
from diffcsp.pl_modules.symmetrize import SymmetrizeRotavg
from diffcsp.pl_modules.conditioning import MultiEmbedding
from diffcsp.pl_modules.time_scheduler import TimeScheduler
from diffcsp.pl_modules.type_module import TypeTableModule

MAX_ATOMIC_NUM = 100

metriclogger = logging.getLogger("metrics")


class BaseModule(pl.LightningModule):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__()
        # populate self.hparams with args and kwargs automagically!
        self.save_hyperparameters()
        if hasattr(self.hparams, "model"):
            self._hparams = self.hparams.model

    def configure_optimizers(self):
        opt = hydra.utils.instantiate(self.hparams.optim.optimizer, params=self.parameters(), _convert_="partial")
        if not self.hparams.optim.use_lr_scheduler:
            return [opt]
        scheduler = hydra.utils.instantiate(self.hparams.optim.lr_scheduler, optimizer=opt)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "frequency": 5, "monitor": "val_loss"}}


### Model definition


class SinusoidalTimeEmbeddings(nn.Module):
    """Attention is all you need."""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, time):
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        return embeddings


class DirectUnsqueezeTime(nn.Module):
    def forward(self, time: torch.Tensor):
        return time.unsqueeze(-1)


class CSPFlow(BaseModule):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.hparams.time_dim == 0:
            self.time_dim = 1
            self.time_embedding = DirectUnsqueezeTime()
        else:
            self.time_dim = self.hparams.time_dim
            self.time_embedding = SinusoidalTimeEmbeddings(self.time_dim)
        self.time_scheduler = TimeScheduler(self.hparams.get("time_scheduler", ""))

        self.guide_threshold = self.hparams.get("guide_threshold", None)
        self.latent_cemb_dim = self.hparams.get("latent_cemb_dim", None)
        if self.latent_cemb_dim is not None:
            if self.guide_threshold is not None:
                raise ValueError(
                    "latent_cemb_dim and guide_threshold are mutually exclusive"
                )
            self.cond_emb = None
            cemb_dim = int(self.latent_cemb_dim)
            self.use_latent_cemb = True
        elif self.guide_threshold is not None:
            self.cond_emb = MultiEmbedding(**self.hparams.conditions)
            cemb_dim = self.cond_emb.n_out
            self.use_latent_cemb = False
        else:
            self.cond_emb = None
            cemb_dim = 1
            self.use_latent_cemb = False
        self.pred_type = self.hparams.decoder.get('pred_type', False)
        # Optional categorical endpoint supervision complements the continuous
        # type-velocity objective. Keep it opt-in so legacy CSP/DNG checkpoints
        # and their decoder output contracts remain loadable.
        self.pred_type_class = bool(
            self.pred_type and self.hparams.decoder.get('pred_type_class', False)
        )
        self.cost_type_class = float(self.hparams.get('cost_type_class', 0.0))
        self.type_class_reproject = bool(
            self.hparams.get('type_class_reproject', False)
        )
        if self.type_class_reproject and not self.pred_type_class:
            raise ValueError(
                "type_class_reproject requires decoder.pred_type_class=true"
            )
        self.type_encoding = self.hparams.get('type_encoding', None)
        if self.type_encoding == "table":
            self.type_encoding = TypeTableModule()
        # ``live`` consumes current joint-head predictions, ``aligned`` keeps
        # backward compatibility with old cached sources, and ``random``
        # reproduces canonical CrystalFlow.
        self.source_mode = self.hparams.get("source_mode", "random")
        if self.source_mode not in {"random", "aligned", "live"}:
            raise ValueError(
                "source_mode must be 'random', 'aligned', or 'live', "
                f"got {self.source_mode!r}"
            )
        self.decoder = hydra.utils.instantiate(
            self.hparams.decoder,
            type_encoding=self.type_encoding,
            latent_dim=self.hparams.latent_dim + self.time_dim,  # 0 + time
            cemb_dim=cemb_dim,
            _recursive_=False,
        )
        self.beta_scheduler = hydra.utils.instantiate(self.hparams.beta_scheduler)
        self.sigma_scheduler = hydra.utils.instantiate(self.hparams.sigma_scheduler)
        self.keep_lattice = self.hparams.cost_lattice < 1e-5
        self.keep_coords = self.hparams.cost_coord < 1e-5
        self.ot = self.hparams.get("ot", False)
        self.permute_l = HungarianMatcher("norm")
        self.permute_f = HungarianMatcher("norm_mic")
        self.lattice_polar = self.hparams.get("lattice_polar", False)
        self.lattice_polar_sigma = self.hparams.get("lattice_polar_sigma", 1.0)
        self.latticedecompnn = LatticeDecompNN()
        self.from_cubic = self.hparams.get("from_cubic", False)
        self.lattice_teacher_forcing = self.hparams.get("lattice_teacher_forcing", -1)
        self.symmetrize_anchor = self.hparams.get("symmetrize_anchor", False)
        self.symmetrize_rotavg = self.hparams.get("symmetrize_rotavg", False)
        self.post_symmetrize = self.hparams.get("post_symmetrize", True)
        self.symm_rotavg = SymmetrizeRotavg()
        self.use_symmetrize_loss = self.hparams.get("use_symmetrize_loss", False)
        self.cost_sym_lattice = self.hparams.get("cost_sym_lattice", self.hparams.cost_lattice)
        self.cost_sym_coord = self.hparams.get("cost_sym_coord", self.hparams.cost_coord)

        if self.ot:
            hydra.utils.log.info("Using optimal transport")
        if self.lattice_polar:
            hydra.utils.log.info(
                f"Using lattice polar decomposition with sigma={self.lattice_polar_sigma}"
            )
        if self.from_cubic:
            hydra.utils.log.info("Using cubic lattice")
        if self.lattice_teacher_forcing > 0:
            hydra.utils.log.info(
                f"Using lattice_teacher_forcing={self.lattice_teacher_forcing}"
            )
        if self.symmetrize_anchor:
            hydra.utils.log.info("Using symmetrize_anchor")
        if self.symmetrize_rotavg:
            hydra.utils.log.info("Using symmetrize_rotavg")
        if self.symmetrize_anchor and self.symmetrize_rotavg:
            raise ValueError("You can only specify one symmetrize method from anchor|rotavg")
        if self.keep_lattice:
            hydra.utils.log.warning(
                f"cost_lattice={self.hparams.cost_lattice}, setting to keep lattice."
            )
        if self.keep_coords:
            hydra.utils.log.warning(
                f"cost_coords={self.hparams.cost_coord}, setting to keep coords."
            )
        if self.source_mode == "aligned":
            hydra.utils.log.info(
                "Using precomputed CDVAE lattice/composition as flow source"
            )
        elif self.source_mode == "live":
            hydra.utils.log.info(
                "Using live joint-model lattice/composition as flow source"
            )
        if self.use_latent_cemb:
            hydra.utils.log.info(
                f"Using VAE latent z as flow conditioning (cemb_dim={cemb_dim})"
            )

    def _unpack_prediction(self, pred):
        """Normalize decoder outputs across legacy and categorical type heads."""
        if not self.pred_type:
            pred_l, pred_f = pred
            return pred_l, pred_f, None, None
        if self.pred_type_class:
            pred_l, pred_f, pred_t, pred_type_logits = pred
            return pred_l, pred_f, pred_t, pred_type_logits
        pred_l, pred_f, pred_t = pred
        return pred_l, pred_f, pred_t, None

    def _type_features_from_atomic_numbers(self, atom_types: torch.Tensor):
        if self.type_encoding is None:
            return F.one_hot(
                atom_types - 1, num_classes=MAX_ATOMIC_NUM
            ).float()
        return self.type_encoding(atom_types).float()

    def _resolve_cemb(
        self,
        batch_size: int,
        *,
        source_cemb=None,
        batch=None,
        guide_threshold=None,
        force_apply: bool = False,
    ):
        """Build ``(cemb, guide_indicator)`` for CSPNet bias injection."""
        guide_threshold = (
            self.guide_threshold if guide_threshold is None else guide_threshold
        )

        if self.use_latent_cemb:
            if source_cemb is None:
                raise ValueError(
                    "latent_cemb_dim is configured but source_cemb was not provided"
                )
            if tuple(source_cemb.shape) != (batch_size, self.latent_cemb_dim):
                raise ValueError(
                    "source_cemb must have shape "
                    f"{(batch_size, self.latent_cemb_dim)}, got "
                    f"{tuple(source_cemb.shape)}"
                )
            cemb = source_cemb.to(self.device)
            if force_apply or guide_threshold is None:
                guide_indicator = torch.ones(batch_size, device=self.device)
            else:
                guide_indicator = torch.rand(batch_size, device=self.device) - guide_threshold
                guide_indicator = guide_indicator.heaviside(
                    torch.tensor(1.0, device=self.device)
                )
            return cemb, guide_indicator

        if guide_threshold is None:
            return None, None

        if self.cond_emb is None:
            raise Exception("Model is not initialized with guidance")
        cemb = self.cond_emb(
            **{key: batch.get(key) for key in self.cond_emb.cond_keys}
        )
        if force_apply:
            guide_indicator = torch.ones(batch_size, device=self.device)
        else:
            guide_indicator = torch.rand(batch_size, device=self.device) - guide_threshold
            guide_indicator = guide_indicator.heaviside(
                torch.tensor(1.0, device=self.device)
            )
        return cemb, guide_indicator

    def sample_lengths(self, num_atoms, batch_size):
        loc = math.log(2)
        scale = math.log(1)
        lengths = torch.randn((batch_size, 3), device=self.device)
        lengths = torch.exp(lengths * scale + loc)
        lengths = num_atoms[:, None] * lengths
        return lengths

    def sample_angles(self, num_atoms, batch_size):
        angles = torch.rand((batch_size, 3), device=self.device)  # [60, 120)
        angles = angles * 60 + 60
        return angles

    def sample_lattice(self, batch_size):
        l0 = torch.randn([batch_size, 3, 3], device=self.device)
        return l0

    def sample_lattice_polar(self, batch_size):
        l0 = torch.randn([batch_size, 6], device=self.device) * self.lattice_polar_sigma
        l0[:, -1] = l0[:, -1] + 1
        if self.from_cubic:
            l0[:, :5] = 0
        return l0

    def forward(
        self,
        batch,
        guide_threshold=None,
        *,
        source_lattice_mat=None,
        source_lattice_polar=None,
        source_atom_types=None,
        source_atom_type_features=None,
        source_frac_coords=None,
        source_cemb=None,
    ):

        batch_size = batch.num_graphs
        times = torch.rand(batch_size, device=self.device)
        times = self.time_scheduler(times)
        time_emb = self.time_embedding(times)

        cemb, guide_indicator = self._resolve_cemb(
            batch_size,
            source_cemb=source_cemb,
            batch=batch,
            guide_threshold=guide_threshold,
        )

        # Build time stamp T and 0
        # lattice
        if source_lattice_polar is not None:
            if self.source_mode != "live":
                raise ValueError(
                    "source_lattice_polar requires source_mode='live'"
                )
            if tuple(source_lattice_polar.shape) != (batch_size, 6):
                raise ValueError(
                    "source_lattice_polar must have shape "
                    f"{(batch_size, 6)}, got "
                    f"{tuple(source_lattice_polar.shape)}"
                )
            if source_lattice_mat is None:
                source_lattice_mat = lattice_polar_build_torch(
                    source_lattice_polar
                )
        elif source_lattice_mat is not None:
            if self.source_mode != "live":
                raise ValueError(
                    "live source tensors require source_mode='live'"
                )
            if tuple(source_lattice_mat.shape) != (batch_size, 3, 3):
                raise ValueError(
                    "source_lattice_mat must have shape "
                    f"{(batch_size, 3, 3)}, got "
                    f"{tuple(source_lattice_mat.shape)}"
                )
        elif self.source_mode == "live":
            raise ValueError(
                "source_mode='live' requires source_lattice_mat"
            )
        elif self.source_mode == "aligned":
            required = ("cdvae_lengths", "cdvae_angles")
            missing = [key for key in required if batch.get(key) is None]
            if missing:
                raise ValueError(
                    "Aligned CrystalFlow batch is missing "
                    f"{missing}. Run scripts/integration/precompute_cdvae_sources.py."
                )
            source_lattice_mat = lattice_params_to_matrix_torch(
                batch.cdvae_lengths, batch.cdvae_angles
            )
        else:
            source_lattice_mat = None

        if self.lattice_polar:
            lattices_rep_T = batch.lattice_polar
            if source_lattice_polar is not None:
                lattices_rep_0 = source_lattice_polar.to(
                    device=self.device, dtype=lattices_rep_T.dtype
                )
            elif source_lattice_mat is not None:
                lattices_rep_0 = lattice_polar_decompose_torch(source_lattice_mat)
            else:
                lattices_rep_0 = self.sample_lattice_polar(batch_size)
            if self.symmetrize_anchor:
                lattices_rep_T = self.latticedecompnn.proj_k_to_spacegroup(lattices_rep_T, batch.spacegroup)
                lattices_rep_0 = self.latticedecompnn.proj_k_to_spacegroup(lattices_rep_0, batch.spacegroup)
            elif self.symmetrize_rotavg:
                lattices_rep_T = self.latticedecompnn.proj_k_to_spacegroup(lattices_rep_T, batch.spacegroup)
                lattices_rep_0 = self.latticedecompnn.proj_k_to_spacegroup(lattices_rep_0, batch.spacegroup)
            lattices_mat_T = lattice_polar_build_torch(lattices_rep_T)
        else:
            lattices_rep_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
            lattices_rep_0 = (
                source_lattice_mat
                if source_lattice_mat is not None
                else self.sample_lattice(batch_size)
            )
            if self.symmetrize_anchor:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            elif self.symmetrize_rotavg:
                raise NotImplementedError("symmetrize_rotavg")
            lattices_mat_T = lattices_rep_T
        # lattice teacher forcing
        current_epoch = getattr(self, "_joint_current_epoch", None)
        if current_epoch is None:
            current_epoch = self.current_epoch
        lattice_teacher_forcing = (
            current_epoch < self.lattice_teacher_forcing
        )
        if lattice_teacher_forcing:
            lattices_rep_0 = lattices_rep_T

        # coords
        frac_coords = batch.frac_coords
        if source_frac_coords is None:
            f0 = torch.rand_like(frac_coords)
        else:
            f0 = source_frac_coords
            if tuple(f0.shape) != tuple(frac_coords.shape):
                raise ValueError(
                    "source_frac_coords must match target fractional-coordinate "
                    f"shape {tuple(frac_coords.shape)}, got {tuple(f0.shape)}"
                )
        if self.symmetrize_anchor:
            f0_anchor = f0[batch.anchor_index]
            f0_anchor = torch.einsum('bij,bj->bi', batch.ops_inv[batch.anchor_index], f0_anchor)
            f0 = torch.einsum('bij,bj->bi', batch.ops[:, :3, :3], f0_anchor) + batch.ops[:, :3, 3]
        elif self.symmetrize_rotavg:
            f0 = self.symm_rotavg.symmetrize_rank1_scaled(
                scaled_forces=f0,
                num_atoms=batch.num_atoms,
                general_ops=batch.general_ops,
                symm_map=batch.symm_map,
                num_general_ops=batch.num_general_ops,
            ) + batch.ops[:, :3, 3]

        # types
        if self.pred_type:
            if (
                source_atom_types is not None
                and source_atom_type_features is not None
            ):
                raise ValueError(
                    "provide either source_atom_types or "
                    "source_atom_type_features, not both"
                )
            if source_atom_type_features is not None:
                if self.source_mode != "live":
                    raise ValueError(
                        "live source_atom_type_features require "
                        "source_mode='live'"
                    )
                expected_type_dim = (
                    MAX_ATOMIC_NUM
                    if self.type_encoding is None
                    else self.type_encoding.out_dim
                )
                if tuple(source_atom_type_features.shape) != (
                    batch.num_nodes,
                    expected_type_dim,
                ):
                    raise ValueError(
                        "source_atom_type_features must have shape "
                        f"{(batch.num_nodes, expected_type_dim)}, got "
                        f"{tuple(source_atom_type_features.shape)}"
                    )
                gt_atom_types_onehot = (
                    F.one_hot(
                        batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM
                    ).float()
                    if self.type_encoding is None
                    else self.type_encoding(batch.atom_types)
                ).float()
                rd_atom_types_onehot = source_atom_type_features.to(
                    device=batch.atom_types.device,
                    dtype=gt_atom_types_onehot.dtype,
                )
            elif source_atom_types is not None:
                if self.source_mode != "live":
                    raise ValueError(
                        "live source_atom_types require source_mode='live'"
                    )
                if tuple(source_atom_types.shape) != tuple(batch.atom_types.shape):
                    raise ValueError(
                        "source_atom_types must match target atom_types shape"
                    )
                gt_atom_types_onehot = (
                    F.one_hot(
                        batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM
                    ).float()
                    if self.type_encoding is None
                    else self.type_encoding(batch.atom_types)
                ).float()
                rd_atom_types_onehot = (
                    F.one_hot(
                        source_atom_types - 1,
                        num_classes=MAX_ATOMIC_NUM,
                    ).float()
                    if self.type_encoding is None
                    else self.type_encoding(source_atom_types)
                ).float()
            elif self.source_mode == "live":
                raise ValueError(
                    "source_mode='live' requires source_atom_types"
                )
            elif self.source_mode == "aligned":
                if batch.get("cdvae_atom_types") is None:
                    raise ValueError(
                        "Aligned CrystalFlow batch is missing cdvae_atom_types. "
                        "Run scripts/integration/precompute_cdvae_sources.py."
                    )
                if batch.cdvae_atom_types.shape != batch.atom_types.shape:
                    raise ValueError(
                        "CDVAE source and target atom counts differ in a training batch"
                    )
                gt_atom_types_onehot = (
                    F.one_hot(
                        batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM
                    ).float()
                    if self.type_encoding is None
                    else self.type_encoding(batch.atom_types)
                ).float()
                rd_atom_types_onehot = (
                    F.one_hot(
                        batch.cdvae_atom_types - 1,
                        num_classes=MAX_ATOMIC_NUM,
                    ).float()
                    if self.type_encoding is None
                    else self.type_encoding(batch.cdvae_atom_types)
                ).float()
            elif self.type_encoding is None:
                gt_atom_types_onehot = F.one_hot(batch.atom_types - 1, num_classes=MAX_ATOMIC_NUM).float()
                rd_atom_types_onehot = torch.randn_like(gt_atom_types_onehot)
            else:
                gt_atom_types_onehot = self.type_encoding(batch.atom_types)
                rd_atom_types_onehot = self.type_encoding.get_rd_encoded_types(batch.num_nodes, device=self.device)

        # optimal transport
        if self.ot:
            if self.symmetrize_anchor or self.symmetrize_rotavg:
                raise ValueError("OT is forbidden in symmetrize.")
            _, lattices_rep_0 = self.permute_l(lattices_rep_T, lattices_rep_0)
            _, f0 = self.permute_f(frac_coords, f0)

        # Build time stamp t
        tar_l = lattices_rep_T - lattices_rep_0
        tar_f = (frac_coords - f0 - 0.5) % 1 - 0.5
        if self.pred_type:
            tar_t = gt_atom_types_onehot - rd_atom_types_onehot

        # Build input lattice rep/mat and input coords
        l_expand_dim = (slice(None),) + (None,) * (tar_l.dim() - 1)
        input_lattice_rep = lattices_rep_0 + times[l_expand_dim] * tar_l
        input_frac_coords = f0 + times.repeat_interleave(batch.num_atoms)[:, None] * tar_f
        if self.lattice_polar:
            input_lattice_mat = lattice_polar_build_torch(input_lattice_rep)
        else:
            input_lattice_mat = input_lattice_rep
        if self.pred_type:
            input_atom_type_probs = rd_atom_types_onehot + times.repeat_interleave(batch.num_atoms)[:, None] * tar_t
            input_atom_types = input_atom_type_probs
        else:
            input_atom_types = batch.atom_types

        # Replace inputs if fixed
        if self.keep_coords:
            input_frac_coords = frac_coords
        if self.keep_lattice:
            input_lattice_rep = lattices_rep_T
            input_lattice_mat = lattices_mat_T

        # Flow
        pred = self.decoder(
            t=time_emb,
            atom_types=input_atom_types,
            frac_coords=input_frac_coords,
            lattices_rep=input_lattice_rep,
            num_atoms=batch.num_atoms,
            node2graph=batch.batch,
            lattices_mat=input_lattice_mat,
            cemb=cemb, guide_indicator=guide_indicator,
        )
        pred_l, pred_f, pred_t, pred_type_logits = self._unpack_prediction(pred)

        loss_sym_l = 0.0
        loss_sym_f = 0.0
        if self.post_symmetrize and self.symmetrize_anchor:
            if self.lattice_polar:
                pred_l_symmetrized = self.latticedecompnn.proj_kdiff_to_spacegroup(pred_l, batch.spacegroup)
            else:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            tar_f_anchor = torch.einsum('bij,bj->bi', batch.ops_inv, tar_f)
            pred_f_anchor = torch.einsum('bij,bj->bi', batch.ops_inv, pred_f)
            pred_f_symmetrized = torch.einsum('bij,bj->bi', batch.ops[:, :3, :3], pred_f_anchor)
            if self.use_symmetrize_loss:
                loss_sym_l = F.mse_loss(pred_l, pred_l_symmetrized)
                loss_sym_f = F.mse_loss(pred_f, pred_f_symmetrized)
            # for loss
            pred_l = pred_l_symmetrized
            tar_f = tar_f_anchor
            pred_f = pred_f_anchor
        elif self.post_symmetrize and self.symmetrize_rotavg:
            if self.lattice_polar:
                pred_l_symmetrized = self.latticedecompnn.proj_kdiff_to_spacegroup(pred_l, batch.spacegroup)
            else:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            pred_f_symmetrized = self.symm_rotavg.symmetrize_rank1_scaled(
                scaled_forces=pred_f,
                num_atoms=batch.num_atoms,
                general_ops=batch.general_ops,
                symm_map=batch.symm_map,
                num_general_ops=batch.num_general_ops,
            )
            if self.use_symmetrize_loss:
                loss_sym_l = F.mse_loss(pred_l, pred_l_symmetrized)
                loss_sym_f = F.mse_loss(pred_f, pred_f_symmetrized)
            pred_l = pred_l_symmetrized
            pred_f = pred_f_symmetrized

        loss_lattice = F.mse_loss(pred_l, tar_l)
        loss_coord = F.mse_loss(pred_f, tar_f)
        if self.pred_type:
            loss_type = F.mse_loss(pred_t, tar_t)
            if pred_type_logits is not None:
                loss_type_class = F.cross_entropy(
                    pred_type_logits, batch.atom_types - 1
                )
                type_accuracy = (
                    pred_type_logits.argmax(dim=-1) == batch.atom_types - 1
                ).float().mean()
            else:
                loss_type_class = loss_type.new_zeros(())
                type_accuracy = loss_type.new_zeros(())
        else:
            loss_type = 0.0
            loss_type_class = 0.0
            type_accuracy = 0.0

        cost_coord = self.hparams.cost_coord
        cost_lattice = 0.0 if lattice_teacher_forcing else self.hparams.cost_lattice
        cost_type    = 0.0 if not self.pred_type      else self.hparams.cost_type
        loss = (
              cost_lattice * loss_lattice
            + cost_coord   * loss_coord
            + cost_type    * loss_type
            + self.cost_type_class * loss_type_class
            + self.cost_sym_lattice * loss_sym_l
            + self.cost_sym_coord   * loss_sym_f
        )

        return {
            'loss': loss,
            'loss_lattice': loss_lattice,
            'loss_coord': loss_coord,
            'loss_type': loss_type,
            'loss_type_class': loss_type_class,
            'type_accuracy': type_accuracy,
            'loss_sym_lattice': loss_sym_l,
            'loss_sym_coord': loss_sym_f,
        }

    @staticmethod
    def get_anneal_factor(t, slope: float = 0.0, offset: float = 0.0):
        if not isinstance(t, torch.Tensor):
            t = torch.tensor(t)
        return 1 + slope * F.relu(t - offset)

    def post_decoder_on_sample(
        self, pred,
        batch, t,
        anneal_lattice=False, anneal_coords=False, anneal_type=False,
        anneal_slope=0.0, anneal_offset=0.0,
    ):
        pred_l, pred_f, pred_t, pred_type_logits = self._unpack_prediction(pred)
        if self.symmetrize_anchor:
            if self.lattice_polar:
                pred_l = self.latticedecompnn.proj_kdiff_to_spacegroup(pred_l, batch.spacegroup)
            else:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            pred_f_anchor = torch.einsum('bij,bj->bi', batch.ops_inv, pred_f)
            pred_f_anchor = scatter(pred_f_anchor, batch.anchor_index, dim=0, reduce = 'mean')[batch.anchor_index]
            pred_f = torch.einsum('bij,bj->bi', batch.ops[:, :3, :3], pred_f_anchor)
        elif self.symmetrize_rotavg:
            if self.lattice_polar:
                pred_l = self.latticedecompnn.proj_kdiff_to_spacegroup(pred_l, batch.spacegroup)
            else:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            pred_f = self.symm_rotavg.symmetrize_rank1_scaled(
                scaled_forces=pred_f,
                num_atoms=batch.num_atoms,
                general_ops=batch.general_ops,
                symm_map=batch.symm_map,
                num_general_ops=batch.num_general_ops,
            )
        anneal_factor = self.get_anneal_factor(t, anneal_slope, anneal_offset)
        if anneal_lattice:
            pred_l *= anneal_factor
        if anneal_coords:
            pred_f *= anneal_factor
        if self.pred_type:
            if anneal_type:
                pred_t *= anneal_factor
            if pred_type_logits is not None:
                return pred_l, pred_f, pred_t, pred_type_logits
            return pred_l, pred_f, pred_t
        return pred_l, pred_f

    @torch.no_grad()
    def sample(
        self, batch, step_lr=None, N=None,
        anneal_lattice=False, anneal_coords=False, anneal_type=False,
        anneal_slope=0.0, anneal_offset=0.0,
        guide_factor=None,
        init_lattice_rep=None,
        init_atom_types=None,
        init_atom_type_features=None,
        init_frac_coords=None,
        source_cemb=None,
        source_cemb_null=None,
        **kwargs,
    ):
        """
        ``source_cemb_null`` is the unconditional latent condition for
        classifier-free guidance (Ablation 20): with ``guide_factor`` set and
        ``use_latent_cemb`` the null branch runs on it instead of ``cemb=None``.
        Requires
            non-symmetry: num_nodes atom_types
            symmetry: num_nodes atom_types spacegroup anchor_index ops ops_inv (general_ops symm_map num_general_ops)
        """
        if N is None:
            N = round(1 / step_lr)

        batch_size = batch.num_graphs

        if self.use_latent_cemb:
            cemb, guide_indicator = self._resolve_cemb(
                batch_size,
                source_cemb=source_cemb,
                batch=batch,
                force_apply=True,
            )
        elif self.guide_threshold is None and guide_factor is not None:
            raise ValueError(
                "Model is not trained with guidance but trying to sample with guidance."
            )
        elif self.guide_threshold is not None and guide_factor is None:
            raise ValueError(
                "Model is trained with guidance but trying to sample with no guidance."
            )
        elif guide_factor is not None:
            cemb, guide_indicator = self._resolve_cemb(
                batch_size,
                batch=batch,
                force_apply=True,
            )
        else:
            cemb = None
            guide_indicator = None

        null_cemb, null_guide_indicator = None, None
        if (
            self.use_latent_cemb
            and guide_factor is not None
            and source_cemb_null is not None
        ):
            null_cemb, null_guide_indicator = self._resolve_cemb(
                batch_size,
                source_cemb=source_cemb_null,
                batch=batch,
                force_apply=True,
            )

        # time stamp T
        # lattice
        if init_lattice_rep is not None:
            l_T = init_lattice_rep.to(self.device)
            expected_lattice_shape = (
                (batch_size, 6)
                if self.lattice_polar
                else (batch_size, 3, 3)
            )
            if tuple(l_T.shape) != expected_lattice_shape:
                raise ValueError(
                    "init_lattice_rep has shape "
                    f"{tuple(l_T.shape)}, expected {expected_lattice_shape}"
                )
            lattices_mat_T = (
                lattice_polar_build_torch(l_T) if self.lattice_polar else l_T
            )
        elif self.lattice_polar:
            l_T = self.sample_lattice_polar(batch_size)
            if self.symmetrize_anchor:
                l_T = self.latticedecompnn.proj_k_to_spacegroup(l_T, batch.spacegroup)
            elif self.symmetrize_rotavg:
                l_T = self.latticedecompnn.proj_k_to_spacegroup(l_T, batch.spacegroup)
            lattices_mat_T = lattice_polar_build_torch(l_T)
        else:
            l_T = self.sample_lattice(batch_size)
            if self.symmetrize_anchor:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            elif self.symmetrize_rotavg:
                raise NotImplementedError("symmetrize_rotavg")
            lattices_mat_T = l_T
        # coords
        if init_frac_coords is None:
            f_T = torch.rand([batch.num_nodes, 3]).to(self.device)
        else:
            f_T = init_frac_coords.to(self.device)
            if tuple(f_T.shape) != (batch.num_nodes, 3):
                raise ValueError(
                    "init_frac_coords must have shape "
                    f"{(batch.num_nodes, 3)}, got {tuple(f_T.shape)}"
                )
        if self.symmetrize_anchor:
            f_T_anchor = f_T[batch.anchor_index]
            f_T_anchor = torch.einsum('bij,bj->bi', batch.ops_inv[batch.anchor_index, :3, :3], f_T_anchor)
            f_T = torch.einsum('bij,bj->bi', batch.ops[:, :3, :3], f_T_anchor) + batch.ops[:, :3, 3]
        elif self.symmetrize_rotavg:
            f_T = self.symm_rotavg.symmetrize_rank1_scaled(
                scaled_forces=f_T,
                num_atoms=batch.num_atoms,
                general_ops=batch.general_ops,
                symm_map=batch.symm_map,
                num_general_ops=batch.num_general_ops,
            ) + batch.ops[:, :3, 3]
        # types
        if self.pred_type:
            if init_atom_type_features is not None:
                rd_atom_types_onehot = init_atom_type_features.to(self.device)
                expected_type_dim = (
                    MAX_ATOMIC_NUM
                    if self.type_encoding is None
                    else self.type_encoding.out_dim
                )
                if tuple(rd_atom_types_onehot.shape) != (
                    batch.num_nodes,
                    expected_type_dim,
                ):
                    raise ValueError(
                        "init_atom_type_features must have shape "
                        f"{(batch.num_nodes, expected_type_dim)}, got "
                        f"{tuple(rd_atom_types_onehot.shape)}"
                    )
                atom_types = (
                    torch.argmax(rd_atom_types_onehot, dim=-1) + 1
                    if self.type_encoding is None
                    else self.type_encoding.decode_types(rd_atom_types_onehot)
                )
            elif init_atom_types is not None:
                atom_types = init_atom_types.to(self.device, dtype=torch.long)
                if tuple(atom_types.shape) != (batch.num_nodes,):
                    raise ValueError(
                        "init_atom_types must have shape "
                        f"{(batch.num_nodes,)}, got {tuple(atom_types.shape)}"
                    )
                rd_atom_types_onehot = (
                    F.one_hot(
                        atom_types - 1, num_classes=MAX_ATOMIC_NUM
                    ).float()
                    if self.type_encoding is None
                    else self.type_encoding(atom_types)
                )
            elif self.type_encoding is None:
                rd_atom_types_onehot = torch.randn((batch.num_nodes, MAX_ATOMIC_NUM), device=self.device)
                atom_types = torch.argmax(rd_atom_types_onehot, dim=-1) + 1
            else:
                rd_atom_types_onehot = self.type_encoding.get_rd_encoded_types(batch.num_nodes, device=self.device)
                atom_types = self.type_encoding.decode_types(rd_atom_types_onehot)
        else:
            atom_types = batch.atom_types

        #
        if self.keep_coords:
            f_T = batch.frac_coords
        if self.keep_lattice:
            lattices_mat_T = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
            if self.lattice_polar:
                l_T = lattice_polar_decompose_torch(lattices_mat_T)
            else:
                l_T = lattices_mat_T

        traj = {
            0: {
                'num_atoms': batch.num_atoms,
                'atom_types': atom_types,
                'frac_coords': f_T % 1.0,
                'lattices': lattices_mat_T,
            }
        }

        lattices_mat_t = lattices_mat_T.clone().detach()
        l_t = l_T.clone().detach()
        f_t = f_T.clone().detach()
        if self.pred_type:
            t_t = rd_atom_types_onehot.clone().detach()
        else:
            t_t = batch.atom_types


        for t in tqdm(range(1, N + 1)):

            t_stamp = t / N
            times = torch.full((batch_size,), t_stamp, device=self.device)
            time_emb = self.time_embedding(times)

            if self.keep_coords:
                f_t = f_T
            if self.keep_lattice:
                l_t = l_T
                lattices_mat_t = lattices_mat_T

            # ========= pred each step start =========
            use_cfg = guide_factor is not None
            if use_cfg and abs(guide_factor - 1) < 1e-4:
                pred_l = 0.0
                pred_f = 0.0
                if self.pred_type:
                    pred_t = 0.0
                    pred_type_logits = None
            elif use_cfg:
                pred = self.decoder(
                    t=time_emb,
                    atom_types=t_t,
                    frac_coords=f_t,
                    lattices_rep=l_t,
                    num_atoms=batch.num_atoms,
                    node2graph=batch.batch,
                    lattices_mat=lattices_mat_t,
                    cemb=null_cemb, guide_indicator=null_guide_indicator,
                )
                pred = self.post_decoder_on_sample(
                    pred,
                    batch=batch, t=t_stamp,
                    anneal_lattice=anneal_lattice, anneal_coords=anneal_coords, anneal_type=anneal_type,
                    anneal_slope=anneal_slope, anneal_offset=anneal_offset,
                )
                pred_l, pred_f, pred_t, pred_type_logits = (
                    self._unpack_prediction(pred)
                )
            else:
                pred = self.decoder(
                    t=time_emb,
                    atom_types=t_t,
                    frac_coords=f_t,
                    lattices_rep=l_t,
                    num_atoms=batch.num_atoms,
                    node2graph=batch.batch,
                    lattices_mat=lattices_mat_t,
                    cemb=cemb, guide_indicator=guide_indicator,
                )
                pred = self.post_decoder_on_sample(
                    pred,
                    batch=batch, t=t_stamp,
                    anneal_lattice=anneal_lattice, anneal_coords=anneal_coords, anneal_type=anneal_type,
                    anneal_slope=anneal_slope, anneal_offset=anneal_offset,
                )
                pred_l, pred_f, pred_t, pred_type_logits = (
                    self._unpack_prediction(pred)
                )

            if use_cfg:
                pred = self.decoder(
                    t=time_emb,
                    atom_types=t_t,
                    frac_coords=f_t,
                    lattices_rep=l_t,
                    num_atoms=batch.num_atoms,
                    node2graph=batch.batch,
                    lattices_mat=lattices_mat_t,
                    cemb=cemb, guide_indicator=guide_indicator,
                )
                pred = self.post_decoder_on_sample(
                    pred,
                    batch=batch, t=t_stamp,
                    anneal_lattice=anneal_lattice, anneal_coords=anneal_coords,
                    anneal_slope=anneal_slope, anneal_offset=anneal_offset,
                )
                if self.pred_type:
                    (
                        pred_l_guide,
                        pred_f_guide,
                        pred_t_guide,
                        pred_type_logits_guide,
                    ) = self._unpack_prediction(pred)
                    pred_t = guide_factor * pred_t_guide + (1 - guide_factor) * pred_t
                    if pred_type_logits is not None:
                        pred_type_logits = (
                            guide_factor * pred_type_logits_guide
                            + (1 - guide_factor) * pred_type_logits
                        )
                else:
                    pred_l_guide, pred_f_guide = pred
                pred_l = guide_factor * pred_l_guide + (1 - guide_factor) * pred_l
                pred_f = guide_factor * pred_f_guide + (1 - guide_factor) * pred_f
            # ========= pred each step end =========

            # ========= update each step start =========
            l_t = l_t + pred_l / N if not self.keep_lattice else l_t
            f_t = f_t + pred_f / N if not self.keep_coords else f_t
            f_t = f_t % 1.0
            if self.pred_type:
                if self.type_class_reproject:
                    if pred_type_logits is None:
                        raise RuntimeError(
                            "type_class_reproject requires categorical logits"
                        )
                    atom_types = pred_type_logits.argmax(dim=-1) + 1
                    t_t = self._type_features_from_atomic_numbers(atom_types)
                else:
                    t_t = t_t + pred_t / N
            # ========= update each step end =========

            # ========= build trajectory start =========
            if self.lattice_polar:
                lattices_mat_t = lattice_polar_build_torch(l_t)
            else:
                lattices_mat_t = l_t

            if self.pred_type:
                if self.type_encoding is None:
                    atom_types = torch.argmax(t_t, dim=-1) + 1
                else:
                    atom_types = self.type_encoding.decode_types(t_t)

            traj[t] = {
                'num_atoms': batch.num_atoms,
                'atom_types': atom_types,
                'frac_coords': f_t,
                'lattices': lattices_mat_t,
            }
            # ========= build trajectory end =========

        # stack final trajectory
        if self.pred_type:
            stack_atom_types = torch.stack([traj[i]['atom_types'] for i in range(0, N + 1)])
        else:
            stack_atom_types = batch.atom_types

        traj_stack = {
            'num_atoms': batch.num_atoms,
            'atom_types': stack_atom_types,
            'all_frac_coords': torch.stack([traj[i]['frac_coords'] for i in range(0, N + 1)]),
            'all_lattices': torch.stack([traj[i]['lattices'] for i in range(0, N + 1)]),
        }

        return traj[N], traj_stack

    def single_time_decoder(self, t, **kwargs):
        batch_size = kwargs["num_atoms"].shape[0]
        time_emb = self.time_embedding(t.repeat(batch_size))
        pred_l, pred_x = self.decoder(
            t=time_emb,
            **kwargs,
        )
        return pred_l, pred_x

    def _resign_lattice_decoder(self, t, x, **kwargs):
        return self.single_time_decoder(t=t, lattices_rep=x, **kwargs)

    def _resign_coords_decoder(self, t, x, **kwargs):
        return self.single_time_decoder(t=t, frac_coords=x, **kwargs)

    # return func with args [t, x] only
    def _partial_lattice_decoder(self, **kwargs):
        assert ("lattices_rep" not in kwargs) and ("num_atoms" in kwargs)

        def return_first(func):
            def wrapper(t, x):
                return func(t, x)[0]
            return wrapper

        f = return_first(partial(self._resign_lattice_decoder, **kwargs))
        assert getfullargspec(f).args == ["t", "x"]
        return f

    # return func with args [t, x] only
    def _partial_coords_decoder(self, **kwargs):
        assert ("frac_coords" not in kwargs) and ("num_atoms" in kwargs)

        def return_second(func):
            def wrapper(t, x):
                return func(t, x)[1]
            return wrapper

        f = return_second(partial(self._resign_coords_decoder, **kwargs))
        assert getfullargspec(f).args == ["t", "x"]
        return f

    def _fixed_odeint(
        self, batch, t_span, solver, integrate_sequence="lattice_first",
        anneal_lattice=False, anneal_coords=False,
        anneal_slope=0.0, anneal_offset=0.0,
        **kwargs,
    ):
        raise NotImplementedError("Other ode is not implemented to fit `pred_type` yet")

        assert solver.stepping_class == "fixed"

        batch_size = batch.num_graphs

        if self.lattice_polar:
            l_t = self.sample_lattice_polar(batch_size)
            if self.symmetrize_anchor:
                l_t = self.latticedecompnn.proj_k_to_spacegroup(l_t, batch.spacegroup)
            elif self.symmetrize_rotavg:
                l_t = self.latticedecompnn.proj_k_to_spacegroup(l_t, batch.spacegroup)
            lattices_mat_t = lattice_polar_build_torch(l_t)
        else:
            l_t = self.sample_lattice(batch_size)
            if self.symmetrize_anchor:
                raise NotImplementedError("symmetrize is not implemented for lattice matrix.")
            elif self.symmetrize_rotavg:
                raise NotImplementedError("symmetrize_rotavg")
            lattices_mat_t = l_t

        f_t = torch.rand([batch.num_nodes, 3]).to(self.device)
        if self.symmetrize_anchor:
            f_t_anchor = f_t[batch.anchor_index]
            f_t_anchor = torch.einsum('bij,bj->bi', batch.ops_inv[batch.anchor_index, :3, :3], f_t_anchor)
            f_t = torch.einsum('bij,bj->bi', batch.ops[:, :3, :3], f_t_anchor) + batch.ops[:, :3, 3]
        elif self.symmetrize_rotavg:
            f_t = self.symm_rotavg.symmetrize_rank1_scaled(
                scaled_forces=f_t,
                num_atoms=batch.num_atoms,
                general_ops=batch.general_ops,
                symm_map=batch.symm_map,
                num_general_ops=batch.num_general_ops,
            ) + batch.ops[:, :3, 3]

        traj = {
            0: {
                'num_atoms': batch.num_atoms,
                'atom_types': batch.atom_types,
                'frac_coords': f_t.clone().detach() % 1.0,
                'lattices': lattices_mat_t.clone().detach(),
            }
        }

        """Solves IVPs with same `t_span`, using fixed-step methods"""
        _, T, _ = t_span[0], t_span[-1], t_span[1] - t_span[0]
        pbar = tqdm(ncols=79, total=len(t_span) - 1)  # note: ignore first zero
        for steps, (_t, t) in enumerate(pairwise(t_span), 1):  # note: start from second
            dt = t - _t

            pred_l, pred_f = self.single_time_decoder(
                t=t,
                frac_coords=f_t,
                lattices_rep=l_t,
                lattices_mat=lattices_mat_t,
                atom_types=batch.atom_types,
                num_atoms=batch.num_atoms,
                node2graph=batch.batch,
            )

            time_emb = self.time_embedding(t.repeat(batch_size))
            pred_l, pred_f = self.post_decoder_on_sample(
                pred_l, pred_f,
                batch=batch, t=t,
                anneal_lattice=anneal_lattice, anneal_coords=anneal_coords,
                anneal_slope=anneal_slope, anneal_offset=anneal_offset,
            )

            vf_coords = self._partial_coords_decoder(
                lattices_rep=l_t,
                atom_types=batch.atom_types,
                num_atoms=batch.num_atoms,
                node2graph=batch.batch,
                lattices_mat=lattices_mat_t,
            )
            vf_lattice = self._partial_lattice_decoder(
                frac_coords=f_t,
                atom_types=batch.atom_types,
                num_atoms=batch.num_atoms,
                node2graph=batch.batch,
                lattices_mat=lattices_mat_t,
            )
            if integrate_sequence == "lattice_first":
                _, l_t, _ = solver.step(f=vf_lattice, x=l_t, t=t, dt=dt, k1=pred_l)
                _, f_t, _ = solver.step(f=vf_coords, x=f_t, t=t, dt=dt, k1=pred_f)
            elif integrate_sequence == "coords_first":
                _, f_t, _ = solver.step(f=vf_coords, x=f_t, t=t, dt=dt, k1=pred_f)
                _, l_t, _ = solver.step(f=vf_lattice, x=l_t, t=t, dt=dt, k1=pred_l)
            else:
                raise NotImplementedError("Unknown ode sequence")

            f_t: torch.Tensor = f_t % 1.0
            if self.lattice_polar:
                lattices_mat_t = lattice_polar_build_torch(l_t)
            else:
                lattices_mat_t = l_t
            traj[steps] = {
                'num_atoms': batch.num_atoms,
                'atom_types': batch.atom_types,
                'frac_coords': f_t.clone().detach(),
                'lattices': lattices_mat_t.clone().detach(),
            }

            pbar.update()

        traj_stack = {
            'num_atoms': batch.num_atoms,
            'atom_types': batch.atom_types,
            'all_frac_coords': torch.stack([t['frac_coords'] for t in traj.values()]),
            'all_lattices': torch.stack([t['lattices'] for t in traj.values()]),
        }

        return traj[list(traj)[-1]], traj_stack

    # @torch.no_grad()
    # def sample_ode(
    #     self, batch, t_span, solver, integrate_sequence="lattice_first",
    #     anneal_lattice=False, anneal_coords=False,
    #     anneal_slope=0.0, anneal_offset=0.0,
    #     **kwargs,
    # ):
    #     t_span = t_span.to(self.device)
    #     solver = str_to_solver(solver)
    #     if solver.stepping_class == "fixed":
    #         return self._fixed_odeint(
    #             batch, t_span, solver, integrate_sequence,
    #             anneal_lattice, anneal_coords,
    #             anneal_slope, anneal_offset,
    #             **kwargs,
    #         )
    #     else:
    #         raise NotImplementedError("stepping class except fixed is not accepted.")

    def training_step(self, batch, batch_idx: int, dataloader_idx=0):

        output_dict = self(batch)

        loss = output_dict['loss']

        self.log_dict(
            {
                'train_loss': loss,
                'lattice_loss': output_dict['loss_lattice'],
                'coord_loss': output_dict['loss_coord'],
                'type_loss': output_dict['loss_type'],
                'type_class_loss': output_dict['loss_type_class'],
                'type_accuracy': output_dict['type_accuracy'],
                'sym_lattice_loss': output_dict['loss_sym_lattice'],
                'sym_coord_loss': output_dict['loss_sym_coord'],
            },
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch.num_graphs,
        )

        if loss.isnan():
            return None

        return loss

    def validation_step(self, batch: Any, batch_idx: int, dataloader_idx=0) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='val')

        self.log_dict(
            log_dict,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch.num_graphs,
        )
        return loss

    def test_step(self, batch: Any, batch_idx: int, dataloader_idx=0) -> torch.Tensor:

        output_dict = self(batch)

        log_dict, loss = self.compute_stats(output_dict, prefix='test')

        self.log_dict(
            log_dict,
            batch_size=batch.num_graphs,
        )
        return loss

    def compute_stats(self, output_dict, prefix):
        loss = output_dict['loss']
        log_dict = {
            f'{prefix}_loss': loss,
            f'{prefix}_lattice_loss': output_dict['loss_lattice'],
            f'{prefix}_coord_loss': output_dict['loss_coord'],
            f'{prefix}_type_loss': output_dict['loss_type'],
            f'{prefix}_type_class_loss': output_dict['loss_type_class'],
            f'{prefix}_type_accuracy': output_dict['type_accuracy'],
            f'{prefix}_sym_lattice_loss': output_dict['loss_sym_lattice'],
            f'{prefix}_sym_coord_loss': output_dict['loss_sym_coord'],
        }

        return log_dict, loss

    def on_train_epoch_end(self) -> None:
        metrics = {"epoch": self.current_epoch}
        metrics.update({k: v.item() for k, v in self.trainer.logged_metrics.items()})
        metriclogger.info(f"{metrics}")

    def on_validation_epoch_end(self) -> None:
        metrics = {"epoch": self.current_epoch}
        metrics.update({k: v.item() for k, v in self.trainer.logged_metrics.items()})
        metriclogger.info(f"{metrics}")

    def on_test_epoch_end(self) -> None:
        metrics = {"epoch": self.current_epoch}
        metrics.update({k: v.item() for k, v in self.trainer.logged_metrics.items()})
        metriclogger.info(f"{metrics}")
