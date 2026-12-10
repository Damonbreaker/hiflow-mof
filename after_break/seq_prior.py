"""Part A of the sequential pipeline: cached UMA → mean-pool VAE → global heads.

Trained on its own (no flow) until validation loss plateaus, then frozen and
consumed by ``after_break.seq_flow.UMASequentialFlow`` (Part B).

    cached UMA nodes [N,384] → mean or Stage-1 attention pool → mu/logvar [384] → z [384]
      z → bitwise atom-count head
      z → lattice head (CDVAE scale_length + StandardScaler target)
      z → composition head (100-way, CE against every atom's element)
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
from typing import Any

import hydra
import lightning as pl
import torch
import torch.nn.functional as F
from torch_scatter import scatter
from torch_scatter.composite import scatter_softmax

try:
    from lightning.pytorch.utilities.rank_zero import rank_zero_info
except ImportError:  # older / alternate lightning layouts
    def rank_zero_info(msg: str) -> None:
        logging.getLogger(__name__).info(msg)

from aligned_pipeline.attention_vae import MeanVAECompressor
from aligned_pipeline.composition import _largest_remainder_counts
from aligned_pipeline.joint_model import build_mlp
from aligned_pipeline.lattice_bridge import (
    global_head_lattice_to_flow_source,
    scaled_global_lattice_to_physical,
)
from cdvae.pl_modules.n_predict import (
    bitwise_predict,
    build_n_head,
    compute_n_loss,
)
from cdvae.pl_modules.n_predict.integer_n_heads import PaperBitwiseNHead


class AttentionNodePool(torch.nn.Module):
    """Trainable stand-in for mean pooling. Output is ``[B, D]``, same as the mean.

    Zero key weights make the softmax uniform, and the value / output maps
    start as the identity, so step 0 matches mean pooling. The atom-count
    loss is what moves these weights. No extra loss term.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        d_model = int(d_model)
        self.scale = math.sqrt(d_model)
        self.query = torch.nn.Parameter(torch.zeros(d_model))
        self.key = torch.nn.Linear(d_model, d_model, bias=False)
        self.value = torch.nn.Linear(d_model, d_model, bias=False)
        self.out = torch.nn.Linear(d_model, d_model)
        torch.nn.init.zeros_(self.key.weight)
        torch.nn.init.eye_(self.value.weight)
        torch.nn.init.eye_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor, batch_index: torch.Tensor) -> torch.Tensor:
        scores = (self.key(x) * self.query).sum(dim=-1) / self.scale
        alpha = scatter_softmax(scores, batch_index, dim=0)
        pooled = scatter(alpha.unsqueeze(-1) * self.value(x), batch_index, dim=0, reduce="sum")
        return self.out(pooled)


NONMETALS = frozenset(
    {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54}
)
# Composition-head class indices (atomic number - 1) of metals.
METAL_INDICES = torch.tensor([z - 1 for z in range(1, 101) if z not in NONMETALS])


class UMAGlobalPrior(pl.LightningModule):
    """Mean-pool VAE over cached UMA embeddings with N / lattice / composition heads."""

    def __init__(
        self,
        latent_dim: int = 384,
        node_feature_dim: int = 384,
        hidden_dim: int = 384,
        fc_num_layers: int = 1,
        normalize_uma_input: bool = False,
        n_min: int = 1,
        n_max: int = 150,
        n_loss: str = "bitwise",
        cost_natom: float = 1.0,
        cost_lattice: float = 0.5,
        cost_composition: float = 0.5,
        beta: float = 0.01,
        kl_warmup_epochs: int = 10,
        normalize_bit_weights: bool = True,
        encode_num_atoms: bool = False,
        # mean: scatter mean. attn: Stage-1 only; Stage 2/3 stay on mean.
        pool: str = "mean",
        # none: N head reads z. energy_total: N head reads [z, standardized
        # DFT total energy]. Lattice and composition heads stay on z unless
        # prop_cond is set.
        n_cond: str = "none",
        # none: lattice and composition read z.
        # energy_total: CrystalFlow Gaussian features of total energy are
        # concatenated with z. The N head does not read them.
        prop_cond: str = "none",
        energy_n_basis: int = 50,
        # vae: pool → mu/logvar → z → existing N head, with KL.
        # direct: pool → existing bitwise head. No latent sample and no KL.
        # paper: pool concatenated with energy_total → Maat & Bloem MLP.
        # Unsigned bits only (no sign bit).
        n_arch: str = "vae",
        paper_hidden_dim: int = 128,
        energy_total_mean: float = -710.1373047201959,
        energy_total_std: float = 222.73313439663238,
        n_decode: str = "range_mode",
        # Hierarchical N: categorical band (width n_bin_width) then bitwise
        # residual inside the band. Bins are [n_min, n_min+W), … covering n_max.
        n_hierarchy: bool = False,
        n_bin_width: int = 50,
        cost_n_category: float = 1.0,
        # Weight-only warm-start from another Part A run (ablation stages).
        # Loaded in on_fit_start; does not restore optimizer / ES state.
        init_ckpt: str | None = None,
        # Freeze the bitwise N head (ablation stage 2: composition + lattice).
        freeze_n_head: bool = False,
        composition_min_quota: float = 1.5,
        composition_metal_mode: str = "sample",
        composition_metal_topk: int = 3,
        posterior_metal_mode: str = "top1",
        posterior_metal_topk: int = 1,
        max_sane_loss: float = 1.0e3,
        optim=None,
        data=None,
        logging=None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self._optim_cfg = optim
        self._data_cfg = data

        self.compressor = MeanVAECompressor(
            d_model=node_feature_dim,
            latent_dim=latent_dim,
            normalize_input=normalize_uma_input,
        )
        if str(pool) not in {"mean", "attn"}:
            raise ValueError(f"pool must be 'mean' or 'attn', got {pool!r}")
        if str(n_cond) not in {"none", "energy_total"}:
            raise ValueError(f"n_cond must be 'none' or 'energy_total', got {n_cond!r}")
        if str(n_arch) not in {"vae", "paper", "direct"}:
            raise ValueError(f"n_arch must be 'vae', 'direct', or 'paper', got {n_arch!r}")
        if str(n_arch) == "paper":
            if str(n_cond) != "energy_total":
                raise ValueError("n_arch=paper reads [pooled UMA, energy_total]")
            if str(n_loss) != "bitwise":
                raise ValueError("n_arch=paper uses the bitwise loss")
            if encode_num_atoms:
                raise ValueError("n_arch=paper does not encode the atom count")
        if str(n_arch) == "direct":
            if str(n_cond) != "none":
                raise ValueError("n_arch=direct reads the pooled node embedding only")
            if str(n_loss) != "bitwise":
                raise ValueError("n_arch=direct uses the bitwise loss")
            if encode_num_atoms:
                raise ValueError("n_arch=direct does not encode the atom count")
        self.node_pool = (
            AttentionNodePool(node_feature_dim) if str(pool) == "attn" else None
        )
        if str(n_arch) == "paper":
            # Pooled nodes [B, 384] concatenated with standardized energy_total.
            n_input_dim = int(node_feature_dim) + 1
        elif str(n_arch) == "direct":
            n_input_dim = int(node_feature_dim)
        else:
            n_input_dim = int(latent_dim) + (1 if str(n_cond) == "energy_total" else 0)
        if str(prop_cond) not in {"none", "energy_total"}:
            raise ValueError(
                f"prop_cond must be 'none' or 'energy_total', got {prop_cond!r}"
            )
        if str(n_cond) == "energy_total" or str(prop_cond) == "energy_total":
            self.register_buffer(
                "energy_total_mean", torch.tensor(float(energy_total_mean))
            )
            self.register_buffer(
                "energy_total_std", torch.tensor(float(energy_total_std))
            )
        self.energy_cond = None
        structure_dim = int(latent_dim)
        if str(prop_cond) == "energy_total":
            from after_break.energy_condition import TotalEnergyEmbedding

            self.energy_cond = TotalEnergyEmbedding(
                float(energy_total_mean),
                float(energy_total_std),
                n_basis=int(energy_n_basis),
            )
            structure_dim = int(latent_dim) + self.energy_cond.out_dim
        # Mean pooling is intensive and drops the atom count, so the encoder
        # optionally also sees N (unsigned bits of N - n_min, plus log N).
        # Only the encoder input changes: generation still samples z and
        # predicts N from it.
        self.count_bits = max(1, math.ceil(math.log2(n_max - n_min + 1)))
        if encode_num_atoms:
            in_dim = node_feature_dim + self.count_bits + 1
            self.compressor.fc_mu = torch.nn.Linear(in_dim, latent_dim)
            self.compressor.fc_logvar = torch.nn.Linear(in_dim, latent_dim)
        # Bitwise head predicts full N, or (if n_hierarchy) residual in [0, W-1].
        bit_n_min, bit_n_max = n_min, n_max
        self.n_categories = 1
        self.n_category_head = None
        if n_hierarchy:
            if int(n_bin_width) < 1:
                raise ValueError(f"n_bin_width must be >= 1, got {n_bin_width}")
            span = int(n_max) - int(n_min) + 1
            self.n_categories = int(math.ceil(span / float(n_bin_width)))
            bit_n_min, bit_n_max = 0, int(n_bin_width) - 1
            if str(n_arch) == "paper":
                # Same MLP shape as the bitwise head, ending in 3 band logits.
                self.n_category_head = torch.nn.Sequential(
                    torch.nn.Linear(n_input_dim, int(paper_hidden_dim)),
                    torch.nn.ReLU(),
                    torch.nn.Linear(int(paper_hidden_dim), self.n_categories),
                )
            else:
                self.n_category_head = build_mlp(
                    n_input_dim, hidden_dim, fc_num_layers, self.n_categories
                )
        if str(n_arch) == "paper":
            self.n_head = PaperBitwiseNHead(
                n_input_dim,
                hidden_dim=int(paper_hidden_dim),
                n_min=bit_n_min,
                n_max=bit_n_max,
            )
        else:
            self.n_head = build_n_head(
                n_loss,
                latent_dim=n_input_dim,
                hidden_dim=hidden_dim,
                n_min=bit_n_min,
                n_max=bit_n_max,
            )
        self.lattice_head = build_mlp(structure_dim, hidden_dim, fc_num_layers, 6)
        self.composition_head = build_mlp(
            structure_dim, hidden_dim, fc_num_layers, 100
        )
        if str(n_arch) in {"paper", "direct"}:
            # The bitwise head reads the pool. The VAE, lattice, and composition
            # heads are not in the loss.
            for module in (self.compressor, self.lattice_head, self.composition_head):
                for param in module.parameters():
                    param.requires_grad = False
        if freeze_n_head:
            for param in self.n_head.parameters():
                param.requires_grad = False
            if self.n_category_head is not None:
                for param in self.n_category_head.parameters():
                    param.requires_grad = False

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

    @property
    def lattice_scale_method(self) -> str:
        if self._data_cfg is None:
            return "scale_length"
        return str(self._data_cfg.get("lattice_scale_method", "scale_length"))

    def _pool_nodes(self, batch) -> torch.Tensor:
        """Cached UMA nodes → one vector per crystal, ``[B, node_feature_dim]``."""
        features = batch.get("uma_node_features")
        if features is None:
            raise ValueError(
                "UMAGlobalPrior needs cached uma_node_features on the batch "
                "(set JOINT_UMA_EMBED_{TRAIN,VAL,TEST})"
            )
        expected = (batch.num_nodes, self.compressor.d_model)
        if tuple(features.shape) != expected:
            raise ValueError(
                f"uma_node_features must have shape {expected}, "
                f"got {tuple(features.shape)}"
            )
        x = self.compressor.input_norm(features)
        if self.node_pool is None:
            return scatter(x, batch.batch, dim=0, reduce="mean")
        return self.node_pool(x, batch.batch)

    # ------------------------------------------------------------------ encode
    def encode(self, batch):
        """Cached UMA nodes → (z, mu, logvar), each ``[B, latent_dim]``."""
        pooled = self._pool_nodes(batch)
        if self.hparams.encode_num_atoms:
            pooled = torch.cat(
                [pooled, self._count_features(batch.num_atoms).to(pooled.dtype)], dim=-1
            )
        mu = self.compressor.fc_mu(pooled)
        logvar = self.compressor.fc_logvar(pooled)
        z = self.compressor.reparameterize(mu, logvar)
        return z, mu, logvar

    def _count_features(self, num_atoms: torch.Tensor) -> torch.Tensor:
        """``[B, count_bits + 1]``: ±1 bits of N - n_min, then log N / log n_max."""
        n = num_atoms.long().view(-1)
        idx = (n - int(self.hparams.n_min)).clamp(min=0)
        shifts = torch.arange(self.count_bits, device=n.device)
        bits = ((idx[:, None] >> shifts) & 1).float() * 2.0 - 1.0
        log_n = n.float().clamp(min=1).log() / math.log(max(int(self.hparams.n_max), 2))
        return torch.cat([bits, log_n[:, None]], dim=-1)

    def _energy_total_feature(self, batch) -> torch.Tensor:
        """Standardized DFT total energy, ``[B, 1]``.

        The cached target is per-atom energy. Total energy is that value times
        the crystal's atom count, which is how ``energy_total`` is stored in
        the ODAC CSV.
        """
        if self.scaler is None:
            raise RuntimeError("property scaler has not been attached")
        y = batch.y
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        self.scaler.match_device(y)
        e_per = self.scaler.inverse_transform(y).view(-1)
        e_tot = e_per * batch.num_atoms.to(dtype=e_per.dtype, device=e_per.device).view(-1)
        feat = (e_tot - self.energy_total_mean) / self.energy_total_std.clamp_min(1e-6)
        return feat.unsqueeze(-1)

    def _raw_energy_total(self, batch) -> torch.Tensor:
        """Total energy in eV, ``[B]``. Prefers the dataset field, else per-atom × N."""
        raw = batch.get("energy_total") if hasattr(batch, "get") else None
        if raw is not None:
            return raw.reshape(-1).float()
        if self.scaler is None:
            raise RuntimeError("property scaler has not been attached")
        y = batch.y
        if y.dim() == 1:
            y = y.unsqueeze(-1)
        self.scaler.match_device(y)
        e_per = self.scaler.inverse_transform(y).view(-1)
        return e_per * batch.num_atoms.to(dtype=e_per.dtype, device=e_per.device).view(-1)

    def _structure_input(
        self, z: torch.Tensor, prop_emb: torch.Tensor | None
    ) -> torch.Tensor:
        """Lattice and composition input. ``[z]`` or ``[z | Gaussian energy]``."""
        if self.energy_cond is None:
            return z
        if prop_emb is None:
            raise RuntimeError("prop_cond=energy_total requires the energy embedding")
        return torch.cat(
            [z, prop_emb.to(dtype=z.dtype, device=z.device)], dim=-1
        )

    def _n_head_input(self, z: torch.Tensor, n_cond_feat: torch.Tensor | None) -> torch.Tensor:
        if str(self.hparams.get("n_cond", "none")) != "energy_total":
            return z
        if n_cond_feat is None:
            raise RuntimeError("energy_total conditioning requires the energy feature")
        return torch.cat([z, n_cond_feat.to(dtype=z.dtype, device=z.device)], dim=-1)

    # ------------------------------------------------------------------ heads
    def heads(
        self,
        z: torch.Tensor,
        n_cond_feat: torch.Tensor | None = None,
        prop_emb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        z_n = self._n_head_input(z, n_cond_feat)
        z_s = self._structure_input(z, prop_emb)
        out = {
            "n_logits": self.n_head(z_n),
            "scaled_lattice": self.lattice_head(z_s),
            "composition_logits": self.composition_head(z_s),
        }
        if self.n_category_head is not None:
            out["n_cat_logits"] = self.n_category_head(z_n)
        return out

    def _n_bin_width(self) -> int:
        return int(self.hparams.n_bin_width)

    def _n_category_and_offset(self, num_atoms: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Map true N → (category, residual in [0, W-1])."""
        n_min = int(self.hparams.n_min)
        width = self._n_bin_width()
        idx = (num_atoms.long() - n_min).clamp(min=0)
        cat = (idx // width).clamp(max=self.n_categories - 1)
        offset = idx - cat * width
        return cat, offset

    def _n_range_log_probs(
        self, n_logits: torch.Tensor, *, n_min: int, n_max: int
    ) -> torch.Tensor:
        """Log p(k) for every integer k in [n_min, n_max] under bit Bernoullis."""
        n_bits = n_logits.shape[-1]
        idx = torch.arange(n_max - n_min + 1, device=n_logits.device)
        shifts = torch.arange(n_bits, device=n_logits.device)
        bits = ((idx[:, None] >> shifts) & 1).to(n_logits.dtype)
        return (
            F.logsigmoid(n_logits) @ bits.T
            + F.logsigmoid(-n_logits) @ (1.0 - bits).T
        )

    def _decode_offset(self, n_logits: torch.Tensor) -> torch.Tensor:
        """Decode bitwise residual in [0, W-1] (hierarchy) or full N (flat)."""
        if bool(self.hparams.n_hierarchy):
            o_min, o_max = 0, self._n_bin_width() - 1
        else:
            o_min = int(self.hparams.n_min)
            o_max = int(self.hparams.n_max)
        mode = self.hparams.n_decode
        if mode == "expectation":
            return bitwise_predict(n_logits, o_min, o_max).long()
        scores = self._n_range_log_probs(n_logits, n_min=o_min, n_max=o_max)
        if mode == "range_mode":
            return scores.argmax(dim=-1).long() + o_min
        if mode == "sample":
            return (
                torch.multinomial(scores.softmax(dim=-1), 1).squeeze(-1).long() + o_min
            )
        raise ValueError(f"unknown n_decode {mode!r}")

    def predict_num_atoms(
        self,
        n_logits: torch.Tensor,
        n_cat_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Atom count from bit logits (+ optional category logits if hierarchical).

        Flat: ``range_mode`` / ``sample`` / ``expectation`` over [n_min, n_max].
        Hierarchical: pick category, then residual in the bin → N.
        """
        n_min = int(self.hparams.n_min)
        n_max = int(self.hparams.n_max)
        if not bool(self.hparams.n_hierarchy):
            return self._decode_offset(n_logits).clamp(n_min, n_max)

        if n_cat_logits is None:
            raise ValueError("hierarchical N decode needs n_cat_logits")
        mode = self.hparams.n_decode
        if mode == "sample":
            cat = torch.multinomial(n_cat_logits.softmax(dim=-1), 1).squeeze(-1)
        else:
            cat = n_cat_logits.argmax(dim=-1)
        offset = self._decode_offset(n_logits)
        return (n_min + cat * self._n_bin_width() + offset).clamp(n_min, n_max)

    def predict_num_atoms_from_out(self, out: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.predict_num_atoms(out["n_logits"], out.get("n_cat_logits"))

    def on_fit_start(self) -> None:
        """Optional weight warm-start and N-head freeze (ablation stages).

        ``init_ckpt`` is applied only when ``ABL1_LOAD_INIT=1`` so a Stage-2
        walltime resume from ``last.ckpt`` is not overwritten by Stage-1 weights.
        """
        init_ckpt = self.hparams.get("init_ckpt")
        load_init = os.environ.get("ABL1_LOAD_INIT", "").strip() in {
            "1", "true", "True", "yes", "YES",
        }
        if init_ckpt and load_init:
            path = Path(str(init_ckpt))
            if not path.is_file():
                raise FileNotFoundError(f"model.init_ckpt not found: {path}")
            payload = torch.load(path, map_location=self.device, weights_only=False)
            state = (
                payload["state_dict"]
                if isinstance(payload, dict) and "state_dict" in payload
                else payload
            )
            own = self.state_dict()
            filtered = {}
            skipped_shape = 0
            for key, value in state.items():
                if key not in own or not torch.is_tensor(value):
                    continue
                if own[key].shape != value.shape:
                    skipped_shape += 1
                    continue
                filtered[key] = value
            missing, unexpected = self.load_state_dict(filtered, strict=False)
            rank_zero_info(
                f"Loaded init_ckpt={path} "
                f"(missing={len(missing)} unexpected={len(unexpected)} "
                f"skipped_shape={skipped_shape})"
            )
        if bool(self.hparams.get("freeze_n_head", False)):
            for param in self.n_head.parameters():
                param.requires_grad = False
            if self.n_category_head is not None:
                for param in self.n_category_head.parameters():
                    param.requires_grad = False
            rank_zero_info("Froze n_head parameters (freeze_n_head=true)")

    def composition_counts(
        self,
        composition_logits: torch.Tensor,
        num_atoms: torch.Tensor,
        *,
        posterior: bool = False,
        metal_mode: str | None = None,
        metal_topk: int | None = None,
        min_quota: float | None = None,
    ) -> torch.Tensor:
        """``[B, 100]`` integer element counts summing to each N.

        The metal mode (``top1`` / ``sample``) first moves the probability of
        the ``topk`` most likely metals (0 = all) onto one of them (most
        likely, or drawn in proportion) and guarantees it at least one atom,
        while the other metals are dropped: the head spreads a small
        background over all ~80 metals, which would inflate the count if it
        were pooled too. Elements whose expected count p * N is then below
        ``min_quota`` are dropped before largest-remainder apportionment;
        otherwise every ~1% tail element wins a leftover atom.

        ``posterior=True`` (z encoded from a real crystal, i.e. Part B
        training sources) uses ``posterior_metal_*``; sampled z (generation)
        uses ``composition_metal_*``. Explicit arguments override both.
        """
        hp = self.hparams
        prefix = "posterior" if posterior else "composition"
        if metal_mode is None:
            metal_mode = hp[f"{prefix}_metal_mode"]
        if metal_topk is None:
            metal_topk = hp[f"{prefix}_metal_topk"]
        if min_quota is None:
            min_quota = hp.composition_min_quota
        min_quota = float(min_quota)
        probs = F.softmax(composition_logits.float(), dim=-1)
        if metal_mode not in ("none", "top1", "sample"):
            raise ValueError(f"unknown metal mode {metal_mode!r}")
        metals = METAL_INDICES.to(probs.device)
        topk = int(metal_topk)
        topk = len(metals) if topk <= 0 else min(topk, len(metals))
        counts = []
        for p, n_t in zip(probs, num_atoms):
            n = int(n_t)
            metal = None
            if metal_mode != "none":
                top_p, top_i = p[metals].topk(topk)
                pick = (
                    torch.multinomial(top_p, 1)[0]
                    if metal_mode == "sample"
                    else 0
                )
                metal = metals[top_i[pick]]
                p = p.clone()
                p[metals] = 0.0
                p[metal] = top_p.sum()
            if min_quota > 0:
                keep = p * n >= min_quota
                keep[p.argmax()] = True
                if metal is not None:
                    keep[metal] = True
                p = p * keep
            c = _largest_remainder_counts(p, n)
            if metal is not None and c[metal] == 0 and n > 1:
                c[c.argmax()] -= 1
                c[metal] = 1
            counts.append(c)
        return torch.stack(counts)

    def composition_to_atom_types(
        self,
        composition_logits: torch.Tensor,
        num_atoms: torch.Tensor,
        *,
        posterior: bool = False,
    ) -> torch.Tensor:
        """Atomic numbers ``[sum N]`` grouped by element within each crystal."""
        counts = self.composition_counts(
            composition_logits, num_atoms, posterior=posterior
        )
        elements = torch.arange(1, counts.shape[-1] + 1, device=counts.device)
        return torch.cat([torch.repeat_interleave(elements, c) for c in counts])

    @torch.no_grad()
    def predict_sources(
        self,
        z: torch.Tensor,
        num_atoms: torch.Tensor | None = None,
        *,
        posterior: bool = False,
        prop_emb: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Decode z into flow t=0 sources.

        ``num_atoms=None`` uses the predicted atom count (generation); pass the
        true count during Part B training so source/target atoms pair up.
        ``posterior=True`` when z encodes a real crystal (composition decode
        settings differ, see ``composition_counts``).
        ``prop_emb`` is the Gaussian total-energy vector when ``prop_cond``
        is ``energy_total``. The atom-count head does not read it.
        """
        if self.lattice_scaler is None:
            raise RuntimeError("lattice_scaler has not been attached")
        out = self.heads(z, prop_emb=prop_emb)
        if num_atoms is None:
            num_atoms = self.predict_num_atoms_from_out(out)
        num_atoms = num_atoms.to(device=z.device, dtype=torch.long)
        flow_lattice = global_head_lattice_to_flow_source(
            out["scaled_lattice"],
            num_atoms,
            self.lattice_scaler,
            lattice_scale_method=self.lattice_scale_method,
            clamp_for_matrix=True,
        )
        atom_types = self.composition_to_atom_types(
            out["composition_logits"], num_atoms, posterior=posterior
        )
        return {
            "num_atoms": num_atoms,
            "lattice": flow_lattice,
            "atom_types": atom_types,
            "composition_logits": out["composition_logits"],
        }

    # ------------------------------------------------------------------ losses
    def _lattice_target(self, batch, reference: torch.Tensor) -> torch.Tensor:
        if batch.get("scaled_lattice") is not None:
            return batch.scaled_lattice.to(
                device=reference.device, dtype=reference.dtype
            )
        lengths = batch.lengths
        if self.lattice_scale_method == "scale_length":
            lengths = lengths / batch.num_atoms.view(-1, 1).float().pow(1.0 / 3.0)
        target = torch.cat([lengths, batch.angles], dim=-1)
        self.lattice_scaler.match_device(reference)
        return self.lattice_scaler.transform(target)

    def _beta_effective(self) -> float:
        warmup = int(self.hparams.kl_warmup_epochs)
        if warmup <= 0 or self._trainer is None:
            return float(self.hparams.beta)
        epoch = int(self.trainer.current_epoch)
        return float(self.hparams.beta) * min(1.0, (epoch + 1) / warmup)

    def _losses(self, batch, z, mu, logvar, out, *, beta: float):
        # Same N objective on every split (paper 2^i bit weighting) so train
        # and val losses are comparable; n_nll is the paper's unweighted eval
        # NLL. Normalising the weights by n_bits / (2^n_bits - 1) keeps the
        # term on the unweighted-BCE scale, so cost_natom balances against the
        # lattice / composition costs as configured.
        # Hierarchical: CE on band + bitwise on residual in [0, W-1].
        if bool(self.hparams.n_hierarchy):
            cat_t, offset_t = self._n_category_and_offset(batch.num_atoms)
            n_cat_loss = F.cross_entropy(out["n_cat_logits"], cat_t)
            n_kwargs = dict(n_min=0, n_max=self._n_bin_width() - 1)
            n_result = compute_n_loss(
                self.hparams.n_loss, out["n_logits"], offset_t,
                train=True, **n_kwargs,
            )
            n_loss = n_result.loss.mean()
            n_nll = n_loss
            if self.hparams.n_loss == "bitwise":
                n_bits = int(out["n_logits"].shape[-1])
                if self.hparams.normalize_bit_weights:
                    n_loss = n_loss * n_bits / float(2**n_bits - 1)
                n_nll = compute_n_loss(
                    self.hparams.n_loss, out["n_logits"], offset_t,
                    train=False, **n_kwargs,
                ).loss.mean()
            n_pred = self.predict_num_atoms(out["n_logits"], out["n_cat_logits"])
            # Teacher-forced category for a cleaner residual accuracy signal.
            n_pred_oracle_cat = (
                int(self.hparams.n_min)
                + cat_t * self._n_bin_width()
                + n_result.n_pred.long()
            ).clamp(int(self.hparams.n_min), int(self.hparams.n_max))
            n_cat_accuracy = (out["n_cat_logits"].argmax(-1) == cat_t).float().mean()
        else:
            n_cat_loss = out["n_logits"].sum() * 0.0
            n_kwargs = dict(n_min=self.hparams.n_min, n_max=self.hparams.n_max)
            n_result = compute_n_loss(
                self.hparams.n_loss, out["n_logits"], batch.num_atoms,
                train=True, **n_kwargs,
            )
            n_loss = n_result.loss.mean()
            n_nll = n_loss
            if self.hparams.n_loss == "bitwise":
                n_bits = int(out["n_logits"].shape[-1])
                if self.hparams.normalize_bit_weights:
                    n_loss = n_loss * n_bits / float(2**n_bits - 1)
                n_nll = compute_n_loss(
                    self.hparams.n_loss, out["n_logits"], batch.num_atoms,
                    train=False, **n_kwargs,
                ).loss.mean()
            n_pred = n_result.n_pred
            n_pred_oracle_cat = n_pred
            n_cat_accuracy = torch.ones((), device=z.device)

        lattice_loss = F.mse_loss(
            out["scaled_lattice"],
            self._lattice_target(batch, out["scaled_lattice"]),
        )
        per_atom_logits = out["composition_logits"].repeat_interleave(
            batch.num_atoms, dim=0
        )
        comp_target = (batch.atom_types.long() - 1).clamp(0, 99)
        per_atom_ce = F.cross_entropy(
            per_atom_logits, comp_target, reduction="none"
        )
        composition_loss = scatter(per_atom_ce, batch.batch, reduce="mean").mean()
        kld_loss = torch.mean(
            -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
        )
        loss = (
            self.hparams.cost_natom * n_loss
            + float(self.hparams.get("cost_n_category", 0.0)) * n_cat_loss
            + self.hparams.cost_lattice * lattice_loss
            + self.hparams.cost_composition * composition_loss
            + beta * kld_loss
        )
        return {
            "loss": loss,
            "n_loss": n_loss,
            "n_nll": n_nll,
            "n_cat_loss": n_cat_loss,
            "lattice_loss": lattice_loss,
            "composition_loss": composition_loss,
            "kld_loss": kld_loss,
            "n_accuracy": (n_pred == batch.num_atoms).float().mean(),
            "n_accuracy_oracle_cat": (n_pred_oracle_cat == batch.num_atoms).float().mean(),
            "n_cat_accuracy": n_cat_accuracy,
            "composition_top1": (
                per_atom_logits.argmax(dim=-1) == comp_target
            ).float().mean(),
        }

    @torch.no_grad()
    def _diagnostics(self, batch, out) -> dict[str, torch.Tensor]:
        """Physical lattice MAE and exact-composition rate (true N)."""
        lengths, angles = scaled_global_lattice_to_physical(
            out["scaled_lattice"],
            batch.num_atoms,
            self.lattice_scaler,
            lattice_scale_method=self.lattice_scale_method,
        )
        per_atom_logits = out["composition_logits"].repeat_interleave(
            batch.num_atoms, dim=0
        )
        probs = F.softmax(per_atom_logits, dim=-1)
        target = (batch.atom_types.long() - 1).clamp(0, 99)
        exact = []
        offset = 0
        for n_tensor in batch.num_atoms:
            n = int(n_tensor.item())
            pred_counts = _largest_remainder_counts(probs[offset], n)
            true_counts = torch.bincount(target[offset : offset + n], minlength=100)
            exact.append(bool(torch.equal(pred_counts, true_counts)))
            offset += n
        return {
            "lattice_mae_lengths": (lengths - batch.lengths).abs().mean(),
            "lattice_mae_angles": (angles - batch.angles).abs().mean(),
            "composition_exact": torch.tensor(
                exact, dtype=torch.float32, device=lengths.device
            ).mean(),
        }

    def _step_is_sane(self, tensors, losses) -> bool:
        for tensor in tensors:
            if not torch.isfinite(tensor).all():
                return False
        for value in losses.values():
            if torch.is_tensor(value) and not torch.isfinite(value).all():
                return False
        return float(losses["loss"].detach()) <= float(self.hparams.max_sane_loss)

    def _paper_features(self, batch) -> torch.Tensor:
        """``[B, 385]``: pooled UMA concatenated with standardized energy_total."""
        pooled = self._pool_nodes(batch)
        energy = self._energy_total_feature(batch).to(dtype=pooled.dtype, device=pooled.device)
        return torch.cat([pooled, energy], dim=-1)

    def _shared_step(self, batch, prefix: str):
        arch = str(self.hparams.get("n_arch", "vae"))
        if arch in {"paper", "direct"}:
            features = (
                self._paper_features(batch) if arch == "paper" else self._pool_nodes(batch)
            )
            out = {
                "n_logits": self.n_head(features),
                "scaled_lattice": features.new_zeros(features.shape[0], 6),
                "composition_logits": features.new_zeros(features.shape[0], 100),
            }
            if self.n_category_head is not None:
                out["n_cat_logits"] = self.n_category_head(features)
            # No reparameterization and no KL. Placeholders keep the loss API.
            z = features.new_zeros(features.shape[0], int(self.hparams.latent_dim))
            mu = torch.zeros_like(z)
            logvar = torch.zeros_like(z)
            beta = 0.0
        else:
            z, mu, logvar = self.encode(batch)
            n_cond_feat = None
            if str(self.hparams.get("n_cond", "none")) == "energy_total":
                n_cond_feat = self._energy_total_feature(batch)
            prop_emb = None
            if self.energy_cond is not None:
                prop_emb = self.energy_cond(self._raw_energy_total(batch))
            out = self.heads(z, n_cond_feat, prop_emb=prop_emb)
            # Validation uses the training objective at the full beta, so early
            # stopping compares epochs on one objective while the KL warms up.
            beta = self._beta_effective() if prefix == "train" else float(self.hparams.beta)
        losses = self._losses(batch, z, mu, logvar, out, beta=beta)
        if not self._step_is_sane((z, mu, logvar, *out.values()), losses):
            self.log(
                f"{prefix}_nonfinite_skipped",
                torch.ones((), device=self.device),
                on_step=False,
                on_epoch=True,
                batch_size=batch.num_graphs,
            )
            return None
        if prefix != "train" and str(self.hparams.get("n_arch", "vae")) == "vae":
            losses.update(self._diagnostics(batch, out))
        else:
            losses["beta"] = torch.tensor(beta, device=self.device)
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

    def on_before_optimizer_step(self, optimizer):
        for param in self.parameters():
            grad = param.grad
            if grad is not None and not torch.isfinite(grad).all():
                optimizer.zero_grad(set_to_none=True)
                self.log(
                    "train_nonfinite_grad_skipped",
                    torch.ones((), device=self.device),
                    on_step=True,
                    on_epoch=True,
                )
                return

    @torch.no_grad()
    def sample_latent(
        self,
        num_samples: int,
        latent_stats: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """z from N(0, I) or from a Gaussian fitted to training-set mu."""
        latent_dim = int(self.hparams.latent_dim)
        eps = torch.randn(num_samples, latent_dim, device=self.device)
        if latent_stats is None:
            return eps
        mean = latent_stats["mean"].to(self.device)
        chol = latent_stats["chol"].to(self.device)
        return mean + eps @ chol.T
