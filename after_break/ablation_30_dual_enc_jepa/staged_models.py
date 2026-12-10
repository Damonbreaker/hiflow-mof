"""Stage A/B/C modules for Ab30 curriculum."""
from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
A27 = HERE.parent / "ablation_27_chunk_flow"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A29))
sys.path.insert(0, str(A27))

from moformer_encoder import DecodeHeads, MoformerEncoder  # noqa: E402
from mofid_model import Vocab  # noqa: E402
from staged_common import decode_batch, recipe_ce  # noqa: E402


class YCondition(nn.Module):
    """Continuous property conditioning: raw y + Fourier + soft Gaussian RBF."""

    def __init__(self, d_model: int, n_rbf: int = 32, n_fourier: int = 8, rbf_width: float = 0.35):
        super().__init__()
        self.n_rbf = n_rbf
        self.n_fourier = n_fourier
        self.rbf_width = rbf_width
        in_dim = 1 + 2 * n_fourier + n_rbf
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        y = y.view(-1, 1)
        # Fourier features of continuous (standardized) y
        freqs = (2.0 ** torch.arange(self.n_fourier, device=y.device, dtype=y.dtype)) * torch.pi
        fy = torch.cat([torch.sin(y * freqs), torch.cos(y * freqs)], dim=-1)
        centers = torch.linspace(-3, 3, self.n_rbf, device=y.device, dtype=y.dtype)
        rbf = torch.exp(-((y - centers) ** 2) / (2 * self.rbf_width**2))
        return self.mlp(torch.cat([y, fy, rbf], dim=-1))


class JEPAPredictor(nn.Module):
    def __init__(self, d_model: int, hidden: int = 768, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * d_model, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(self, z_ctx: torch.Tensor, y_emb: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z_ctx, y_emb], dim=-1))


class PropertyHead(nn.Module):
    """CDVAE-style F(z): embedding → standardized property."""

    def __init__(self, d_model: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).squeeze(-1)


class Bridge(nn.Module):
    def __init__(self, d_model: int, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.SiLU(),
            nn.LayerNorm(hidden),
            nn.Linear(hidden, d_model),
            nn.LayerNorm(d_model),
        )
        # near-identity init on last linear
        nn.init.zeros_(self.net[-2].weight)
        nn.init.zeros_(self.net[-2].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return z + self.net(z)


# ----- Goal 2 classify (legacy 3-head; kept for CombinedInverse) -----
class Goal2Classify(nn.Module):
    def __init__(
        self,
        vocab: Vocab,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 6,
        d_hid: int = 512,
        max_length: int = 48,
        pretrained: str | Path | None = None,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.enc = MoformerEncoder(
            d_model=d_model,
            nhead=nhead,
            d_hid=d_hid,
            nlayers=nlayers,
            max_length=max_length,
            pretrained=pretrained,
            freeze=False,
        )
        self.decode = DecodeHeads(d_model, vocab.n_metal, vocab.n_linker, vocab.n_topo)

    def forward_loss(self, true_tok, metal_idx, linker_idx, topo_idx, w_m, w_l, w_t):
        z = self.enc.forward_tokens(true_tok)
        logits = self.decode(z)
        loss = recipe_ce(logits, metal_idx, linker_idx, topo_idx, w_m, w_l, w_t)
        return {"loss": loss, "z": z}

    @torch.no_grad()
    def predict(self, true_tok):
        return decode_batch(self.decode, self.vocab, self.enc.forward_tokens(true_tok))

    def bundle(self) -> dict[str, Any]:
        return {
            "stage": "goal2_classify",
            "vocab": self.vocab.to_dict(),
            "d_model": self.d_model,
            "max_length": self.enc.max_length,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load(cls, path, map_location="cpu") -> "Goal2Classify":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        m = cls(
            vocab,
            d_model=int(blob.get("d_model", 512)),
            max_length=int(blob.get("max_length", 48)),
            pretrained=None,
        )
        m.load_state_dict(blob["state_dict"], strict=True)
        return m


# backward-compatible alias for CombinedInverse
Goal2Decoder = Goal2Classify


class CondMOFidGPT(nn.Module):
    """MOFGPT-style causal decoder: condition on embedding z, generate MOFid tokens."""

    def __init__(
        self,
        ntoken: int,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 4,
        d_hid: int = 1024,
        dropout: float = 0.1,
        max_length: int = 64,
    ):
        super().__init__()
        import math

        self.d_model = d_model
        self.max_length = int(max_length)
        self.tok_emb = nn.Embedding(ntoken, d_model)
        self.pos_emb = nn.Embedding(self.max_length + 1, d_model)
        self.z_proj = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_hid,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, ntoken, bias=False)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        nn.init.normal_(self.head.weight, std=0.02)
        for m in self.z_proj:
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)
        self._scale = math.sqrt(d_model)

    def _causal_mask(self, t: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((t, t), float("-inf"), device=device), diagonal=1)

    def forward(self, z: torch.Tensor, tok_in: torch.Tensor) -> torch.Tensor:
        """z: (B,D), tok_in: (B,T) → logits (B,T,V) aligned with tok_in (next-token)."""
        b, t = tok_in.shape
        z_tok = self.z_proj(z).unsqueeze(1) * self._scale
        pos = torch.arange(1, t + 1, device=tok_in.device).clamp(max=self.max_length)
        x = self.tok_emb(tok_in) * self._scale + self.pos_emb(pos).unsqueeze(0)
        x = torch.cat([z_tok + self.pos_emb.weight[0].view(1, 1, -1), x], dim=1)
        mask = self._causal_mask(t + 1, tok_in.device)
        h = self.ln(self.blocks(x, mask=mask))
        return self.head(h[:, 1:, :])


class RecipeEncoder(nn.Module):
    """Small transformer encoder over RecipeTokenizer ids → CLS embedding."""

    def __init__(
        self,
        ntoken: int,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 3,
        d_hid: int = 1024,
        dropout: float = 0.1,
        max_length: int = 32,
        pad_id: int = 0,
    ):
        super().__init__()
        import math

        self.d_model = d_model
        self.pad_id = pad_id
        self.tok_emb = nn.Embedding(ntoken, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_length, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_hid,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=nlayers)
        self.ln = nn.LayerNorm(d_model)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self._scale = math.sqrt(d_model)

    def forward(self, tok: torch.Tensor) -> torch.Tensor:
        b, t = tok.shape
        pos = torch.arange(t, device=tok.device).unsqueeze(0).expand(b, -1)
        x = self.tok_emb(tok) * self._scale + self.pos_emb(pos)
        key_pad = tok.eq(self.pad_id)
        h = self.ln(self.blocks(x, src_key_padding_mask=key_pad))
        return h[:, 0, :]


class Goal2AR(nn.Module):
    """MOFGPT-style: encode recipe tokens → z → autoregressive MOFid/LEMO string."""

    def __init__(
        self,
        vocab: Vocab,
        recipe_tok: Any,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers_enc: int = 3,
        nlayers_dec: int = 4,
        d_hid: int = 512,
        max_length: int = 32,
        freeze_enc: bool = False,
        pretrained: str | Path | None = None,  # unused; API compat
    ):
        super().__init__()
        self.vocab = vocab
        self.recipe_tok = recipe_tok
        self.d_model = d_model
        self.max_length = int(max_length)
        self.freeze_enc = bool(freeze_enc)
        self.nlayers_enc = int(nlayers_enc)
        self.nlayers_dec = int(nlayers_dec)
        self.pad_id = recipe_tok.pad_id
        self.cls_id = recipe_tok.cls_id
        self.sep_id = recipe_tok.sep_id
        self.enc = RecipeEncoder(
            recipe_tok.vocab_size,
            d_model=d_model,
            nhead=nhead,
            nlayers=nlayers_enc,
            d_hid=max(d_hid * 2, 1024),
            max_length=max_length,
            pad_id=self.pad_id,
        )
        if freeze_enc:
            for p in self.enc.parameters():
                p.requires_grad_(False)
        self.dec = CondMOFidGPT(
            recipe_tok.vocab_size,
            d_model=d_model,
            nhead=nhead,
            nlayers=nlayers_dec,
            d_hid=max(d_hid * 2, 1024),
            max_length=max_length,
        )

    def param_groups(self, lr_enc: float, lr_dec: float, weight_decay: float = 0.01):
        groups = [
            {
                "params": [p for p in self.dec.parameters() if p.requires_grad],
                "lr": lr_dec,
                "weight_decay": weight_decay,
            }
        ]
        enc_params = [p for p in self.enc.parameters() if p.requires_grad]
        if enc_params:
            groups.append({"params": enc_params, "lr": lr_enc, "weight_decay": weight_decay})
        return groups

    def decode_ce(self, z: torch.Tensor, recipe_tok: torch.Tensor) -> torch.Tensor:
        tok_in = recipe_tok[:, :-1]
        tgt = recipe_tok[:, 1:]
        logits = self.dec(z, tok_in)
        return F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=self.pad_id,
        )

    def forward_loss(self, true_tok: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.enc(true_tok)
        tok_in = true_tok[:, :-1]
        tgt = true_tok[:, 1:]
        logits = self.dec(z, tok_in)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=self.pad_id,
        )
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            mask = tgt != self.pad_id
            token_acc = (pred.eq(tgt) & mask).float().sum() / mask.float().sum().clamp(min=1.0)
        return {"loss": loss, "z": z, "token_acc": token_acc}

    def forward_loss_from_z(
        self, z: torch.Tensor, recipe_tok: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """CE decode conditioned on an external z (e.g. LN(Moformer))."""
        tok_in = recipe_tok[:, :-1]
        tgt = recipe_tok[:, 1:]
        logits = self.dec(z, tok_in)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=self.pad_id,
        )
        with torch.no_grad():
            pred = logits.argmax(dim=-1)
            mask = tgt != self.pad_id
            token_acc = (pred.eq(tgt) & mask).float().sum() / mask.float().sum().clamp(min=1.0)
        return {"loss": loss, "z": z, "token_acc": token_acc}

    @torch.no_grad()
    def generate_from_z(
        self, z: torch.Tensor, *, max_new: int | None = None, temperature: float = 0.0
    ) -> torch.Tensor:
        b = z.size(0)
        device = z.device
        max_new = int(max_new or (self.max_length - 1))
        out = torch.full((b, 1), self.cls_id, dtype=torch.long, device=device)
        finished = torch.zeros(b, dtype=torch.bool, device=device)
        for _ in range(max_new - 1):
            logits = self.dec(z, out)[:, -1, :]
            if temperature and temperature > 1e-6:
                probs = F.softmax(logits / float(temperature), dim=-1)
                nxt = torch.multinomial(probs, 1).squeeze(-1)
            else:
                nxt = logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
            finished = finished | (nxt == self.sep_id)
            if bool(finished.all()):
                break
        if out.size(1) < self.max_length:
            pad = torch.full(
                (b, self.max_length - out.size(1)), self.pad_id, dtype=torch.long, device=device
            )
            out = torch.cat([out, pad], dim=1)
        else:
            out = out[:, : self.max_length]
            out[:, -1] = self.sep_id
        return out

    @torch.no_grad()
    def predict(self, true_tok: torch.Tensor) -> list[dict[str, Any]]:
        return self.predict_from_z(self.enc(true_tok))

    @torch.no_grad()
    def predict_from_z(self, z: torch.Tensor) -> list[dict[str, Any]]:
        gen = self.generate_from_z(z)
        out: list[dict[str, Any]] = []
        for i in range(gen.size(0)):
            mofid = self.recipe_tok.decode_ids(gen[i].tolist())
            metal, linker, topo = self.recipe_tok.parse_decoded(mofid)
            out.append(
                {
                    "mofid": mofid,
                    "metal_key": metal,
                    "linker_set": linker,
                    "topology": topo,
                }
            )
        return out

    def bundle(self, *, cond_space: str = "recipe") -> dict[str, Any]:
        return {
            "stage": "goal2_ar",
            "variant": "mofgpt_mof_cond" if cond_space == "mof" else "mofgpt_recipe_tok",
            "cond_space": cond_space,
            "vocab": self.vocab.to_dict(),
            "recipe_tok": self.recipe_tok.to_dict(),
            "d_model": self.d_model,
            "max_length": self.max_length,
            "nlayers_enc": self.nlayers_enc,
            "nlayers_dec": self.nlayers_dec,
            "freeze_enc": self.freeze_enc,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load(cls, path, map_location="cpu") -> "Goal2AR":
        from staged_common import RecipeTokenizer

        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        rtok = RecipeTokenizer.from_dict(blob["recipe_tok"])
        m = cls(
            vocab,
            rtok,
            d_model=int(blob.get("d_model", 512)),
            max_length=int(blob.get("max_length", 32)),
            nlayers_enc=int(blob.get("nlayers_enc", 3)),
            nlayers_dec=int(blob.get("nlayers_dec", 4)),
            freeze_enc=bool(blob.get("freeze_enc", False)),
        )
        m.load_state_dict(blob["state_dict"], strict=True)
        m.cond_space = str(blob.get("cond_space", "recipe"))
        return m


# ----- Goal 1: JEPA -----
class Goal1JEPA(nn.Module):
    """Complete Goal1 (I-JEPA + CDVAE latent refine):

    z_n = ContextEnc(neighbour)
    z'  = refine_z(z_n ; F, y*)     # optional, CDVAE-style (inference)
    ẑ   = Predictor(z', c(y))
    L   = smooth_L1(ẑ, LN(Teacher(true))) + w_prop · MSE(F(·), y)
    """

    def __init__(
        self,
        vocab: Vocab,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers: int = 6,
        d_hid: int = 512,
        max_length: int = 48,
        ema: float = 0.996,
        pred_hidden: int = 768,
        pred_dropout: float = 0.1,
        prop_hidden: int = 256,
        pretrained: str | Path | None = None,
    ):
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.ema = float(ema)
        self.pred_hidden = pred_hidden
        self.pred_dropout = pred_dropout
        self.prop_hidden = prop_hidden
        kw = dict(
            d_model=d_model,
            nhead=nhead,
            d_hid=d_hid,
            nlayers=nlayers,
            max_length=max_length,
            pretrained=pretrained,
            freeze=False,
        )
        self.ctx = MoformerEncoder(**kw)
        self.teacher = copy.deepcopy(self.ctx)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.y_cond = YCondition(d_model)
        self.predictor = JEPAPredictor(d_model, hidden=pred_hidden, dropout=pred_dropout)
        self.prop_head = PropertyHead(d_model, hidden=prop_hidden)

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        std = self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0
        return (y - self.vocab.y_mean) / std

    def param_groups(self, lr_ctx: float, lr_pred: float, weight_decay: float = 0.05):
        """Lower LR on context encoder vs predictor / y-cond / property head."""
        head_params = (
            list(self.y_cond.parameters())
            + list(self.predictor.parameters())
            + list(self.prop_head.parameters())
        )
        return [
            {
                "params": [p for p in self.ctx.parameters() if p.requires_grad],
                "lr": lr_ctx,
                "weight_decay": weight_decay,
            },
            {"params": head_params, "lr": lr_pred, "weight_decay": weight_decay},
        ]

    @torch.no_grad()
    def update_teacher(self, m: float | None = None):
        m = self.ema if m is None else float(m)
        self.ema = m
        for a, b in zip(self.teacher.parameters(), self.ctx.parameters()):
            a.data.mul_(m).add_(b.data, alpha=1.0 - m)

    def refine_z(
        self,
        z: torch.Tensor,
        y_std: torch.Tensor,
        *,
        steps: int = 20,
        lr: float = 0.05,
        trust: float = 0.25,
    ) -> torch.Tensor:
        """CDVAE-style: move embedding so F(z)→y*, stay near z0 (trust region)."""
        if steps <= 0:
            return z
        was_training = self.prop_head.training
        self.prop_head.eval()
        z0 = z.detach()
        z_opt = z0.clone().requires_grad_(True)
        y_tgt = y_std.detach().view(-1)
        for _ in range(int(steps)):
            pred = self.prop_head(z_opt)
            loss = F.mse_loss(pred, y_tgt) + float(trust) * F.mse_loss(z_opt, z0)
            (g,) = torch.autograd.grad(loss, z_opt, create_graph=False)
            z_opt = (z_opt - float(lr) * g).detach().requires_grad_(True)
        if was_training:
            self.prop_head.train()
        return z_opt.detach()

    def forward_loss(
        self,
        neigh_tok,
        true_tok,
        y,
        *,
        y_noise: float = 0.0,
        w_prop: float = 0.25,
        refine_steps: int = 0,
        refine_lr: float = 0.05,
        refine_trust: float = 0.25,
    ):
        y_std = self.standardize_y(y)
        y_std_clean = y_std
        if self.training and y_noise > 0:
            y_std = y_std + float(y_noise) * torch.randn_like(y_std)
        y_emb = self.y_cond(y_std)
        z_n = self.ctx.forward_tokens(neigh_tok)
        with torch.no_grad():
            z_t_raw = self.teacher.forward_tokens(true_tok)
            z_t = F.layer_norm(z_t_raw, (z_t_raw.size(-1),))

        z_in = z_n
        if refine_steps > 0:
            # stop-grad through ascent (features only); keeps train/infer stable
            with torch.enable_grad():
                z_in = self.refine_z(
                    z_n.detach(),
                    y_std_clean,
                    steps=refine_steps,
                    lr=refine_lr,
                    trust=refine_trust,
                )

        z_hat = self.predictor(z_in, y_emb)
        loss_jepa = F.smooth_l1_loss(z_hat, z_t)

        # F on teacher manifold (primary) + consistency on ẑ
        y_hat_t = self.prop_head(z_t.detach())
        y_hat_p = self.prop_head(z_hat)
        loss_prop = F.mse_loss(y_hat_t, y_std_clean) + 0.5 * F.mse_loss(y_hat_p, y_std_clean)
        loss = loss_jepa + float(w_prop) * loss_prop

        with torch.no_grad():
            cos = F.cosine_similarity(z_hat.float(), z_t.float(), dim=-1).mean()
            z_hat_norm = z_hat.float().norm(dim=-1).mean()
            z_t_norm = z_t.float().norm(dim=-1).mean()
            prop_mae = (y_hat_t - y_std_clean).abs().mean()
        return {
            "loss": loss,
            "loss_jepa": loss_jepa.detach(),
            "loss_prop": loss_prop.detach(),
            "z_hat": z_hat,
            "z_t": z_t,
            "cos": cos,
            "z_hat_norm": z_hat_norm,
            "z_t_norm": z_t_norm,
            "prop_mae": prop_mae,
        }

    def predict_z(
        self,
        neigh_tok,
        y,
        *,
        refine_steps: int = 0,
        refine_lr: float = 0.05,
        refine_trust: float = 0.25,
    ):
        y_std = self.standardize_y(y)
        y_emb = self.y_cond(y_std)
        with torch.no_grad():
            z_n = self.ctx.forward_tokens(neigh_tok)
        if refine_steps > 0:
            with torch.enable_grad():
                z_n = self.refine_z(
                    z_n, y_std, steps=refine_steps, lr=refine_lr, trust=refine_trust
                )
        with torch.no_grad():
            return self.predictor(z_n, y_emb)

    def bundle(self) -> dict[str, Any]:
        return {
            "stage": "goal1",
            "variant": "ijepa_cdvae_refine",
            "vocab": self.vocab.to_dict(),
            "d_model": self.d_model,
            "ema": self.ema,
            "pred_hidden": self.pred_hidden,
            "pred_dropout": self.pred_dropout,
            "prop_hidden": self.prop_hidden,
            "max_length": self.ctx.max_length,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load(cls, path, map_location="cpu") -> "Goal1JEPA":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        m = cls(
            vocab,
            d_model=int(blob.get("d_model", 512)),
            ema=float(blob.get("ema", 0.996)),
            max_length=int(blob.get("max_length", 48)),
            pred_hidden=int(blob.get("pred_hidden", 768)),
            pred_dropout=float(blob.get("pred_dropout", 0.1)),
            prop_hidden=int(blob.get("prop_hidden", 256)),
            pretrained=None,
        )
        # ijepa ckpts may lack prop_head; complete ckpts have it
        missing, unexpected = m.load_state_dict(blob["state_dict"], strict=False)
        if missing:
            print(f"  Goal1JEPA.load missing={list(missing)[:6]}...", flush=True)
        if unexpected:
            print(f"  Goal1JEPA.load unexpected={list(unexpected)[:6]}...", flush=True)
        return m


# ----- Goal 1 RECIPE: I-JEPA on ARC/LEMO RecipeEncoder (fixes Moformer ARC collapse) -----
class Goal1RecipeJEPA(nn.Module):
    """I-JEPA where ctx/teacher are RecipeEncoders (atomic m2/o1/topo).

    Moformer SMILES tokenization drops ``m`` from ``m2`` → collapsed z; this keeps
    LEMO/ARC codes intact and shares latent space with Goal2 CondGPT.
    """

    def __init__(
        self,
        vocab: Vocab,
        recipe_tok: Any,
        *,
        d_model: int = 512,
        nhead: int = 8,
        nlayers_enc: int = 3,
        d_hid: int = 512,
        ema: float = 0.996,
        pred_hidden: int = 768,
        pred_dropout: float = 0.1,
        prop_hidden: int = 256,
    ):
        super().__init__()
        self.vocab = vocab
        self.recipe_tok = recipe_tok
        self.d_model = d_model
        self.ema = float(ema)
        self.pred_hidden = pred_hidden
        self.pred_dropout = pred_dropout
        self.prop_hidden = prop_hidden
        self.nlayers_enc = int(nlayers_enc)
        self.encoder_kind = "recipe"
        self.max_length = int(recipe_tok.max_length)
        enc_kw = dict(
            ntoken=recipe_tok.vocab_size,
            d_model=d_model,
            nhead=nhead,
            nlayers=nlayers_enc,
            d_hid=max(d_hid * 2, 1024),
            max_length=self.max_length,
            pad_id=recipe_tok.pad_id,
        )
        self.ctx = RecipeEncoder(**enc_kw)
        self.teacher = copy.deepcopy(self.ctx)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        self.y_cond = YCondition(d_model)
        self.predictor = JEPAPredictor(d_model, hidden=pred_hidden, dropout=pred_dropout)
        self.prop_head = PropertyHead(d_model, hidden=prop_hidden)

    def encode(self, tok: torch.Tensor) -> torch.Tensor:
        return self.ctx(tok)

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        std = self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0
        return (y - self.vocab.y_mean) / std

    def param_groups(self, lr_ctx: float, lr_pred: float, weight_decay: float = 0.05):
        head_params = (
            list(self.y_cond.parameters())
            + list(self.predictor.parameters())
            + list(self.prop_head.parameters())
        )
        return [
            {
                "params": [p for p in self.ctx.parameters() if p.requires_grad],
                "lr": lr_ctx,
                "weight_decay": weight_decay,
            },
            {"params": head_params, "lr": lr_pred, "weight_decay": weight_decay},
        ]

    @torch.no_grad()
    def update_teacher(self, m: float | None = None):
        m = self.ema if m is None else float(m)
        self.ema = m
        for a, b in zip(self.teacher.parameters(), self.ctx.parameters()):
            a.data.mul_(m).add_(b.data, alpha=1.0 - m)

    def refine_z(
        self,
        z: torch.Tensor,
        y_std: torch.Tensor,
        *,
        steps: int = 20,
        lr: float = 0.05,
        trust: float = 0.25,
    ) -> torch.Tensor:
        if steps <= 0:
            return z
        was_training = self.prop_head.training
        self.prop_head.eval()
        z0 = z.detach()
        z_opt = z0.clone().requires_grad_(True)
        y_tgt = y_std.detach().view(-1)
        for _ in range(int(steps)):
            pred = self.prop_head(z_opt)
            loss = F.mse_loss(pred, y_tgt) + float(trust) * F.mse_loss(z_opt, z0)
            (g,) = torch.autograd.grad(loss, z_opt, create_graph=False)
            z_opt = (z_opt - float(lr) * g).detach().requires_grad_(True)
        if was_training:
            self.prop_head.train()
        return z_opt.detach()

    def forward_loss(
        self,
        neigh_tok,
        true_tok,
        y,
        *,
        y_noise: float = 0.0,
        w_prop: float = 0.25,
        refine_steps: int = 0,
        refine_lr: float = 0.05,
        refine_trust: float = 0.25,
    ):
        y_std = self.standardize_y(y)
        y_std_clean = y_std
        if self.training and y_noise > 0:
            y_std = y_std + float(y_noise) * torch.randn_like(y_std)
        y_emb = self.y_cond(y_std)
        z_n = self.ctx(neigh_tok)
        with torch.no_grad():
            z_t_raw = self.teacher(true_tok)
            z_t = F.layer_norm(z_t_raw, (z_t_raw.size(-1),))

        z_in = z_n
        if refine_steps > 0:
            with torch.enable_grad():
                z_in = self.refine_z(
                    z_n.detach(),
                    y_std_clean,
                    steps=refine_steps,
                    lr=refine_lr,
                    trust=refine_trust,
                )

        z_hat = self.predictor(z_in, y_emb)
        loss_jepa = F.smooth_l1_loss(z_hat, z_t)
        y_hat_t = self.prop_head(z_t.detach())
        y_hat_p = self.prop_head(z_hat)
        loss_prop = F.mse_loss(y_hat_t, y_std_clean) + 0.5 * F.mse_loss(y_hat_p, y_std_clean)
        # VicReg-style variance: stop ẑ from collapsing to a constant
        zh_n = F.layer_norm(z_hat, (z_hat.size(-1),))
        z_std = zh_n.float().std(dim=0).mean()
        loss_var = F.relu(1.0 - z_std)
        # In-batch InfoNCE: ẑ_i must match its own teacher, not the batch mean
        zh = F.normalize(z_hat.float(), dim=-1)
        zt = F.normalize(z_t.float(), dim=-1)
        logits = zh @ zt.t() / 0.1
        labels = torch.arange(zh.size(0), device=zh.device)
        loss_nce = F.cross_entropy(logits, labels)
        loss = loss_jepa + float(w_prop) * loss_prop + 0.05 * loss_var + 0.1 * loss_nce

        with torch.no_grad():
            cos = F.cosine_similarity(z_hat.float(), z_t.float(), dim=-1).mean()
            z_hat_norm = z_hat.float().norm(dim=-1).mean()
            z_t_norm = z_t.float().norm(dim=-1).mean()
            prop_mae = (y_hat_t - y_std_clean).abs().mean()
        return {
            "loss": loss,
            "loss_jepa": loss_jepa.detach(),
            "loss_prop": loss_prop.detach(),
            "z_hat": z_hat,
            "z_t": z_t,
            "cos": cos,
            "z_hat_norm": z_hat_norm,
            "z_t_norm": z_t_norm,
            "prop_mae": prop_mae,
        }

    def predict_z(
        self,
        neigh_tok,
        y,
        *,
        refine_steps: int = 0,
        refine_lr: float = 0.05,
        refine_trust: float = 0.25,
    ):
        y_std = self.standardize_y(y)
        y_emb = self.y_cond(y_std)
        with torch.no_grad():
            z_n = self.ctx(neigh_tok)
        if refine_steps > 0:
            with torch.enable_grad():
                z_n = self.refine_z(
                    z_n, y_std, steps=refine_steps, lr=refine_lr, trust=refine_trust
                )
        with torch.no_grad():
            return self.predictor(z_n, y_emb)

    def bundle(self) -> dict[str, Any]:
        return {
            "stage": "goal1",
            "variant": "ijepa_recipe_encoder",
            "encoder_kind": "recipe",
            "vocab": self.vocab.to_dict(),
            "recipe_tok": self.recipe_tok.to_dict(),
            "d_model": self.d_model,
            "ema": self.ema,
            "pred_hidden": self.pred_hidden,
            "pred_dropout": self.pred_dropout,
            "prop_hidden": self.prop_hidden,
            "max_length": self.max_length,
            "nlayers_enc": self.nlayers_enc,
            "state_dict": self.state_dict(),
        }

    @classmethod
    def load(cls, path, map_location="cpu") -> "Goal1RecipeJEPA":
        from staged_common import RecipeTokenizer

        blob = torch.load(path, map_location=map_location, weights_only=False)
        if str(blob.get("encoder_kind", blob.get("variant", ""))) not in (
            "recipe",
            "ijepa_recipe_encoder",
        ) and "recipe_tok" not in blob:
            raise ValueError(f"{path} is not a recipe Goal1 ckpt (got {blob.get('variant')})")
        vocab = Vocab.from_dict(blob["vocab"])
        rtok = RecipeTokenizer.from_dict(blob["recipe_tok"])
        m = cls(
            vocab,
            rtok,
            d_model=int(blob.get("d_model", 512)),
            ema=float(blob.get("ema", 0.996)),
            pred_hidden=int(blob.get("pred_hidden", 768)),
            pred_dropout=float(blob.get("pred_dropout", 0.1)),
            prop_hidden=int(blob.get("prop_hidden", 256)),
            nlayers_enc=int(blob.get("nlayers_enc", 3)),
        )
        missing, unexpected = m.load_state_dict(blob["state_dict"], strict=False)
        if missing:
            print(f"  Goal1RecipeJEPA.load missing={list(missing)[:6]}...", flush=True)
        if unexpected:
            print(f"  Goal1RecipeJEPA.load unexpected={list(unexpected)[:6]}...", flush=True)
        return m


# ----- Goal 1 LatentTranslator: frozen Goal2.enc → Δz(y) → frozen Goal2.dec -----
class ResidualTranslator(nn.Module):
    """z_hat = z_n + MLP([z_n, y_emb]); last layer zero-init → identity at start."""

    def __init__(self, d_model: int, hidden: int = 768, dropout: float = 0.1):
        super().__init__()
        self.net = JEPAPredictor(d_model, hidden=hidden, dropout=dropout)
        nn.init.zeros_(self.net.net[-1].weight)
        nn.init.zeros_(self.net.net[-1].bias)

    def forward(self, z_n: torch.Tensor, y_emb: torch.Tensor) -> torch.Tensor:
        return z_n + self.net(z_n, y_emb)


class Goal1LatentTranslator(nn.Module):
    """neighbour + y → frozen goal2.enc → translator → raw z_hat in goal2.enc space.

    Targets are raw ``goal2.enc(true)`` (NO LayerNorm). Frozen ``goal2.dec`` CE
    pulls z_hat into the exact decoding basin Goal2 was trained on.
    """

    def __init__(
        self,
        goal2: Goal2AR,
        *,
        pred_hidden: int = 768,
        pred_dropout: float = 0.1,
        w_ce: float = 1.0,
        w_cos: float = 1.0,
    ):
        super().__init__()
        self.goal2 = goal2
        for p in self.goal2.parameters():
            p.requires_grad_(False)
        self.goal2.eval()
        self.vocab = goal2.vocab
        self.recipe_tok = goal2.recipe_tok
        self.d_model = goal2.d_model
        self.max_length = goal2.max_length
        self.pred_hidden = pred_hidden
        self.pred_dropout = pred_dropout
        self.w_ce = float(w_ce)
        self.w_cos = float(w_cos)
        self.encoder_kind = "goal2_frozen"
        self.ema = 1.0  # no EMA teacher
        self.use_delta_y = True  # condition on [y*, y_n, Δy]
        self.y_cond = YCondition(self.d_model)
        # fuse [emb(y*), emb(y_n), emb(Δy)] → d_model; init ≈ emb(y*) so
        # y_neigh=None (Δy=0) matches the old single-y translator at step 0
        self.y_fuse = nn.Linear(3 * self.d_model, self.d_model)
        with torch.no_grad():
            self.y_fuse.weight.zero_()
            self.y_fuse.weight[:, : self.d_model].copy_(torch.eye(self.d_model))
            self.y_fuse.bias.zero_()
        self.predictor = ResidualTranslator(
            self.d_model, hidden=pred_hidden, dropout=pred_dropout
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # keep Goal2 frozen + eval for BN/Dropout determinism
        self.goal2.eval()
        return self

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        std = self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0
        return (y - self.vocab.y_mean) / std

    def embed_y(self, y: torch.Tensor, y_neigh: torch.Tensor | None = None) -> torch.Tensor:
        """y*, y_n, Δy = y*-y_n (all standardized). y_neigh=None → y_n=y*, Δy=0."""
        y_t = self.standardize_y(y)
        if y_neigh is None:
            y_n = y_t
        else:
            y_n = self.standardize_y(y_neigh)
        dy = y_t - y_n
        return self.y_fuse(
            torch.cat([self.y_cond(y_t), self.y_cond(y_n), self.y_cond(dy)], dim=-1)
        )

    def param_groups(self, lr_ctx: float, lr_pred: float, weight_decay: float = 0.05):
        del lr_ctx  # enc frozen
        params = (
            list(self.y_cond.parameters())
            + list(self.y_fuse.parameters())
            + list(self.predictor.parameters())
        )
        return [{"params": params, "lr": lr_pred, "weight_decay": weight_decay}]

    def update_teacher(self, m: float | None = None):
        return  # no-op (frozen goal2.enc is the teacher)

    def forward_loss(
        self,
        neigh_tok,
        true_tok,
        y,
        *,
        y_neigh: torch.Tensor | None = None,
        y_noise: float = 0.0,
        w_prop: float = 0.0,
        **_kwargs,
    ):
        del w_prop
        y_t = y
        y_n = y if y_neigh is None else y_neigh
        if self.training and y_noise > 0:
            y_t = y_t + float(y_noise) * torch.randn_like(y_t)
            # keep neighbour property clean (observed); only target gets noise
        y_emb = self.embed_y(y_t, y_n)
        with torch.no_grad():
            z_n = self.goal2.enc(neigh_tok)  # raw (B,512)
            z_true = self.goal2.enc(true_tok)  # raw — NO LayerNorm
        z_hat = self.predictor(z_n, y_emb)  # residual → raw goal2 space
        loss_l1 = F.smooth_l1_loss(z_hat, z_true)
        loss_cos = 1.0 - F.cosine_similarity(z_hat.float(), z_true.float(), dim=-1).mean()
        # frozen dec: params frozen, grads flow into z_hat → translator
        loss_ce = self.goal2.decode_ce(z_hat, true_tok)
        loss = loss_l1 + float(self.w_cos) * loss_cos + float(self.w_ce) * loss_ce
        with torch.no_grad():
            cos = F.cosine_similarity(z_hat.float(), z_true.float(), dim=-1).mean()
            z_hat_norm = z_hat.float().norm(dim=-1).mean()
            z_t_norm = z_true.float().norm(dim=-1).mean()
        return {
            "loss": loss,
            "loss_jepa": loss_l1.detach(),
            "loss_prop": loss_ce.detach(),  # reuse key for CE logging
            "loss_ce": loss_ce.detach(),
            "loss_cos": loss_cos.detach(),
            "z_hat": z_hat,
            "z_t": z_true,
            "cos": cos,
            "z_hat_norm": z_hat_norm,
            "z_t_norm": z_t_norm,
            "prop_mae": torch.zeros((), device=z_hat.device),
        }

    def predict_z(self, neigh_tok, y, y_neigh: torch.Tensor | None = None, **_kwargs):
        y_emb = self.embed_y(y, y_neigh)
        with torch.no_grad():
            z_n = self.goal2.enc(neigh_tok)
            return self.predictor(z_n, y_emb)

    @torch.no_grad()
    def predict_recipe(self, neigh_tok, y, y_neigh: torch.Tensor | None = None):
        return self.goal2.predict_from_z(self.predict_z(neigh_tok, y, y_neigh=y_neigh))

    def bundle(self) -> dict[str, Any]:
        return {
            "stage": "goal1_translator",
            "variant": "latent_translator_frozen_goal2",
            "encoder_kind": "goal2_frozen",
            "use_delta_y": True,
            "vocab": self.vocab.to_dict(),
            "recipe_tok": self.recipe_tok.to_dict(),
            "d_model": self.d_model,
            "pred_hidden": self.pred_hidden,
            "pred_dropout": self.pred_dropout,
            "w_ce": self.w_ce,
            "w_cos": self.w_cos,
            "max_length": self.max_length,
            "translator": {
                "y_cond": self.y_cond.state_dict(),
                "y_fuse": self.y_fuse.state_dict(),
                "predictor": self.predictor.state_dict(),
            },
            "goal2": self.goal2.bundle(cond_space=getattr(self.goal2, "cond_space", "recipe")),
        }

    @classmethod
    def load(cls, path, map_location="cpu") -> "Goal1LatentTranslator":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        if str(blob.get("encoder_kind", "")) != "goal2_frozen" and str(
            blob.get("variant", "")
        ) != "latent_translator_frozen_goal2":
            raise ValueError(f"{path} is not a Goal1LatentTranslator ckpt")
        # goal2 may be nested bundle or flat state
        g2_blob = blob.get("goal2")
        if not (isinstance(g2_blob, dict) and "state_dict" in g2_blob):
            raise ValueError(f"{path}: missing nested goal2 bundle")
        from staged_common import RecipeTokenizer

        vocab = Vocab.from_dict(g2_blob["vocab"])
        rtok = RecipeTokenizer.from_dict(g2_blob["recipe_tok"])
        g2 = Goal2AR(
            vocab,
            rtok,
            d_model=int(g2_blob.get("d_model", 512)),
            max_length=int(g2_blob.get("max_length", 32)),
            nlayers_enc=int(g2_blob.get("nlayers_enc", 3)),
            nlayers_dec=int(g2_blob.get("nlayers_dec", 4)),
            freeze_enc=True,
        )
        g2.load_state_dict(g2_blob["state_dict"], strict=True)
        g2.cond_space = str(g2_blob.get("cond_space", "recipe"))
        m = cls(
            g2,
            pred_hidden=int(blob.get("pred_hidden", 768)),
            pred_dropout=float(blob.get("pred_dropout", 0.1)),
            w_ce=float(blob.get("w_ce", 1.0)),
            w_cos=float(blob.get("w_cos", 1.0)),
        )
        tr = blob["translator"]
        m.y_cond.load_state_dict(tr["y_cond"], strict=True)
        m.predictor.load_state_dict(tr["predictor"], strict=True)
        if "y_fuse" in tr:
            m.y_fuse.load_state_dict(tr["y_fuse"], strict=True)
        else:
            # old ckpt: single-y — keep identity-ish fuse so y_emb≈y_cond(y*)
            print("  Goal1LatentTranslator.load: no y_fuse in ckpt — using init fuse", flush=True)
        return m

    @classmethod
    def from_goal2(
        cls,
        goal2_path,
        map_location="cpu",
        *,
        pred_hidden: int = 768,
        pred_dropout: float = 0.1,
        w_ce: float = 1.0,
        w_cos: float = 1.0,
    ) -> "Goal1LatentTranslator":
        g2 = Goal2AR.load(goal2_path, map_location=map_location)
        for p in g2.parameters():
            p.requires_grad_(False)
        return cls(
            g2,
            pred_hidden=pred_hidden,
            pred_dropout=pred_dropout,
            w_ce=w_ce,
            w_cos=w_cos,
        )


# ----- Goal1 Latent CFM in frozen Goal2 512-d space -----
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 128):
        super().__init__()
        import math

        self.dim = dim
        self._log = math.log(10000)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -self._log * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        ang = t.view(-1, 1) * freqs.unsqueeze(0)
        return torch.cat([ang.sin(), ang.cos()], dim=-1)


class LatentVelocityNet(nn.Module):
    """v_theta(z_t, t_emb, cond): residual MLP; LN only inside blocks, never on z targets."""

    def __init__(self, d_model: int = 512, hidden: int = 1024, n_blocks: int = 4, t_dim: int = 128):
        super().__init__()
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.in_proj = nn.Linear(d_model * 2, hidden)  # z_t + cond(+t mixed into cond)
        self.blocks = nn.ModuleList()
        for _ in range(n_blocks):
            self.blocks.append(
                nn.Sequential(
                    nn.LayerNorm(hidden),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                )
            )
        self.out = nn.Linear(hidden, d_model)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, z_t: torch.Tensor, t_emb: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        cond = cond + self.t_mlp(t_emb)
        h = self.in_proj(torch.cat([z_t, cond], dim=-1))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h)


class Goal1LatentCFM(nn.Module):
    """512-d CFM in frozen goal2.enc/dec space (no LN on z, no Bridge)."""

    def __init__(
        self,
        goal2: Goal2AR,
        *,
        hidden: int = 1024,
        n_blocks: int = 4,
        t_dim: int = 128,
        start_mode: str = "neighbour",
        noise_sigma: float = 0.3,
        p_uncond: float = 0.1,
        w_ce: float = 0.15,
        n_steps: int = 25,
        cfg_scale: float = 1.5,
    ):
        super().__init__()
        self.goal2 = goal2
        for p in self.goal2.parameters():
            p.requires_grad_(False)
        self.goal2.eval()
        self.vocab = goal2.vocab
        self.recipe_tok = goal2.recipe_tok
        self.d_model = goal2.d_model
        self.max_length = goal2.max_length
        self.pred_hidden = hidden
        self.pred_dropout = 0.0
        self.encoder_kind = "goal2_cfm"
        self.ema = 1.0
        self.start_mode = str(start_mode)
        self.noise_sigma = float(noise_sigma)
        self.p_uncond = float(p_uncond)
        self.w_ce = float(w_ce)
        self.n_steps = int(n_steps)
        self.cfg_scale = float(cfg_scale)
        self.use_delta_y = True
        self.y_cond = YCondition(self.d_model)
        self.y_fuse = nn.Linear(3 * self.d_model, self.d_model)
        with torch.no_grad():
            self.y_fuse.weight.zero_()
            self.y_fuse.weight[:, : self.d_model].copy_(torch.eye(self.d_model))
            self.y_fuse.bias.zero_()
        self.t_emb = SinusoidalTimeEmb(t_dim)
        self.v_net = LatentVelocityNet(
            d_model=self.d_model, hidden=hidden, n_blocks=n_blocks, t_dim=t_dim
        )
        # running enc stats for noise prior
        self.register_buffer("z_mean", torch.zeros(self.d_model))
        self.register_buffer("z_std", torch.ones(self.d_model))
        self._stats_n = 0

    def train(self, mode: bool = True):
        super().train(mode)
        self.goal2.eval()
        return self

    def standardize_y(self, y: torch.Tensor) -> torch.Tensor:
        std = self.vocab.y_std if abs(self.vocab.y_std) > 1e-8 else 1.0
        return (y - self.vocab.y_mean) / std

    def embed_y(self, y: torch.Tensor, y_neigh: torch.Tensor | None = None) -> torch.Tensor:
        y_t = self.standardize_y(y)
        y_n = y_t if y_neigh is None else self.standardize_y(y_neigh)
        dy = y_t - y_n
        return self.y_fuse(torch.cat([self.y_cond(y_t), self.y_cond(y_n), self.y_cond(dy)], dim=-1))

    def param_groups(self, lr_ctx: float, lr_pred: float, weight_decay: float = 0.05):
        del lr_ctx
        params = (
            list(self.y_cond.parameters())
            + list(self.y_fuse.parameters())
            + list(self.t_emb.parameters())
            + list(self.v_net.parameters())
        )
        return [{"params": params, "lr": lr_pred, "weight_decay": weight_decay}]

    def update_teacher(self, m: float | None = None):
        return

    @torch.no_grad()
    def _update_z_stats(self, z: torch.Tensor):
        # Welford-ish batch mean into buffers
        b = z.size(0)
        if b == 0:
            return
        m = z.float().mean(0)
        s = z.float().std(0).clamp_min(1e-3)
        if self._stats_n == 0:
            self.z_mean.copy_(m)
            self.z_std.copy_(s)
        else:
            w = 0.05
            self.z_mean.mul_(1 - w).add_(m, alpha=w)
            self.z_std.mul_(1 - w).add_(s, alpha=w)
        self._stats_n += b

    def forward_loss(
        self,
        neigh_tok,
        true_tok,
        y,
        *,
        y_neigh: torch.Tensor | None = None,
        y_noise: float = 0.0,
        w_prop: float = 0.0,
        **_kwargs,
    ):
        del w_prop
        y_t = y
        if self.training and y_noise > 0:
            y_t = y_t + float(y_noise) * torch.randn_like(y_t)
        y_n = y if y_neigh is None else y_neigh
        with torch.no_grad():
            z_n = self.goal2.enc(neigh_tok)
            z_1 = self.goal2.enc(true_tok)
            self._update_z_stats(z_1)

        if self.start_mode == "noise":
            z_0 = torch.randn_like(z_1) * self.z_std + self.z_mean
            cond = self.embed_y(y_t, None)  # property-only when pure noise
        else:
            z_0 = z_n + float(self.noise_sigma) * torch.randn_like(z_n)
            cond = self.embed_y(y_t, y_n)

        # CFG dropout
        if self.training and self.p_uncond > 0:
            drop = (torch.rand(cond.size(0), device=cond.device) < self.p_uncond).float().unsqueeze(-1)
            cond = cond * (1.0 - drop)

        t = torch.rand(z_1.size(0), device=z_1.device)
        z_t = (1.0 - t)[:, None] * z_0 + t[:, None] * z_1
        v_target = z_1 - z_0
        t_emb = self.t_emb(t)
        v_pred = self.v_net(z_t, t_emb, cond)
        loss_v = F.mse_loss(v_pred, v_target)

        # endpoint CE for t > 0.5
        z1_hat = z_t + (1.0 - t)[:, None] * v_pred
        loss_ce = torch.zeros((), device=z_1.device)
        mask = t > 0.5
        if mask.any():
            loss_ce = self.goal2.decode_ce(z1_hat[mask], true_tok[mask])
        loss = loss_v + float(self.w_ce) * loss_ce

        with torch.no_grad():
            cos = F.cosine_similarity(z1_hat.float(), z_1.float(), dim=-1).mean()
            z_hat_norm = z1_hat.float().norm(dim=-1).mean()
            z_t_norm = z_1.float().norm(dim=-1).mean()
        return {
            "loss": loss,
            "loss_jepa": loss_v.detach(),
            "loss_prop": loss_ce.detach(),
            "loss_ce": loss_ce.detach() if torch.is_tensor(loss_ce) else loss_ce,
            "loss_cos": (1.0 - cos).detach(),
            "z_hat": z1_hat.detach(),
            "z_t": z_1,
            "cos": cos,
            "z_hat_norm": z_hat_norm,
            "z_t_norm": z_t_norm,
            "prop_mae": torch.zeros((), device=z_1.device),
        }

    @torch.no_grad()
    def sample_z(
        self,
        neigh_tok,
        y,
        y_neigh: torch.Tensor | None = None,
        *,
        n_steps: int | None = None,
        cfg_scale: float | None = None,
        start_mode: str | None = None,
        z0: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """z0 (inference only): explicit start latent for start_mode='noise' (already in z space,
        i.e. N(z_mean, z_std)); lets the caller seed noise per query so results are independent of
        batching / sharding. When given, neigh_tok is unused and may be None."""
        n_steps = int(n_steps or self.n_steps)
        cfg_scale = float(self.cfg_scale if cfg_scale is None else cfg_scale)
        start_mode = str(start_mode or self.start_mode)
        if z0 is not None:
            if start_mode != "noise":
                raise ValueError("z0 is only supported for start_mode='noise'")
            z = z0
            cond = self.embed_y(y, None)
        else:
            z = None
        z_n = self.goal2.enc(neigh_tok) if z is None else None
        if z is not None:
            pass
        elif start_mode == "noise":
            z = torch.randn_like(z_n) * self.z_std + self.z_mean
            cond = self.embed_y(y, None)
        else:
            z = z_n + float(self.noise_sigma) * torch.randn_like(z_n)
            cond = self.embed_y(y, y_neigh if y_neigh is not None else y)
        uncond = torch.zeros_like(cond)
        dt = 1.0 / max(n_steps, 1)
        for i in range(n_steps):
            t = torch.full((z.size(0),), i * dt, device=z.device, dtype=z.dtype)
            t_emb = self.t_emb(t)
            v_c = self.v_net(z, t_emb, cond)
            if cfg_scale != 1.0:
                v_u = self.v_net(z, t_emb, uncond)
                v = v_u + cfg_scale * (v_c - v_u)
            else:
                v = v_c
            z = z + dt * v
        return z

    def predict_z(self, neigh_tok, y, y_neigh: torch.Tensor | None = None, **kwargs):
        return self.sample_z(
            neigh_tok,
            y,
            y_neigh=y_neigh,
            n_steps=kwargs.get("n_steps"),
            cfg_scale=kwargs.get("cfg_scale"),
            start_mode=kwargs.get("start_mode"),
        )

    @torch.no_grad()
    def predict_recipe(self, neigh_tok, y, y_neigh: torch.Tensor | None = None, **kwargs):
        return self.goal2.predict_from_z(self.predict_z(neigh_tok, y, y_neigh=y_neigh, **kwargs))

    def bundle(self) -> dict[str, Any]:
        return {
            "stage": "goal1_cfm",
            "variant": "latent_cfm_frozen_goal2",
            "encoder_kind": "goal2_cfm",
            "use_delta_y": True,
            "start_mode": self.start_mode,
            "noise_sigma": self.noise_sigma,
            "p_uncond": self.p_uncond,
            "w_ce": self.w_ce,
            "n_steps": self.n_steps,
            "cfg_scale": self.cfg_scale,
            "pred_hidden": self.pred_hidden,
            "d_model": self.d_model,
            "max_length": self.max_length,
            "vocab": self.vocab.to_dict(),
            "recipe_tok": self.recipe_tok.to_dict(),
            "z_mean": self.z_mean.detach().cpu(),
            "z_std": self.z_std.detach().cpu(),
            "cfm": {
                "y_cond": self.y_cond.state_dict(),
                "y_fuse": self.y_fuse.state_dict(),
                "t_emb": self.t_emb.state_dict(),
                "v_net": self.v_net.state_dict(),
            },
            "goal2": self.goal2.bundle(cond_space=getattr(self.goal2, "cond_space", "recipe")),
        }

    @classmethod
    def load(cls, path, map_location="cpu") -> "Goal1LatentCFM":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        g2_blob = blob["goal2"]
        from staged_common import RecipeTokenizer

        vocab = Vocab.from_dict(g2_blob["vocab"])
        rtok = RecipeTokenizer.from_dict(g2_blob["recipe_tok"])
        g2 = Goal2AR(
            vocab,
            rtok,
            d_model=int(g2_blob.get("d_model", 512)),
            max_length=int(g2_blob.get("max_length", 32)),
            nlayers_enc=int(g2_blob.get("nlayers_enc", 3)),
            nlayers_dec=int(g2_blob.get("nlayers_dec", 4)),
            freeze_enc=True,
        )
        g2.load_state_dict(g2_blob["state_dict"], strict=True)
        g2.cond_space = str(g2_blob.get("cond_space", "recipe"))
        m = cls(
            g2,
            hidden=int(blob.get("pred_hidden", 1024)),
            start_mode=str(blob.get("start_mode", "neighbour")),
            noise_sigma=float(blob.get("noise_sigma", 0.3)),
            p_uncond=float(blob.get("p_uncond", 0.1)),
            w_ce=float(blob.get("w_ce", 0.15)),
            n_steps=int(blob.get("n_steps", 25)),
            cfg_scale=float(blob.get("cfg_scale", 1.5)),
        )
        cfm = blob["cfm"]
        m.y_cond.load_state_dict(cfm["y_cond"], strict=True)
        m.y_fuse.load_state_dict(cfm["y_fuse"], strict=True)
        if "t_emb" in cfm:
            m.t_emb.load_state_dict(cfm["t_emb"], strict=True)
        m.v_net.load_state_dict(cfm["v_net"], strict=True)
        if "z_mean" in blob:
            m.z_mean.copy_(blob["z_mean"].to(m.z_mean.device))
            m.z_std.copy_(blob["z_std"].to(m.z_std.device))
        return m

    @classmethod
    def from_goal2(cls, goal2_path, map_location="cpu", **kwargs) -> "Goal1LatentCFM":
        g2 = Goal2AR.load(goal2_path, map_location=map_location)
        for p in g2.parameters():
            p.requires_grad_(False)
        return cls(g2, **kwargs)


def load_goal1(path, map_location="cpu"):
    """Load Goal1 Moformer, Recipe, LatentTranslator, or LatentCFM ckpt."""
    blob = torch.load(path, map_location="cpu", weights_only=False)
    kind = str(blob.get("encoder_kind", ""))
    variant = str(blob.get("variant", ""))
    stage = str(blob.get("stage", ""))
    if kind == "goal2_cfm" or variant == "latent_cfm_frozen_goal2" or stage == "goal1_cfm":
        return Goal1LatentCFM.load(path, map_location=map_location)
    if (
        kind == "goal2_frozen"
        or variant == "latent_translator_frozen_goal2"
        or stage == "goal1_translator"
    ):
        return Goal1LatentTranslator.load(path, map_location=map_location)
    if kind == "recipe" or variant == "ijepa_recipe_encoder" or "recipe_tok" in blob:
        return Goal1RecipeJEPA.load(path, map_location=map_location)
    return Goal1JEPA.load(path, map_location=map_location)


# ----- Stage C: combined finetune -----
class CombinedInverse(nn.Module):
    """ẑ from Goal1 → bridge → Goal2 DecodeHeads (Goal2 weights, trainable)."""

    def __init__(self, goal1: Goal1JEPA, goal2: Goal2Decoder, *, freeze_goal1: bool = True):
        super().__init__()
        self.goal1 = goal1
        self.goal2 = goal2
        self.vocab = goal2.vocab
        self.bridge = Bridge(goal2.d_model)
        self.freeze_goal1 = freeze_goal1
        if freeze_goal1:
            for p in self.goal1.parameters():
                p.requires_grad_(False)

    def forward_loss(
        self,
        neigh_tok,
        true_tok,
        y,
        metal_idx,
        linker_idx,
        topo_idx,
        w_m,
        w_l,
        w_t,
        *,
        w_inv: float = 1.0,
        w_keep: float = 0.3,
        w_align: float = 0.5,
    ):
        if self.freeze_goal1:
            with torch.no_grad():
                z_hat = self.goal1.predict_z(neigh_tok, y)
        else:
            out1 = self.goal1.forward_loss(neigh_tok, true_tok, y)
            z_hat = out1["z_hat"]

        z_b = self.bridge(z_hat)
        logits_inv = self.goal2.decode(z_b)
        loss_inv = recipe_ce(logits_inv, metal_idx, linker_idx, topo_idx, w_m, w_l, w_t)

        # keep Goal2 true-path from collapsing
        z_cls = self.goal2.enc.forward_tokens(true_tok)
        logits_cls = self.goal2.decode(z_cls)
        loss_keep = recipe_ce(logits_cls, metal_idx, linker_idx, topo_idx, w_m, w_l, w_t)

        loss_align = F.mse_loss(z_b, z_cls.detach())

        loss = w_inv * loss_inv + w_keep * loss_keep + w_align * loss_align
        if not self.freeze_goal1:
            loss = loss + 0.1 * out1["loss"]
        return {
            "loss": loss,
            "loss_inv": loss_inv.detach(),
            "loss_keep": loss_keep.detach(),
            "loss_align": loss_align.detach(),
        }

    @torch.no_grad()
    def predict_recipe(self, neigh_tok, y):
        z_hat = self.goal1.predict_z(neigh_tok, y)
        z_b = self.bridge(z_hat)
        return decode_batch(self.goal2.decode, self.vocab, z_b)

    def trainable_params(self):
        params = list(self.bridge.parameters()) + list(self.goal2.parameters())
        if not self.freeze_goal1:
            params += [p for p in self.goal1.parameters() if p.requires_grad]
        return params

    def bundle(self) -> dict[str, Any]:
        return {
            "stage": "combined",
            "freeze_goal1": self.freeze_goal1,
            "vocab": self.vocab.to_dict(),
            "d_model": self.goal2.d_model,
            "max_length": self.goal2.enc.max_length,
            "goal1": self.goal1.state_dict(),
            "goal2": self.goal2.state_dict(),
            "bridge": self.bridge.state_dict(),
            "goal1_meta": {
                "d_model": self.goal1.d_model,
                "ema": self.goal1.ema,
                "max_length": self.goal1.ctx.max_length,
                "pred_hidden": self.goal1.pred_hidden,
                "pred_dropout": self.goal1.pred_dropout,
                "prop_hidden": getattr(self.goal1, "prop_hidden", 256),
            },
            "goal2_meta": {
                "d_model": self.goal2.d_model,
                "max_length": self.goal2.enc.max_length,
            },
        }

    @classmethod
    def load(cls, path, map_location="cpu", freeze_goal1: bool = True) -> "CombinedInverse":
        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        g1m = blob["goal1_meta"]
        g1 = Goal1JEPA(
            vocab,
            d_model=int(g1m["d_model"]),
            ema=float(g1m.get("ema", 0.996)),
            max_length=int(g1m["max_length"]),
            pred_hidden=int(g1m.get("pred_hidden", 768)),
            pred_dropout=float(g1m.get("pred_dropout", 0.1)),
            prop_hidden=int(g1m.get("prop_hidden", 256)),
            pretrained=None,
        )
        g2 = Goal2Decoder(
            vocab,
            d_model=int(blob["goal2_meta"]["d_model"]),
            max_length=int(blob["goal2_meta"]["max_length"]),
            pretrained=None,
        )
        g1.load_state_dict(blob["goal1"], strict=True)
        g2.load_state_dict(blob["goal2"], strict=True)
        m = cls(g1, g2, freeze_goal1=bool(blob.get("freeze_goal1", freeze_goal1)))
        m.bridge.load_state_dict(blob["bridge"], strict=True)
        return m


# ----- Stage C: Goal1 JEPA ẑ → bridge → Goal2 AR MOFid -----
class CombinedInverseAR(nn.Module):
    """neighbour+y → Goal1 → ẑ → Bridge → Goal2 CondGPT → recipe string.

    Prefer ``Goal1RecipeJEPA`` so ẑ lives in the same ARC recipe space as Goal2.
    """

    def __init__(
        self,
        goal1: nn.Module,
        goal2: Goal2AR,
        *,
        freeze_goal1: bool = True,
        freeze_g2_enc: bool = True,
        mof_cond: bool | None = None,
    ):
        super().__init__()
        self.goal1 = goal1
        self.goal2 = goal2
        self.vocab = goal2.vocab
        self.recipe_tok = getattr(goal1, "recipe_tok", None) or goal2.recipe_tok
        self.bridge = Bridge(goal1.d_model)
        self.freeze_goal1 = freeze_goal1
        self.freeze_g2_enc = freeze_g2_enc
        self.recipe_aligned = str(getattr(goal1, "encoder_kind", "")) in (
            "recipe",
            "goal2_frozen",
        )
        self.translator_mode = str(getattr(goal1, "encoder_kind", "")) == "goal2_frozen"
        if mof_cond is None:
            # same-space: recipe Goal1 teacher OR goal2 mof-cond
            mof_cond = self.recipe_aligned or str(getattr(goal2, "cond_space", "recipe")) == "mof"
        self.mof_cond = bool(mof_cond)
        if freeze_goal1:
            for p in self.goal1.parameters():
                p.requires_grad_(False)
        if freeze_g2_enc or self.translator_mode:
            for p in self.goal2.enc.parameters():
                p.requires_grad_(False)
        if self.translator_mode:
            # z_hat already in raw goal2.enc space; keep bridge as identity
            for p in self.bridge.parameters():
                p.requires_grad_(False)
            for p in self.goal2.dec.parameters():
                p.requires_grad_(False)

    def _decode_ce(self, z: torch.Tensor, recipe_tok: torch.Tensor) -> torch.Tensor:
        return self.goal2.decode_ce(z, recipe_tok)

    def _teacher_z(self, true_tok: torch.Tensor) -> torch.Tensor:
        if self.translator_mode:
            return self.goal2.enc(true_tok)  # raw, no LN
        if self.recipe_aligned:
            z_t = self.goal1.teacher(true_tok)
        else:
            z_t = self.goal1.teacher.forward_tokens(true_tok)
        return F.layer_norm(z_t, (z_t.size(-1),))

    def forward_loss(
        self,
        neigh_tok,
        true_tok,
        y,
        recipe_tok,
        *,
        w_inv: float = 1.0,
        w_keep: float = 0.5,
        w_align: float = 0.35,
    ):
        if self.translator_mode:
            # translator already trained with frozen-dec CE; optional light keep/align
            out1 = self.goal1.forward_loss(neigh_tok, true_tok, y, y_noise=0.0)
            return {
                "loss": out1["loss"],
                "loss_inv": out1["loss_jepa"].detach(),
                "loss_keep": out1.get("loss_ce", out1["loss_jepa"]).detach(),
                "loss_align": out1.get("loss_cos", out1["loss_jepa"]).detach(),
            }

        if self.freeze_goal1:
            with torch.no_grad():
                z_hat = self.goal1.predict_z(neigh_tok, y)
        else:
            out1 = self.goal1.forward_loss(neigh_tok, true_tok, y, y_noise=0.0)
            z_hat = out1["z_hat"]

        z_hat_n = F.layer_norm(z_hat, (z_hat.size(-1),))
        z_b = self.bridge(z_hat_n)
        loss_inv = self._decode_ce(z_b, recipe_tok)

        with torch.no_grad():
            z_t = self._teacher_z(true_tok)
        # same latent space (recipe JEPA or mof-cond): teach dec on teacher z; align ẑ→z_t
        if self.mof_cond or self.recipe_aligned:
            loss_keep = self._decode_ce(z_t, recipe_tok)
            z_tb = self.bridge(z_t)
            loss_align = F.smooth_l1_loss(z_b, z_t) + 0.25 * F.smooth_l1_loss(z_b, z_tb.detach())
        else:
            z_tb = self.bridge(z_t)
            loss_keep = self._decode_ce(z_tb, recipe_tok)
            with torch.no_grad():
                z_r = self.goal2.enc(recipe_tok)
            loss_align = F.smooth_l1_loss(z_b, z_r) + 0.5 * F.smooth_l1_loss(z_b, z_tb.detach())

        loss = float(w_inv) * loss_inv + float(w_keep) * loss_keep + float(w_align) * loss_align
        if not self.freeze_goal1:
            loss = loss + 0.1 * out1["loss"]
        return {
            "loss": loss,
            "loss_inv": loss_inv.detach(),
            "loss_keep": loss_keep.detach(),
            "loss_align": loss_align.detach(),
        }

    @torch.no_grad()
    def predict_z_bridged(self, neigh_tok, y):
        z_hat = self.goal1.predict_z(neigh_tok, y)
        if self.translator_mode:
            return z_hat  # raw goal2 space — no LN, no bridge
        z_hat_n = F.layer_norm(z_hat, (z_hat.size(-1),))
        return self.bridge(z_hat_n)

    @torch.no_grad()
    def predict_recipe(self, neigh_tok, y):
        return self.goal2.predict_from_z(self.predict_z_bridged(neigh_tok, y))

    def trainable_params(self):
        if self.translator_mode:
            return [p for p in self.goal1.parameters() if p.requires_grad]
        params = list(self.bridge.parameters()) + list(self.goal2.dec.parameters())
        if not self.freeze_g2_enc:
            params += list(self.goal2.enc.parameters())
        if not self.freeze_goal1:
            params += [p for p in self.goal1.parameters() if p.requires_grad]
        return params

    def bundle(self) -> dict[str, Any]:
        g1_meta = {
            "d_model": self.goal1.d_model,
            "ema": getattr(self.goal1, "ema", 1.0),
            "max_length": int(
                getattr(
                    self.goal1,
                    "max_length",
                    getattr(getattr(self.goal1, "ctx", None), "max_length", 32),
                )
            ),
            "pred_hidden": self.goal1.pred_hidden,
            "pred_dropout": self.goal1.pred_dropout,
            "prop_hidden": getattr(self.goal1, "prop_hidden", 256),
            "encoder_kind": getattr(self.goal1, "encoder_kind", "moformer"),
            "nlayers_enc": int(getattr(self.goal1, "nlayers_enc", 3)),
        }
        return {
            "stage": "combined_ar",
            "variant": (
                "goal1_latent_translator_goal2_ar"
                if self.translator_mode
                else (
                    "goal1_recipe_jepa_goal2_ar"
                    if self.recipe_aligned
                    else (
                        "goal1_jepa_bridge_goal2_mof"
                        if self.mof_cond
                        else "goal1_jepa_bridge_goal2_ar"
                    )
                )
            ),
            "mof_cond": self.mof_cond,
            "recipe_aligned": self.recipe_aligned,
            "freeze_goal1": self.freeze_goal1,
            "freeze_g2_enc": self.freeze_g2_enc,
            "vocab": self.vocab.to_dict(),
            "recipe_tok": self.recipe_tok.to_dict(),
            "d_model": self.goal1.d_model,
            "goal1": self.goal1.state_dict(),
            "goal2": self.goal2.state_dict(),
            "bridge": self.bridge.state_dict(),
            "goal1_meta": g1_meta,
            "goal2_meta": {
                "d_model": self.goal2.d_model,
                "max_length": self.goal2.max_length,
                "nlayers_enc": self.goal2.nlayers_enc,
                "nlayers_dec": self.goal2.nlayers_dec,
                "cond_space": "recipe" if self.recipe_aligned else getattr(self.goal2, "cond_space", "recipe"),
            },
        }

    @classmethod
    def load(cls, path, map_location="cpu", freeze_goal1: bool = True) -> "CombinedInverseAR":
        from staged_common import RecipeTokenizer

        blob = torch.load(path, map_location=map_location, weights_only=False)
        vocab = Vocab.from_dict(blob["vocab"])
        rtok = RecipeTokenizer.from_dict(blob["recipe_tok"])
        g1m = blob["goal1_meta"]
        g2m = blob["goal2_meta"]
        kind = str(g1m.get("encoder_kind", "moformer"))
        g2 = Goal2AR(
            vocab,
            rtok,
            d_model=int(g2m.get("d_model", 512)),
            max_length=int(g2m.get("max_length", 32)),
            nlayers_enc=int(g2m.get("nlayers_enc", 3)),
            nlayers_dec=int(g2m.get("nlayers_dec", 4)),
            pretrained=None,
        )
        g2.cond_space = str(g2m.get("cond_space", "recipe"))
        g2.load_state_dict(blob["goal2"], strict=True)
        if kind == "goal2_frozen":
            g1 = Goal1LatentTranslator(
                g2,
                pred_hidden=int(g1m.get("pred_hidden", 768)),
                pred_dropout=float(g1m.get("pred_dropout", 0.1)),
            )
            g1.load_state_dict(blob["goal1"], strict=False)
        elif kind == "recipe" or blob.get("recipe_aligned"):
            g1 = Goal1RecipeJEPA(
                vocab,
                rtok,
                d_model=int(g1m["d_model"]),
                ema=float(g1m.get("ema", 0.996)),
                pred_hidden=int(g1m.get("pred_hidden", 768)),
                pred_dropout=float(g1m.get("pred_dropout", 0.1)),
                prop_hidden=int(g1m.get("prop_hidden", 256)),
                nlayers_enc=int(g1m.get("nlayers_enc", 3)),
            )
            g1.load_state_dict(blob["goal1"], strict=False)
        else:
            g1 = Goal1JEPA(
                vocab,
                d_model=int(g1m["d_model"]),
                ema=float(g1m.get("ema", 0.996)),
                max_length=int(g1m["max_length"]),
                pred_hidden=int(g1m.get("pred_hidden", 768)),
                pred_dropout=float(g1m.get("pred_dropout", 0.1)),
                prop_hidden=int(g1m.get("prop_hidden", 256)),
                pretrained=None,
            )
            g1.load_state_dict(blob["goal1"], strict=False)
        m = cls(
            g1,
            g2,
            freeze_goal1=bool(blob.get("freeze_goal1", freeze_goal1)),
            freeze_g2_enc=bool(blob.get("freeze_g2_enc", True)),
            mof_cond=bool(blob.get("mof_cond", kind in ("recipe", "goal2_frozen"))),
        )
        if "bridge" in blob and not m.translator_mode:
            m.bridge.load_state_dict(blob["bridge"], strict=True)
        return m
