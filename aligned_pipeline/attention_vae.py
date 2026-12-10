"""Residual single-query attention compressor for frozen UMA node features."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class VAEAtomCompressor(nn.Module):
    """Compress ``[N,384]`` UMA features and parameterize a 384-D VAE."""

    def __init__(
        self,
        d_model: int = 384,
        latent_dim: int = 384,
        *,
        normalize_input: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.scale = math.sqrt(self.d_model)
        self.input_norm = (
            nn.LayerNorm(self.d_model) if normalize_input else nn.Identity()
        )
        self.W_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_k = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_v = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_update = nn.Linear(2 * self.d_model, self.d_model)
        self.layer_norm = nn.LayerNorm(self.d_model)
        self.fc_mu = nn.Linear(self.d_model, self.latent_dim)
        self.fc_logvar = nn.Linear(self.d_model, self.latent_dim)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, atom_matrix: torch.Tensor):
        if atom_matrix.ndim != 2:
            raise ValueError(
                f"expected atom features [N,d], got {tuple(atom_matrix.shape)}"
            )
        if atom_matrix.shape[0] < 1:
            raise ValueError("cannot compress a crystal with zero atoms")
        if atom_matrix.shape[1] != self.d_model:
            raise ValueError(
                f"expected feature width {self.d_model}, "
                f"got {atom_matrix.shape[1]}"
            )

        x = self.input_norm(atom_matrix)
        target = x.mean(dim=0, keepdim=True)
        query = self.W_q(target)
        keys = self.W_k(x)
        values = self.W_v(x)
        scores = (query @ keys.transpose(0, 1)) / self.scale
        attention = F.softmax(scores, dim=-1)
        message = attention @ values

        delta = self.W_update(torch.cat([target, message], dim=-1))
        compressed = self.layer_norm(target + delta)
        mu = self.fc_mu(compressed)
        logvar = self.fc_logvar(compressed)
        z = self.reparameterize(mu, logvar)
        return z, mu, logvar, attention


class MeanVAECompressor(nn.Module):
    """Paper-style mean pool then VAE: ``[N,d] → mean → mu/logvar → z``.

    Same return contract as ``VAEAtomCompressor`` (attention is uniform 1/N
    so entropy logging stays defined).
    """

    def __init__(
        self,
        d_model: int = 384,
        latent_dim: int = 384,
        *,
        normalize_input: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.input_norm = (
            nn.LayerNorm(self.d_model) if normalize_input else nn.Identity()
        )
        self.fc_mu = nn.Linear(self.d_model, self.latent_dim)
        self.fc_logvar = nn.Linear(self.d_model, self.latent_dim)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, logvar: torch.Tensor
    ) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, atom_matrix: torch.Tensor):
        if atom_matrix.ndim != 2:
            raise ValueError(
                f"expected atom features [N,d], got {tuple(atom_matrix.shape)}"
            )
        if atom_matrix.shape[0] < 1:
            raise ValueError("cannot compress a crystal with zero atoms")
        if atom_matrix.shape[1] != self.d_model:
            raise ValueError(
                f"expected feature width {self.d_model}, "
                f"got {atom_matrix.shape[1]}"
            )

        x = self.input_norm(atom_matrix)
        pooled = x.mean(dim=0, keepdim=True)
        mu = self.fc_mu(pooled)
        logvar = self.fc_logvar(pooled)
        z = self.reparameterize(mu, logvar)
        n_atoms = atom_matrix.shape[0]
        attention = torch.full(
            (1, n_atoms),
            1.0 / float(n_atoms),
            device=atom_matrix.device,
            dtype=atom_matrix.dtype,
        )
        return z, mu, logvar, attention


def attention_entropy(
    attention: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    weights = attention.reshape(-1)
    return -(weights * (weights + eps).log()).sum()
