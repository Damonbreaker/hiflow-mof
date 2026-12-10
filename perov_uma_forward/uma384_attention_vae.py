"""Attention-VAE crystal compressor for frozen UMA [N, 384] node features.

Adapted from uma_aligned_pipeline (no 384→256 fusion):

  Source (attention + residual + VAE):
    aligned_pipeline/attention_vae.py  →  VAEAtomCompressor
  Related attention core (mean-pool query, no VAE):
    cdvae/pl_modules/encoder_uma.py  →  AtomAttentionCompressor

Pipeline:
  [N, 384] UMA node features  →  VAEAtomCompressor  →  z, mu, logvar  [1, 384]

Usage:
  # single crystal tensor
  from uma384_attention_vae import VAEAtomCompressor384, compress_nodes
  z, mu, logvar, attn = compress_nodes(model, node_features)

  # saved UMA embeddings from scripts/03_save_uma_embeddings.py
  python uma384_attention_vae.py \\
      --input outputs/uma_embeddings/perov_5/train_uma_l012.pt \\
      --output outputs/uma_latent/perov_5/train_z384.pt
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PACK_ROOT = Path(__file__).resolve().parent
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

try:
    from cdvae.pl_modules.encoder_uma import UMA_L012_FEATURE_DIM
except ImportError:
    UMA_L012_FEATURE_DIM = 384


# ---------------------------------------------------------------------------
# Copied from aligned_pipeline/attention_vae.py — defaults changed 128 → 384.
# ---------------------------------------------------------------------------


class VAEAtomCompressor(nn.Module):
    """Compress ``[N, d_model]`` UMA features and parameterize a VAE latent."""

    def __init__(
        self,
        d_model: int = UMA_L012_FEATURE_DIM,
        latent_dim: int = UMA_L012_FEATURE_DIM,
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


def attention_entropy(
    attention: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    weights = attention.reshape(-1)
    return -(weights * (weights + eps).log()).sum()


# Alias for clarity in this pack.
VAEAtomCompressor384 = VAEAtomCompressor


def compress_nodes(
    compressor: VAEAtomCompressor,
    node_features: torch.Tensor,
    *,
    use_sample: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compress one crystal ``[N, 384]`` → ``z/mu/logvar`` shape ``[1, 384]``."""
    z, mu, logvar, attention = compressor(node_features)
    if not use_sample:
        z = mu
    return z, mu, logvar, attention


@torch.no_grad()
def compress_embedding_file(
    input_path: Path,
    output_path: Path,
    *,
    device: torch.device | str = "cpu",
    use_sample: bool = False,
    normalize_input: bool = False,
) -> dict:
    """Load ``*_uma_l012.pt`` and write per-crystal ``z`` vectors ``[384]``."""
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    node_embeddings: list[torch.Tensor] = payload["node_embeddings"]
    feature_dim = int(payload.get("feature_dim", UMA_L012_FEATURE_DIM))
    if feature_dim != UMA_L012_FEATURE_DIM:
        raise ValueError(
            f"expected feature_dim={UMA_L012_FEATURE_DIM}, got {feature_dim}"
        )

    compressor = VAEAtomCompressor384(
        d_model=UMA_L012_FEATURE_DIM,
        latent_dim=UMA_L012_FEATURE_DIM,
        normalize_input=normalize_input,
    ).to(device)
    compressor.eval()

    z_list: list[torch.Tensor] = []
    mu_list: list[torch.Tensor] = []
    logvar_list: list[torch.Tensor] = []
    attn_entropy_list: list[float] = []

    for nodes in node_embeddings:
        nodes = nodes.to(device=device, dtype=torch.float32)
        if nodes.shape[-1] != UMA_L012_FEATURE_DIM:
            raise ValueError(
                f"expected nodes [N, {UMA_L012_FEATURE_DIM}], got {tuple(nodes.shape)}"
            )
        z, mu, logvar, attn = compress_nodes(
            compressor, nodes, use_sample=use_sample
        )
        z_list.append(z.squeeze(0).cpu())
        mu_list.append(mu.squeeze(0).cpu())
        logvar_list.append(logvar.squeeze(0).cpu())
        attn_entropy_list.append(float(attention_entropy(attn).cpu()))

    out = {
        "source": str(input_path),
        "feature_dim": UMA_L012_FEATURE_DIM,
        "latent_dim": UMA_L012_FEATURE_DIM,
        "num_crystals": len(z_list),
        "material_ids": payload.get("material_ids"),
        "num_atoms": payload.get("num_atoms"),
        "z": z_list,
        "mu": mu_list,
        "logvar": logvar_list,
        "attention_entropy": torch.tensor(attn_entropy_list),
        "metadata": {
            "compressor": "VAEAtomCompressor384",
            "use_sample": use_sample,
            "normalize_input": normalize_input,
            "note": "Untrained random weights unless you load a checkpoint",
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output_path)
    return out


def _smoke() -> None:
    torch.manual_seed(0)
    model = VAEAtomCompressor384()
    nodes = torch.randn(5, UMA_L012_FEATURE_DIM)
    z, mu, logvar, attn = compress_nodes(model, nodes)
    assert z.shape == mu.shape == logvar.shape == (1, UMA_L012_FEATURE_DIM)
    assert attn.shape == (1, 5)
    assert torch.allclose(attn.sum(), torch.tensor(1.0), atol=1e-5)
    print("smoke OK:", "nodes", tuple(nodes.shape), "z", tuple(z.shape))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="UMA [N,384] → attention-VAE crystal vector [384]"
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="path to *_uma_l012.pt from scripts/03_save_uma_embeddings.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="where to save compressed z/mu/logvar (.pt)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu or cuda (compressor is tiny; cpu is fine for untrained demo)",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="use reparameterized z; default is deterministic mu",
    )
    parser.add_argument(
        "--normalize-input",
        action="store_true",
        help="apply LayerNorm on [N,384] before attention (joint model default: false)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run shape check only",
    )
    args = parser.parse_args()

    if args.smoke:
        _smoke()
        return

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --smoke")

    out = compress_embedding_file(
        args.input,
        args.output,
        device=torch.device(args.device),
        use_sample=args.sample,
        normalize_input=args.normalize_input,
    )
    print(f"saved {out['num_crystals']} crystals -> {args.output}")
    print(f"z shape per crystal: [{out['latent_dim']}]")
    print(f"mean attention entropy: {out['attention_entropy'].mean():.4f}")


if __name__ == "__main__":
    main()
