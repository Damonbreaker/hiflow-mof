"""Test frozen UMA l=0/l=1/l=2 invariant feature extraction."""

from __future__ import annotations

import torch

from cdvae.pl_modules.encoder_uma import (
    IrrepInvariantFusion,
    irrep_invariants,
)


def _orthogonal(dim: int) -> torch.Tensor:
    return torch.linalg.qr(torch.randn(dim, dim)).Q


def main() -> None:
    torch.manual_seed(17)
    raw = torch.randn(4, 9, 128)
    features = irrep_invariants(
        raw,
        channel_dim=128,
        representation="l0_l1_l2",
    )
    assert features.shape == (4, 384)

    # l=1 and l=2 components transform inside their irrep subspaces. Their
    # channelwise norms, and therefore the global-head input, must not change.
    rotated = raw.clone()
    rotated[:, 1:4, :] = torch.einsum(
        "ab,nbc->nac", _orthogonal(3), raw[:, 1:4, :]
    )
    rotated[:, 4:9, :] = torch.einsum(
        "ab,nbc->nac", _orthogonal(5), raw[:, 4:9, :]
    )
    rotated_features = irrep_invariants(
        rotated,
        channel_dim=128,
        representation="l0_l1_l2",
    )
    assert torch.allclose(features, rotated_features, atol=1e-5)

    alternate_layout = raw.transpose(1, 2)
    alternate_features = irrep_invariants(
        alternate_layout,
        channel_dim=128,
        representation="l0_l1_l2",
    )
    assert torch.allclose(features, alternate_features)

    fusion = IrrepInvariantFusion(
        channel_dim=128,
        output_dim=256,
        representation="l0_l1_l2",
    )
    fused = fusion(raw)
    assert fused.shape == (4, 256)
    fused.square().mean().backward()
    assert fusion.adapter[1].weight.grad is not None
    print("UMA l0/l1/l2 invariant fusion smoke checks passed")


if __name__ == "__main__":
    main()
