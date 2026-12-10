#!/usr/bin/env python3
"""
Smoke test: frozen UMA l=0/l=1/l=2 invariants → (B, 256).

Run on Pragya with cdvae_uma python (GPU node preferred; CPU OK for tiny batch).

  export UMA_CHECKPOINT=/path/to/uma-s-1p2.pt   # optional if cache has it
  ./miniconda_cdvae_uma/bin/python tests/smoke_encoder_uma.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data


def find_checkpoint() -> str | None:
    env = os.environ.get("UMA_CHECKPOINT")
    if env and Path(env).is_file():
        return env
    candidates = [
        Path.home()
        / "~scratch/huggingface/fairchem_cache/models--facebook--UMA/snapshots",
        Path.home() / "~scratch/huggingface/models/facebook/UMA/checkpoints",
        Path.home() / "~scratch/huggingface/hub/models--facebook--UMA",
        Path(
            "/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/"
            "Newpipeline/cdvae_crystal_diffusion_vae/cdvae_stepwise/"
            "wheels/uma/hf_cache/models/facebook/UMA/checkpoints"
        ),
    ]
    # direct file candidates
    direct = [
        Path(
            "/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/"
            "Newpipeline/cdvae_crystal_diffusion_vae/cdvae_stepwise/"
            "wheels/uma/hf_cache/models/facebook/UMA/checkpoints/uma-s-1p2.pt"
        ),
        Path.home() / "~scratch/huggingface/models/facebook/UMA/checkpoints/uma-s-1p2.pt",
    ]
    for p in direct:
        if p.is_file():
            return str(p)
    for root in candidates:
        if not root.exists():
            continue
        hits = list(root.rglob("uma-s-1p2.pt"))
        if hits:
            return str(hits[0])
    return None


def make_toy_batch(n_crystals: int = 2, n_atoms: int = 5) -> Batch:
    data_list = []
    for _ in range(n_crystals):
        data_list.append(
            Data(
                frac_coords=torch.rand(n_atoms, 3),
                atom_types=torch.tensor([8, 8, 22, 22, 38][:n_atoms]),
                lengths=torch.tensor([[4.0, 4.0, 4.0]]),
                angles=torch.tensor([[90.0, 90.0, 90.0]]),
                num_atoms=n_atoms,
                num_nodes=n_atoms,
                edge_index=torch.empty(2, 0, dtype=torch.long),
                to_jimages=torch.empty(0, 3, dtype=torch.long),
                num_bonds=0,
            )
        )
    return Batch.from_data_list(data_list)


def main() -> int:
    print("python:", sys.executable)
    print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())

    ckpt = find_checkpoint()
    if ckpt:
        os.environ["UMA_CHECKPOINT"] = ckpt
        print("UMA_CHECKPOINT:", ckpt)
    else:
        print(
            "WARN: uma-s-1p2.pt not found locally; "
            "pretrained_mlip may try hub (fails offline)."
        )

    # Prefer offline caches
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    cache = Path.home() / "~scratch/huggingface/fairchem_cache"
    if cache.is_dir():
        os.environ.setdefault("FAIRCHEM_CACHE_DIR", str(cache))
        print("FAIRCHEM_CACHE_DIR:", cache)

    from cdvae.pl_modules.encoder_uma import (
        AtomAttentionCompressor,
        UMAEncoderWrap,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    enc = UMAEncoderWrap(
        num_targets=256,
        model_name="uma-s-1p2",
        task_name="odac",
        freeze=True,
        node_dim=128,
        node_feature_dim=256,
        representation="l0_l1_l2",
        readout="attention",
        device=device,
        checkpoint=ckpt,
    ).to(device)

    assert enc.attn_pool is not None
    assert isinstance(enc.attn_pool, AtomAttentionCompressor)
    trainable = [n for n, p in enc.named_parameters() if p.requires_grad]
    print("trainable params:", trainable)
    assert any("attn_pool" in n for n in trainable), "attn_pool should be trainable"
    assert any(
        "irrep_fusion" in n for n in trainable
    ), "invariant irrep fusion should be trainable"

    batch = make_toy_batch(n_crystals=2, n_atoms=5).to(device)

    out = enc(batch)
    print("out.shape:", tuple(out.shape))
    print("out.dtype:", out.dtype, "device:", out.device)
    assert out.shape == (2, 256), f"expected (2, 256), got {tuple(out.shape)}"
    assert torch.isfinite(out).all(), "non-finite values in encoder output"

    assert enc.last_attn_loss is not None
    print("last_attn_loss:", float(enc.last_attn_loss.detach().cpu()))
    assert torch.isfinite(enc.last_attn_loss), "non-finite attn_loss"

    # Attention weights sum to 1 (per crystal) via a tiny direct check
    x = torch.randn(5, 256, device=out.device, dtype=out.dtype)
    msg, attn = enc.attn_pool(x, return_attention=True)
    print("attn.shape:", tuple(attn.shape), "sum:", float(attn.sum().detach().cpu()))
    assert attn.shape == (1, 5)
    assert torch.allclose(attn.sum(), torch.ones((), device=attn.device), atol=1e-5)
    assert msg.shape == (1, 256)

    # Grad flows through attention compressor
    loss = out.sum() + 0.1 * enc.last_attn_loss
    loss.backward()
    grads = [p.grad for n, p in enc.named_parameters() if p.requires_grad and p.grad is not None]
    assert grads, "expected grads on attn_pool"
    print("SMOKE OK (frozen UMA l0/l1/l2 invariants + attention)")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print("SMOKE FAIL:", type(exc).__name__, exc)
        raise
