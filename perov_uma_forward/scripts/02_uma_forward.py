"""Step 2: UMA s-1p2 (task=odac) smoke test on a few crystals.

Per crystal: encode_nodes returns [N, 384] = l0(128) + ||l1||(128) + ||l2||(128).

  python scripts/02_uma_forward.py --device cuda --batch-size 5
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import isolate_pack  # noqa: E402

PACK_ROOT = isolate_pack()

import argparse
import os

import hydra
import omegaconf
import torch
from torch_geometric.data import Batch

from cdvae.pl_modules.encoder_uma import (
    UMAEncoderWrap,
    UMA_CHANNEL_DIM,
    UMA_L012_FEATURE_DIM,
)
from diffcsp.common.data_utils import get_scaler_from_data_list
from diffcsp.pl_data.dataset import CrystDataset


def _attach_scalers(dataset: CrystDataset) -> None:
    dataset.lattice_scaler = get_scaler_from_data_list(
        dataset.cached_data, key="scaled_lattice"
    )
    dataset.scaler = get_scaler_from_data_list(
        dataset.cached_data, key=dataset.prop
    )
    dataset.scalers = {
        key: get_scaler_from_data_list(dataset.cached_data, key=key)
        for key in dataset.properties
    }


def _load_batch(cfg: omegaconf.DictConfig, n: int = 2) -> Batch:
    dataset: CrystDataset = hydra.utils.instantiate(
        cfg.data.datasets.train, _recursive_=False
    )
    _attach_scalers(dataset)
    n = min(n, len(dataset))
    return Batch.from_data_list([dataset[i] for i in range(n)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="number of crystals for smoke test (not the full dataset)",
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("UMA_CHECKPOINT"),
    )
    args, hydra_overrides = parser.parse_known_args()

    device = torch.device(args.device)

    with hydra.initialize_config_dir(
        version_base="1.3",
        config_dir=str(PACK_ROOT / "conf"),
    ):
        cfg = hydra.compose(config_name="config", overrides=hydra_overrides)

    batch = _load_batch(cfg, n=args.batch_size)
    batch = batch.to(device)

    encoder = UMAEncoderWrap(
        num_targets=UMA_L012_FEATURE_DIM,
        model_name="uma-s-1p2",
        task_name="odac",
        freeze=True,
        node_dim=UMA_CHANNEL_DIM,
        representation="l0_l1_l2",
        node_feature_dim=UMA_L012_FEATURE_DIM,
        readout="mean",
        device=str(device),
        checkpoint=args.checkpoint,
    ).to(device)

    print(f"UMA checkpoint: {args.checkpoint or '(FairChem pretrained download)'}")
    print(f"encoder: {__import__('cdvae.pl_modules.encoder_uma', fromlist=['x']).__file__}")
    print("UMA graph: FairChem otf_graph=True (on-the-fly; not CrystalNN from cache)")
    print(f"device: {device}")
    print(f"batch crystals: {batch.num_graphs}")
    print(f"total atoms: {batch.frac_coords.shape[0]}")
    print(
        f"node irrep layout: N x ({UMA_CHANNEL_DIM}+{UMA_CHANNEL_DIM}+{UMA_CHANNEL_DIM})"
        f" = N x {UMA_L012_FEATURE_DIM}"
    )

    node_features = encoder.encode_nodes(batch)

    print("\n--- per-crystal node features [N, 128+128+128] ---")
    for i, nodes in enumerate(node_features):
        n_atoms = int(batch.num_atoms[i].item())
        print(
            f"  crystal {i}: shape={tuple(nodes.shape)} "
            f"(N={n_atoms}, D={nodes.shape[-1]})"
        )
        assert nodes.shape == (n_atoms, UMA_L012_FEATURE_DIM), nodes.shape

    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    print(f"\ntrainable encoder params: {trainable:,} (expect 0 with Identity fusion)")


if __name__ == "__main__":
    main()
