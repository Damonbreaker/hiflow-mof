"""Step 3: save UMA node embeddings for all Perov splits.

Each crystal is stored as [N, 384] = l0(128) + ||l1||(128) + ||l2||(128).

  python scripts/03_save_uma_embeddings.py --device cuda --batch-size 8
  python scripts/03_save_uma_embeddings.py --splits train --overwrite

Output:
  outputs/uma_embeddings/perov_5/{train,val,test}_uma_l012.pt
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import isolate_pack  # noqa: E402

PACK_ROOT = isolate_pack()

import argparse
import os
import time

import hydra
import omegaconf
import torch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from cdvae.pl_modules.encoder_uma import (
    UMAEncoderWrap,
    UMA_CHANNEL_DIM,
    UMA_L012_FEATURE_DIM,
)
from diffcsp.common.data_utils import get_scaler_from_data_list
from diffcsp.pl_data.dataset import CrystDataset


def _dataset_stem(cfg: omegaconf.DictConfig) -> str:
    return Path(str(cfg.data.root_path)).name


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


def _build_encoder(checkpoint: str | None, device: torch.device) -> UMAEncoderWrap:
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
        checkpoint=checkpoint,
    )
    return encoder.to(device)


@torch.no_grad()
def _encode_dataset(
    encoder: UMAEncoderWrap,
    dataset: CrystDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )
    node_embeddings: list[torch.Tensor] = []
    num_atoms_rows: list[int] = []

    for batch in tqdm(loader, desc=f"UMA {dataset.name}", unit="batch"):
        batch = batch.to(device)
        for nodes in encoder.encode_nodes(batch):
            if nodes.shape[-1] != UMA_L012_FEATURE_DIM:
                raise RuntimeError(
                    f"expected feature dim {UMA_L012_FEATURE_DIM}, got {nodes.shape}"
                )
            node_embeddings.append(nodes.detach().cpu())
        num_atoms_rows.extend(int(n) for n in batch.num_atoms.detach().cpu().tolist())

    if len(node_embeddings) != len(dataset):
        raise RuntimeError(
            f"count mismatch: {len(node_embeddings)} embeddings vs "
            f"{len(dataset)} crystals"
        )
    return node_embeddings, torch.tensor(num_atoms_rows, dtype=torch.long)


def _save_split(
    *,
    encoder: UMAEncoderWrap,
    dataset_cfg: omegaconf.DictConfig,
    split: str,
    output_dir: Path,
    batch_size: int,
    device: torch.device,
    dataset_stem: str,
    checkpoint: str | None,
    overwrite: bool,
) -> Path:
    out_path = output_dir / dataset_stem / f"{split}_uma_l012.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.exists() and not overwrite:
        print(f"[skip] {out_path} exists (use --overwrite to replace)")
        return out_path

    dataset: CrystDataset = hydra.utils.instantiate(dataset_cfg, _recursive_=False)
    _attach_scalers(dataset)
    material_ids = [row["mp_id"] for row in dataset.cached_data]

    print(f"\n=== split={split} crystals={len(dataset)} batch_size={batch_size} ===")
    t0 = time.time()
    node_embeddings, num_atoms = _encode_dataset(
        encoder, dataset, batch_size, device
    )
    elapsed = time.time() - t0

    payload = {
        "split": split,
        "dataset": dataset_stem,
        "feature_dim": UMA_L012_FEATURE_DIM,
        "representation": "l0_l1_l2",
        "model_name": "uma-s-1p2",
        "task_name": "odac",
        "num_crystals": len(dataset),
        "material_ids": material_ids,
        "num_atoms": num_atoms,
        "node_embeddings": node_embeddings,
        "metadata": {
            "checkpoint": checkpoint,
            "elapsed_sec": elapsed,
            "crystals_per_sec": len(dataset) / max(elapsed, 1e-6),
            "cache_graph_method": str(dataset.graph_method),
            "uma_graph": "fairchem_otf_graph",
        },
    }
    torch.save(payload, out_path)
    print(
        f"saved {len(dataset)} crystals -> {out_path} "
        f"({elapsed / 60:.1f} min, {len(dataset) / max(elapsed, 1e-6):.2f} cry/s)"
    )
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PACK_ROOT / "outputs" / "uma_embeddings",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--checkpoint",
        default=os.environ.get("UMA_CHECKPOINT"),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
    )
    args, hydra_overrides = parser.parse_known_args()

    device = torch.device(args.device)
    with hydra.initialize_config_dir(
        version_base="1.3",
        config_dir=str(PACK_ROOT / "conf"),
    ):
        cfg = hydra.compose(config_name="config", overrides=hydra_overrides)

    dataset_stem = _dataset_stem(cfg)
    print(f"dataset: {dataset_stem}")
    print(f"output:  {args.output_dir / dataset_stem}")
    print(f"splits:  {args.splits}")
    print(f"feature: [N, {UMA_L012_FEATURE_DIM}] per crystal")

    encoder = _build_encoder(args.checkpoint, device)

    split_cfgs = {
        "train": cfg.data.datasets.train,
        "val": cfg.data.datasets.val,
        "test": cfg.data.datasets.test,
    }

    for split in args.splits:
        if split == "train":
            ds_cfg = split_cfgs["train"]
        else:
            entries = split_cfgs[split]
            if not entries:
                print(f"[skip] no {split} config")
                continue
            ds_cfg = entries[0]

        _save_split(
            encoder=encoder,
            dataset_cfg=ds_cfg,
            split=split,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            device=device,
            dataset_stem=dataset_stem,
            checkpoint=args.checkpoint,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
