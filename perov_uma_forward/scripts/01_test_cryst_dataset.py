"""Step 1: CSV -> pymatgen cache -> PyG Batch smoke test.

  python scripts/01_test_cryst_dataset.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Pack-local imports only — must run before cdvae/diffcsp.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bootstrap import isolate_pack  # noqa: E402

PACK_ROOT = isolate_pack()

import hydra
import omegaconf
from torch_geometric.data import Batch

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


@hydra.main(
    config_path=str(PACK_ROOT / "conf"),
    config_name="config",
    version_base="1.3",
)
def main(cfg: omegaconf.DictConfig) -> Batch:
    dataset: CrystDataset = hydra.utils.instantiate(
        cfg.data.datasets.train, _recursive_=False
    )
    _attach_scalers(dataset)

    print(f"dataset: {dataset}")
    print(f"cached crystals: {len(dataset)}")
    print(f"graph_method (cache): {dataset.graph_method}  # none = no CrystalNN in .pt")
    print("UMA graph: FairChem otf_graph=True (built at forward time, not from edge_index)")
    print(f"use_space_group: {dataset.use_space_group}")

    sample = dataset[0]
    print("\n--- sample[0] ---")
    print("frac_coords:", sample.frac_coords.shape)
    print("atom_types: ", sample.atom_types.shape)
    print("lengths:    ", sample.lengths)
    print("angles:     ", sample.angles)
    print("num_atoms:  ", sample.num_atoms)
    print("edge_index: ", sample.edge_index.shape)

    batch = Batch.from_data_list([dataset[0], dataset[1]])
    print("\n--- batch (2 crystals) ---")
    print("num_atoms:", batch.num_atoms.tolist())
    print("frac_coords:", batch.frac_coords.shape)
    print("batch size:", batch.num_graphs)
    return batch


if __name__ == "__main__":
    main()
