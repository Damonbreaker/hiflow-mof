"""Step 1: load crystals the CrystalFlow way (CSV -> cache -> SymData -> Batch).

Run from repo root with PROJECT_ROOT set (see .env):

  python scripts/01_test_cryst_dataset.py
  python scripts/01_test_cryst_dataset.py data=perov_5
  python scripts/01_test_cryst_dataset.py data=mp_20_joint
"""

from __future__ import annotations

import sys
from pathlib import Path

import hydra
import omegaconf
from torch_geometric.data import Batch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from diffcsp.common.utils import PROJECT_ROOT
from diffcsp.common.data_utils import get_scaler_from_data_list
from diffcsp.pl_data.dataset import CrystDataset


@hydra.main(
    config_path=str(PROJECT_ROOT / "conf" / "crystalflow"),
    config_name="default",
    version_base="1.3",
)
def main(cfg: omegaconf.DictConfig) -> Batch:
    dataset: CrystDataset = hydra.utils.instantiate(
        cfg.data.datamodule.datasets.train, _recursive_=False
    )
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

    print(f"dataset: {dataset}")
    print(f"cached crystals: {len(dataset)}")
    print(f"graph_method: {dataset.graph_method}")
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
