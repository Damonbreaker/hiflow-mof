import os
import pickle
from typing import Any

import hydra
import numpy as np
import omegaconf
import torch
import torch.nn.functional as F
import pandas as pd
from omegaconf import ValueNode
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Data

from diffcsp.common.utils import PROJECT_ROOT
from diffcsp.common.data_utils import (
    preprocess, preprocess_tensors, add_scaled_lattice_prop)


class SymData(Data):
    def __inc__(self, key: str, value: Any, *args, **kwargs) -> Any:
        if 'batch' in key and isinstance(value, Tensor):
            return int(value.max()) + 1
        elif 'index' in key or key == 'face':
            return self.num_nodes
        elif key == 'symm_map':
            return self.num_nodes
        else:
            return 0


class CrystDataset(Dataset):
    def __init__(
        self,
        name: ValueNode,
        path: ValueNode,
        niggli: ValueNode,
        primitive: ValueNode,
        graph_method: ValueNode,
        preprocess_workers: ValueNode,
        lattice_scale_method: ValueNode,
        save_path: ValueNode,
        tolerance: ValueNode,
        use_space_group: ValueNode,
        use_pos_index: ValueNode,
        prop: ValueNode,
        properties: ValueNode = None,
        conditions: ValueNode = None,
        uma_embeddings_path: ValueNode = None,
        **kwargs,
    ):
        super().__init__()
        self.path = path
        self.name = name
        self.niggli = niggli
        self.primitive = primitive
        self.graph_method = graph_method
        self.lattice_scale_method = lattice_scale_method
        self.use_space_group = use_space_group
        self.use_pos_index = use_pos_index
        self.tolerance = tolerance
        self.prop = prop
        self.properties = [] if properties is None else properties
        self.conditions = [] if conditions is None else conditions
        self.uma_embeddings_path = uma_embeddings_path

        self.preprocess(save_path, preprocess_workers, self.properties)
        self.uma_embeddings = self._load_uma_embeddings(uma_embeddings_path)

        add_scaled_lattice_prop(self.cached_data, lattice_scale_method)
        self.lattice_scaler = None
        self.scaler = None
        self.scalers = None

    @staticmethod
    def _load_uma_embeddings(uma_embeddings_path):
        """Load optional frozen UMA `[N_i,384]` features keyed by material ID."""
        if uma_embeddings_path in (None, "", "null"):
            return None
        payload = torch.load(uma_embeddings_path, map_location="cpu", weights_only=False)
        embeddings = payload.get("node_embeddings")
        material_ids = payload.get("material_ids")
        feature_dim = payload.get("feature_dim")
        if embeddings is None or material_ids is None:
            raise ValueError(
                "UMA embedding file must contain node_embeddings and material_ids"
            )
        if feature_dim is not None and int(feature_dim) != 384:
            raise ValueError(
                f"expected frozen UMA feature_dim=384, got {feature_dim}"
            )
        if len(embeddings) != len(material_ids):
            raise ValueError("UMA embedding material_ids and embeddings length differ")
        return {
            str(material_id): torch.as_tensor(embedding, dtype=torch.float32)
            for material_id, embedding in zip(material_ids, embeddings, strict=True)
        }

    def preprocess(self, save_path, preprocess_workers, properties):
        if os.path.exists(save_path):
            self.cached_data = torch.load(save_path, weights_only=False)
        else:
            cached_data = preprocess(
            self.path,
            preprocess_workers,
            niggli=self.niggli,
            primitive=self.primitive,
            graph_method=self.graph_method,
            prop_list=properties,
            use_space_group=self.use_space_group,
            tol=self.tolerance)
            torch.save(cached_data, save_path)
            self.cached_data = cached_data

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index):
        assert isinstance(index, int), "Only one item can be returned at one time."
        data_dict = self.cached_data[index]

        # scaler is set in DataModule set stage
        prop = self.scaler.transform(data_dict[self.prop])
        if isinstance(self.scalers, list):
            prop_dict = {
                key: scaler.transform(data_dict[key])
                for key, scaler in zip(self.properties, self.scalers, strict=True)
            }
        elif isinstance(self.scalers, dict):
            if any(prop not in self.scalers for prop in self.properties):
                raise ValueError(f"Property {prop} not found in scalers.")
            prop_dict = {
                key: scaler.transform(data_dict[key])
                for key, scaler in self.scalers.items()
            }
        else:
            raise ValueError("Scalers must be either a list or a dict.")

        (frac_coords, atom_types, lengths, angles, edge_indices,
         to_jimages, num_atoms, lattice_polar) = data_dict['graph_arrays']
        scaled_lattice = self.lattice_scaler.transform(
            torch.as_tensor(data_dict["scaled_lattice"], dtype=torch.float32)
        )

        # atom_coords are fractional coordinates
        # edge_index is incremented during batching
        # https://pytorch-geometric.readthedocs.io/en/latest/notes/batching.html
        data = SymData(
            frac_coords=torch.Tensor(frac_coords),
            atom_types=torch.LongTensor(atom_types),
            lengths=torch.Tensor(lengths).view(1, -1),
            angles=torch.Tensor(angles).view(1, -1),
            lattice_polar=torch.Tensor(lattice_polar).view(1, -1),
            edge_index=torch.LongTensor(edge_indices.T).contiguous(),  # shape (2, num_edges)
            to_jimages=torch.LongTensor(to_jimages),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,  # special attribute used for batching in pytorch geometric
            y=prop.view(1, -1),
            scaled_lattice=scaled_lattice.view(1, -1),
            **{
                key: val.view(1, -1)
                for key, val in prop_dict.items()
            }
        )
        if self.uma_embeddings is not None:
            material_id = str(data_dict["mp_id"])
            try:
                features = self.uma_embeddings[material_id]
            except KeyError as error:
                raise KeyError(
                    f"UMA embedding cache has no entry for material_id={material_id}"
                ) from error
            if tuple(features.shape) != (num_atoms, 384):
                raise ValueError(
                    "UMA embedding shape must be "
                    f"{(num_atoms, 384)} for {material_id}, got "
                    f"{tuple(features.shape)}"
                )
            data.uma_node_features = features

        # UMA-ALIGNED: optional CDVAE source fields are added by the
        # precomputation script. Keeping them optional preserves the original
        # CrystalFlow random-source training mode and cache compatibility.
        if "cdvae_source" in data_dict:
            source = data_dict["cdvae_source"]
            source_atom_types = torch.as_tensor(
                source["atom_types"], dtype=torch.long
            )
            if source_atom_types.numel() != num_atoms:
                raise ValueError(
                    "Cached CDVAE source atom count does not match graph_arrays"
                )
            data.cdvae_lengths = torch.as_tensor(
                source["lengths"], dtype=torch.float32
            ).view(1, 3)
            data.cdvae_angles = torch.as_tensor(
                source["angles"], dtype=torch.float32
            ).view(1, 3)
            data.cdvae_atom_types = source_atom_types
            data.cdvae_predicted_num_atoms = torch.as_tensor(
                [source["predicted_num_atoms"]], dtype=torch.long
            )

        if self.use_space_group:
            data.spacegroup = torch.LongTensor([data_dict['spacegroup']])
            data.ops = torch.Tensor(data_dict['wyckoff_ops'])
            data.anchor_index = torch.LongTensor(data_dict['anchors'])
            data.ops_inv = torch.linalg.pinv(data.ops[:,:3,:3])
            data.num_general_ops = len(data_dict['general_wyckoff_ops'])          # Nops
            data.general_ops = torch.Tensor(data_dict['general_wyckoff_ops'])     # (Nops, 4, 4)
            data.general_ops = F.pad(data.general_ops, (0, 0, 0, 0, 0, 192 - data.num_general_ops)).view(1, 192, 4, 4)
            data.symm_map = torch.LongTensor(data_dict['symm_map'])               # (Nops, Nat)
            data.symm_map = F.pad(data.symm_map, (0, 0, 0, 192 - data.num_general_ops)).transpose(-1, -2)  # (Nat, 192)


        if self.use_pos_index:
            pos_dic = {}
            indexes = []
            for atom in atom_types:
                pos_dic[atom] = pos_dic.get(atom, 0) + 1
                indexes.append(pos_dic[atom] - 1)
            data.index = torch.LongTensor(indexes)
        return data

    def __repr__(self) -> str:
        return f"CrystDataset({self.name=}, {self.path=})"


class TensorCrystDataset(Dataset):
    def __init__(self, crystal_array_list, niggli, primitive,
                 graph_method, preprocess_workers,
                 lattice_scale_method, **kwargs):
        super().__init__()
        self.niggli = niggli
        self.primitive = primitive
        self.graph_method = graph_method
        self.lattice_scale_method = lattice_scale_method

        self.cached_data = preprocess_tensors(
            crystal_array_list,
            niggli=self.niggli,
            primitive=self.primitive,
            graph_method=self.graph_method)

        add_scaled_lattice_prop(self.cached_data, lattice_scale_method)
        self.lattice_scaler = None
        self.scaler = None

    def __len__(self) -> int:
        return len(self.cached_data)

    def __getitem__(self, index):
        data_dict = self.cached_data[index]

        (frac_coords, atom_types, lengths, angles, edge_indices,
         to_jimages, num_atoms, lattice_polar) = data_dict['graph_arrays']

        # atom_coords are fractional coordinates
        # edge_index is incremented during batching
        # https://pytorch-geometric.readthedocs.io/en/latest/notes/batching.html
        data = Data(
            frac_coords=torch.Tensor(frac_coords),
            atom_types=torch.LongTensor(atom_types),
            lengths=torch.Tensor(lengths).view(1, -1),
            angles=torch.Tensor(angles).view(1, -1),
            lattice_polar=torch.Tensor(lattice_polar).view(1, -1),
            edge_index=torch.LongTensor(edge_indices.T).contiguous(),  # shape (2, num_edges)
            to_jimages=torch.LongTensor(to_jimages),
            num_atoms=num_atoms,
            num_bonds=edge_indices.shape[0],
            num_nodes=num_atoms,  # special attribute used for batching in pytorch geometric
        )
        return data

    def __repr__(self) -> str:
        return f"TensorCrystDataset(len: {len(self.cached_data)})"



@hydra.main(
    config_path=str(PROJECT_ROOT / "conf" / "crystalflow"),
    config_name="default",
    version_base="1.3",
)
def main(cfg: omegaconf.DictConfig):
    from torch_geometric.data import Batch
    from diffcsp.common.data_utils import get_scaler_from_data_list
    dataset: CrystDataset = hydra.utils.instantiate(
        cfg.data.datamodule.datasets.train, _recursive_=False
    )
    dataset.lattice_scaler = get_scaler_from_data_list(dataset.cached_data, key='scaled_lattice')
    dataset.scaler = get_scaler_from_data_list(dataset.cached_data, key=dataset.prop)
    dataset.scalers = [get_scaler_from_data_list(dataset.cached_data, key=key) for key in dataset.properties]

    for valcfg in cfg.data.datamodule.datasets.val:
        hydra.utils.instantiate(valcfg, _recursive_=False)
    for testcfg in cfg.data.datamodule.datasets.test:
        hydra.utils.instantiate(testcfg, _recursive_=False)

    print("One Sample fields:")
    s = dataset[0]
    print("  frac_coords:", s.frac_coords.shape)
    print("  atom_types: ", s.atom_types.shape)
    print("  lengths:    ", s.lengths)
    print("  angles:     ", s.angles)
    print("  num_atoms:  ", s.num_atoms)
    print("  edge_index: ", s.edge_index.shape)

    batch = Batch.from_data_list([dataset[0], dataset[1]])
    print("Batch num_atoms:", batch.num_atoms)
    print("Batch frac_coords:", batch.frac_coords.shape)
    return batch


if __name__ == "__main__":
    main()
