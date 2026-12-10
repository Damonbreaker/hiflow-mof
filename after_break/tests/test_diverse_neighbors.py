"""The five neighbors are five different MOFs."""

import torch

from after_break.property_cloud import PropertyCloud


def _cloud():
    names = ["query", "query", "other", "other", "third"]
    return PropertyCloud(
        {
            "material_ids": ["a", "b", "c", "d", "e"],
            "energy_total": torch.tensor([0.0, 0.1, 0.2, 5.0, 0.15]),
            "num_atoms": torch.tensor([2, 2, 2, 2, 2]),
            "lengths": torch.zeros(5, 3),
            "angles": torch.zeros(5, 3),
            "atom_types": torch.ones(10, dtype=torch.long),
            "frac_coords": torch.zeros(10, 3),
            "offsets": torch.arange(6) * 2,
            "mof_name": names,
        }
    )


def test_nearest_diverse_skips_same_mof_and_repeats():
    hits = _cloud().nearest_diverse(0.0, 2, "query")
    assert hits == [4, 2]


if __name__ == "__main__":
    test_nearest_diverse_skips_same_mof_and_repeats()
    print("diverse neighbors ok")
