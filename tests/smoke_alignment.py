"""Fast smoke checks for the CDVAE-to-CrystalFlow source contract."""

import torch

from aligned_pipeline.composition import composition_logits_to_atom_types


def main() -> None:
    num_atoms = torch.tensor([5, 3])
    logits = torch.full((8, 100), -20.0)
    # Crystal 1: O3 + Ti1 + Sr1 after exact apportionment.
    logits[:5, 7] = 3.0
    logits[:5, 21] = 2.0
    logits[:5, 37] = 2.0
    # Crystal 2 deliberately has many tied classes; count must remain exact.
    logits[5:, :7] = 0.0

    atom_types = composition_logits_to_atom_types(logits, num_atoms)
    assert atom_types.shape == (8,)
    assert atom_types.min() >= 1 and atom_types.max() <= 100
    assert torch.bincount(atom_types[:5], minlength=101).sum() == 5
    assert torch.bincount(atom_types[5:], minlength=101).sum() == 3
    print("SMOKE OK: exact composition apportionment and atomic-number range")


if __name__ == "__main__":
    main()
