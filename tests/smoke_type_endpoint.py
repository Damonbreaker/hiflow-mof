"""Fast contract checks for categorical endpoint type correction."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from diffcsp.pl_modules.type_module import TypeTableModule


def main() -> None:
    table = TypeTableModule()

    # The continuous flow target must point from composition-derived source
    # types at t=0 to GT types at t=1.
    source_types = torch.tensor([24, 77])  # Cr, Ir
    target_types = torch.tensor([22, 76])  # Ti, Os
    source_features = table(source_types)
    target_features = table(target_types)
    velocity = target_features - source_features
    assert torch.equal(source_features + velocity, target_features)

    # Categorical endpoint logits choose real atomic numbers and the resulting
    # discrete re-projection changes the next flow state.
    endpoint_logits = torch.full((2, 100), -20.0)
    endpoint_logits[0, 21] = 20.0  # Ti (atomic number 22)
    endpoint_logits[1, 75] = 20.0  # Os (atomic number 76)
    corrected_types = endpoint_logits.argmax(dim=-1) + 1
    assert torch.equal(corrected_types, target_types)
    corrected_features = table(corrected_types)
    assert torch.equal(table.decode_types(corrected_features), target_types)
    assert not torch.equal(corrected_features, source_features)

    # Endpoint CE measures atom identity, unlike velocity MSE.
    assert F.cross_entropy(endpoint_logits, target_types - 1).item() < 1e-6
    print("type endpoint smoke checks passed")


if __name__ == "__main__":
    main()
