"""Deterministic conversion of CDVAE composition logits to atom identities."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _largest_remainder_counts(probabilities: torch.Tensor, total: int) -> torch.Tensor:
    """Apportion ``total`` atoms without negative counts or rounding drift.

    Naively rounding ``probabilities * total`` can produce too many or too few
    atoms. Hamilton's largest-remainder method floors every quota, then assigns
    the remaining atoms to the largest fractional remainders.
    """
    if total < 1:
        raise ValueError(f"total must be positive, got {total}")
    if probabilities.ndim != 1:
        raise ValueError("probabilities must be one-dimensional")

    probabilities = probabilities.clamp_min(0)
    normalizer = probabilities.sum()
    if not torch.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("composition probabilities are not finite and positive")
    probabilities = probabilities / normalizer

    quotas = probabilities * float(total)
    counts = torch.floor(quotas).to(torch.long)
    remaining = total - int(counts.sum().item())
    if remaining:
        remainders = quotas - counts.to(quotas.dtype)
        winners = torch.topk(remainders, k=remaining, largest=True).indices
        counts[winners] += 1
    return counts


def composition_logits_to_atom_types(
    composition_logits: torch.Tensor,
    num_atoms: torch.Tensor,
) -> torch.Tensor:
    """Build one atomic-number vector per batch from CDVAE composition logits.

    CDVAE repeats a crystal-level composition distribution for each atom slot.
    We average those rows for numerical robustness, apportion exactly ``N``
    atoms, and return atomic numbers in ``[1, num_elements]``.
    """
    if num_atoms.ndim != 1:
        raise ValueError("num_atoms must have shape [batch]")
    expected_rows = int(num_atoms.sum().item())
    if composition_logits.ndim != 2 or composition_logits.shape[0] != expected_rows:
        raise ValueError(
            "composition_logits must have shape [sum(num_atoms), num_elements]; "
            f"got {tuple(composition_logits.shape)} for {expected_rows} atoms"
        )

    probabilities = F.softmax(composition_logits, dim=-1)
    atom_types = []
    offset = 0
    for n_tensor in num_atoms:
        n = int(n_tensor.item())
        crystal_probs = probabilities[offset : offset + n].mean(dim=0)
        counts = _largest_remainder_counts(crystal_probs, n)
        element_indices = torch.arange(
            counts.numel(), device=counts.device, dtype=torch.long
        )
        # CDVAE class index zero represents atomic number one.
        crystal_types = torch.repeat_interleave(element_indices + 1, counts)
        if crystal_types.numel() != n:
            raise RuntimeError("composition apportionment did not preserve atom count")
        atom_types.append(crystal_types)
        offset += n
    return torch.cat(atom_types, dim=0)

