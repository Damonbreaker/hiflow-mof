"""Slot alignment of predicted hard atom types to the training target."""

from __future__ import annotations

import torch


def align_types_to_target(
    pred_types: torch.Tensor,
    target_types: torch.Tensor,
    num_atoms: torch.Tensor,
) -> torch.Tensor:
    """Permute predicted types within each crystal to maximise slot agreement.

    Predicted atoms of element ``e`` first occupy (random) target slots that
    also hold ``e``; the remaining predicted atoms fill the leftover slots in
    random order. Per-crystal counts are preserved, so the type flow only has
    to correct genuine composition errors rather than an arbitrary ordering.
    """
    if pred_types.shape != target_types.shape:
        raise ValueError(
            "pred_types and target_types must have the same shape, got "
            f"{tuple(pred_types.shape)} and {tuple(target_types.shape)}"
        )
    aligned = torch.empty_like(pred_types)
    offset = 0
    for n_tensor in num_atoms:
        n = int(n_tensor.item())
        pred = pred_types[offset : offset + n]
        target = target_types[offset : offset + n]
        out = torch.empty_like(pred)
        filled = torch.zeros(n, dtype=torch.bool, device=pred.device)
        leftovers = []
        elements, counts = torch.unique(pred, return_counts=True)
        for element, count in zip(elements.tolist(), counts.tolist()):
            slots = (target == element).nonzero(as_tuple=True)[0]
            slots = slots[torch.randperm(slots.numel(), device=slots.device)]
            k = min(count, slots.numel())
            out[slots[:k]] = element
            filled[slots[:k]] = True
            if count > k:
                leftovers.append(
                    torch.full((count - k,), element, dtype=pred.dtype, device=pred.device)
                )
        free = (~filled).nonzero(as_tuple=True)[0]
        if leftovers:
            rest = torch.cat(leftovers)
            out[free] = rest[torch.randperm(rest.numel(), device=rest.device)]
        aligned[offset : offset + n] = out
        offset += n
    return aligned
