"""Low-rank adapters for freezing a big MPNN and training small deltas."""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """``y = W x + (alpha/r) B A x`` with ``W`` frozen."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"expected nn.Linear, got {type(base)}")
        rank = int(rank)
        if rank < 1:
            raise ValueError("rank must be >= 1")
        self.base = base
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        in_f = int(base.in_features)
        out_f = int(base.out_features)
        self.lora_A = nn.Parameter(torch.zeros(rank, in_f))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        for param in self.base.parameters():
            param.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        # x: [..., in] -> A: [r, in] -> [..., r] -> B: [out, r]
        update = (x @ self.lora_A.t()) @ self.lora_B.t()
        return base + self.scaling * update


def inject_lora_linear(
    module: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 16.0,
    max_layers: int = 64,
) -> int:
    """Replace ``nn.Linear`` children with ``LoRALinear``. Returns count replaced."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and replaced < int(max_layers):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
            replaced += 1
        else:
            replaced += inject_lora_linear(
                child, rank=rank, alpha=alpha, max_layers=max_layers - replaced
            )
            if replaced >= int(max_layers):
                break
    return replaced


def freeze_except_lora(module: nn.Module) -> tuple[int, int]:
    """Freeze everything that is not a LoRA A/B parameter. Returns (frozen, live)."""
    frozen = live = 0
    for name, param in module.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            param.requires_grad_(True)
            live += int(param.numel())
        else:
            param.requires_grad_(False)
            frozen += int(param.numel())
    return frozen, live
