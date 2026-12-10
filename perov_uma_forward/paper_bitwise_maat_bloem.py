"""Maat & Bloem (2026) bitwise integer distribution (vendored for standalone pack)."""
import math
import warnings
from typing import Optional, Tuple

import torch
from torch import Tensor


def binary(x, bits, signed=False):
    if not isinstance(x, Tensor):
        x = torch.tensor(x)
    x = x.to(torch.long)

    if signed:
        sign = (x < 0).unsqueeze(-1)
        mag = x.abs()
        mag_bits = bits - 1
        mask = 2 ** torch.arange(mag_bits, device=x.device, dtype=mag.dtype)
        if mag.max() >= (2 ** mag_bits):
            warnings.warn(
                f"|x| contains values larger than 2^{mag_bits}",
                RuntimeWarning,
                stacklevel=2,
            )
        mag_enc = mag.unsqueeze(-1).bitwise_and(mask).ne(0)
        return torch.cat([sign, mag_enc], dim=-1)

    mask = 2 ** torch.arange(bits, device=x.device, dtype=x.dtype)
    if x.max() >= (2 ** bits):
        warnings.warn(
            "x contains values larger than 2^bits", RuntimeWarning, stacklevel=2
        )
    return x.unsqueeze(-1).bitwise_and(mask).ne(0)


def from_binary(x, bits, base=2, signed=False):
    if signed:
        sign = x[..., :1]
        mag = x[..., 1:]
        mag_bits = bits - 1
        mask_ = base ** torch.arange(mag_bits, device=x.device, dtype=x.dtype)
        mask_ = mask_.expand_as(mag)
        magnitude = (mag * mask_).sum(dim=-1)
        return torch.where(sign.squeeze(-1) > 0.5, -magnitude, magnitude)

    mask_ = (
        base
        ** torch.arange(bits, device=x.device, dtype=x.dtype)
        .repeat(math.prod(x.shape[:-1]))
        .view(x.size())
    )
    return (x * mask_).sum(dim=-1)


def logprob(
    logits: Tensor,
    target: Tensor,
    reduction="none",
    set_="train",
    nbits=8,
    repeat_size=64 * 28 * 28,
    signed=False,
) -> Tensor:
    bit_loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, reduction=reduction
    )
    if set_ == "train":
        mask_ = (
            2
            ** torch.arange(nbits, device=logits.device, dtype=logits.dtype)
            .repeat(repeat_size)
            .view(logits.size())
        )
        bit_loss = bit_loss * mask_
    bit_loss = bit_loss.sum(dim=-1)

    if signed:
        import torch.nn.functional as F

        log_p = F.logsigmoid(logits)
        log_1mp = F.logsigmoid(-logits)
        is_zero = target[..., 1:].sum(dim=-1) == 0
        if is_zero.any():
            log_pos = log_1mp[..., 0] + log_1mp[..., 1:].sum(dim=-1)
            log_neg = log_p[..., 0] + log_1mp[..., 1:].sum(dim=-1)
            log_p0 = torch.logsumexp(torch.stack([log_pos, log_neg], dim=-1), dim=-1)
            bit_loss = torch.where(is_zero, -log_p0, bit_loss)

    return bit_loss


def get_mean(logits: Tensor, signed=False) -> Tensor:
    nbits = logits.size(-1)
    probs = logits.sigmoid()

    if signed:
        sign_prob = probs[..., 0]
        mag_probs = probs[..., 1:]
        powers_of_2 = 2.0 ** torch.arange(
            nbits - 1, device=logits.device, dtype=logits.dtype
        )
        expected_mag = (mag_probs * powers_of_2.expand_as(mag_probs)).sum(dim=-1)
        return (1 - 2 * sign_prob) * expected_mag

    powers_of_2 = 2.0 ** torch.arange(nbits, device=logits.device, dtype=logits.dtype)
    powers_of_2 = powers_of_2.expand_as(probs)
    return (probs * powers_of_2).sum(dim=-1)
