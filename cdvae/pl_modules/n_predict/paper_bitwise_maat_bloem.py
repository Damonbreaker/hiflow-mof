import torch
from torch import Tensor
import math
import warnings
from typing import Tuple, Optional

def binary(x, bits, signed=False):
    """
    https://stackoverflow.com/questions/55918468/convert-integer-to-pytorch-tensor-of-binary-bits

    If signed=True, uses signed-magnitude encoding: first bit is sign (1=negative),
    remaining bits encode abs(x). This matches the paper's definition:
        d(x) = (2*x_1 - 1) * (x_2 * 2^0 + x_3 * 2^1 + ... + x_k * 2^(k-2))

    :param x:
    :param bits:
    :param signed:
    :return:
    """
    if not isinstance(x, Tensor):
        x = torch.tensor(x)
    x = x.to(torch.long)

    if signed:
        sign = (x < 0).unsqueeze(-1)                       # [..., 1]
        mag = x.abs()
        mag_bits = bits - 1
        mask = 2 ** torch.arange(mag_bits, device=x.device, dtype=mag.dtype)
        if mag.max() >= (2 ** mag_bits):
            warnings.warn(f"|x| contains values larger than 2^{mag_bits}", RuntimeWarning, stacklevel=2)
        mag_enc = mag.unsqueeze(-1).bitwise_and(mask).ne(0) # [..., mag_bits]
        return torch.cat([sign, mag_enc], dim=-1)            # [..., bits]

    mask = 2 ** torch.arange(bits, device=x.device, dtype=x.dtype)
    if x.max() >= (2 ** bits):
        warnings.warn("x contains values larger than 2^bits", RuntimeWarning, stacklevel=2)
    return x.unsqueeze(-1).bitwise_and(mask).ne(0)

def from_binary(x, bits, base=2, signed=False):
    '''
    fn to convert binary string to ints

    If signed=True, first bit is sign (1=negative), remaining bits are magnitude.
    '''
    if signed:
        sign = x[..., :1]                                    # [..., 1]
        mag = x[..., 1:]                                     # [..., bits-1]
        mag_bits = bits - 1
        mask_ = base ** torch.arange(mag_bits, device=x.device, dtype=x.dtype)
        mask_ = mask_.expand_as(mag)
        magnitude = (mag * mask_).sum(dim=-1)                # [...]
        return torch.where(sign.squeeze(-1) > 0.5, -magnitude, magnitude)

    mask_ = base ** torch.arange(bits, device=x.device, dtype=x.dtype).repeat(math.prod(x.shape[:-1])).view(x.size())
    return (x * mask_).sum(dim=-1)

def logprob(logits: Tensor, target: Tensor, reduction='none', set_='train', nbits=8, repeat_size=64*28*28, signed=False) -> Tensor:
    bit_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction=reduction)
    if set_ == 'train': # Apply weighted mask
        mask_ = 2**torch.arange(nbits, device=logits.device, dtype=logits.dtype).repeat(repeat_size).view(logits.size())
        bit_loss = bit_loss * mask_
    bit_loss = bit_loss.sum(dim=-1) # Sum across the bit dimension

    # p(0) = q(+0) + q(-0) for signed-magnitude (both encodings map to 0)
    if signed:
        import torch.nn.functional as F
        log_p = F.logsigmoid(logits)        # log(p_i)
        log_1mp = F.logsigmoid(-logits)     # log(1-p_i)

        # target=0 means all magnitude bits are 0, sign bit can be 0 or 1
        is_zero = (target[..., 1:].sum(dim=-1) == 0)  # magnitude bits all zero
        if is_zero.any():
            # log q(+0): sign=0, mag=0...0
            log_pos = log_1mp[..., 0] + log_1mp[..., 1:].sum(dim=-1)
            # log q(-0): sign=1, mag=0...0
            log_neg = log_p[..., 0] + log_1mp[..., 1:].sum(dim=-1)
            # log p(0) = log(q(+0) + q(-0)) = logsumexp
            log_p0 = torch.logsumexp(torch.stack([log_pos, log_neg], dim=-1), dim=-1)
            bit_loss = torch.where(is_zero, -log_p0, bit_loss)

    return bit_loss

def sample(logits:Tensor, temperature=1.0, signed=False):

    bits = logits.size(-1)

    if temperature > 0.0:
        probs = (logits / temperature).sigmoid()
        x = torch.bernoulli(probs)
    else: # argmax
        x = (logits > 0.0).to(torch.float)

    if signed:
        sign = x[..., :1]
        mag = x[..., 1:]
        mask = 2 ** torch.arange(bits - 1, device=logits.device, dtype=logits.dtype)
        magnitude = torch.sum(mag * mask.expand_as(mag), dim=-1)
        return torch.where(sign.squeeze(-1) > 0.5, -magnitude, magnitude).to(torch.long)

    mask = 2 ** torch.arange(bits, device=logits.device, dtype=logits.dtype)
    mask = mask.expand_as(logits)
    return torch.sum(x * mask, dim=-1).to(torch.long)

def means(logits:Tensor, temperature=1.0, signed=False):

    bits = logits.size(-1)
    probs = (logits / temperature).sigmoid()

    if signed:
        sign_prob = probs[..., 0]       # prob of sign bit being 1 (negative)
        mag_probs = probs[..., 1:]
        mask = 2 ** torch.arange(bits - 1, device=logits.device, dtype=logits.dtype)
        expected_mag = torch.sum(mag_probs * mask.expand_as(mag_probs), dim=-1)
        # E[X] = (1 - 2*p_sign) * E[|X|]
        return ((1 - 2 * sign_prob) * expected_mag).to(torch.long)

    mask = 2 ** torch.arange(bits, device=logits.device, dtype=logits.dtype)
    mask = mask.expand_as(logits)
    return torch.sum(probs * mask, dim=-1).to(torch.long)

def get_variance(logits: Tensor, signed=False) -> Tensor:
    """
    Compute variance for bitwise distribution.

    Each bit is independent Bernoulli with p = sigmoid(logit).

    Unsigned: X = sum(2^i * bit_i), Var[X] = sum(4^i * p_i * (1 - p_i))
    Signed: X = (1 - 2*sign) * sum(2^i * mag_i), computed via law of total variance.

    Args:
        logits: Logits for each bit, shape [..., nbits]
        signed: If True, first bit is sign bit

    Returns:
        Variance tensor, shape [...] (nbits dimension summed out)
    """
    nbits = logits.size(-1)
    probs = logits.sigmoid()

    if signed:
        p_s = probs[..., 0]             # sign bit probability
        mag_probs = probs[..., 1:]
        mag_bits = nbits - 1

        powers_of_2 = 2.0 ** torch.arange(mag_bits, device=logits.device, dtype=logits.dtype)
        powers_of_4 = 4.0 ** torch.arange(mag_bits, device=logits.device, dtype=logits.dtype)

        e_mag = (mag_probs * powers_of_2.expand_as(mag_probs)).sum(dim=-1)
        e_mag2 = (powers_of_4.expand_as(mag_probs) * mag_probs * (1 - mag_probs)).sum(dim=-1) + e_mag ** 2
        # Var[X] = E[mag^2] - (E[(1-2s)*mag])^2 = E[mag^2] - (1-2p_s)^2 * E[mag]^2
        #        = E[mag^2] - (1-2p_s)^2 * e_mag^2
        # But more precisely via law of total variance:
        # Var[X] = E_s[Var[X|s]] + Var_s[E[X|s]]
        #        = E[mag^2] - e_mag^2 + (2*p_s - 2*p_s^2) * (2*e_mag)^2 ...
        # Simpler: Var[X] = E[X^2] - E[X]^2, X = (1-2s)*M
        # E[X^2] = E[M^2] (sign squares out), E[X] = (1-2p_s)*e_mag
        return e_mag2 - ((1 - 2 * p_s) * e_mag) ** 2

    powers_of_4 = (4.0 ** torch.arange(nbits, device=logits.device, dtype=logits.dtype))
    powers_of_4 = powers_of_4.expand_as(probs)
    bit_variances = powers_of_4 * probs * (1 - probs)
    return bit_variances.sum(dim=-1)


def get_mean(logits: Tensor, signed=False) -> Tensor:
    """
    Compute mean for bitwise distribution.

    Unsigned: E[X] = sum(2^i * p_i)
    Signed: E[X] = (1 - 2*p_sign) * sum(2^i * p_mag_i)

    Args:
        logits: Logits for each bit, shape [..., nbits]
        signed: If True, first bit is sign bit

    Returns:
        Mean tensor, shape [...]
    """
    nbits = logits.size(-1)
    probs = logits.sigmoid()

    if signed:
        sign_prob = probs[..., 0]
        mag_probs = probs[..., 1:]
        powers_of_2 = 2.0 ** torch.arange(nbits - 1, device=logits.device, dtype=logits.dtype)
        expected_mag = (mag_probs * powers_of_2.expand_as(mag_probs)).sum(dim=-1)
        return (1 - 2 * sign_prob) * expected_mag

    powers_of_2 = (2.0 ** torch.arange(nbits, device=logits.device, dtype=logits.dtype))
    powers_of_2 = powers_of_2.expand_as(probs)
    return (probs * powers_of_2).sum(dim=-1)

def pmf(logits: Tensor, bound=(0, 255), span=None):
    """
    Compute full PMF over integer support.
    
    logits: [..., nbits] - logits for each bit
    bound: (lower, upper) - support range, must be compatible with nbits
    span: optional, for variable bounds (same pattern as other distributions)
    
    returns: pmf [..., K], support [K] (or [..., K] if span is used)
    """
    import torch.nn.functional as F
    
    l, u = bound
    nbits = logits.size(-1)
    
    # Create support (same pattern as other distributions)
    if isinstance(l, Tensor) and isinstance(u, Tensor) and span is not None:
        base_range = torch.arange(0, span, device=logits.device, dtype=logits.dtype)
        k = l.unsqueeze(-1) + base_range
    else:
        k = torch.arange(l, u + 1, device=logits.device, dtype=logits.dtype)
    
    # Convert support values to binary: [K, nbits]
    mask = 2 ** torch.arange(nbits, device=logits.device)
    binary = (k.long().unsqueeze(-1) & mask).ne(0).float()  # [K, nbits]
    
    # Log probabilities for each bit
    log_p = F.logsigmoid(logits)      # [..., nbits] = log(p)
    log_1mp = F.logsigmoid(-logits)   # [..., nbits] = log(1-p)
    
    # Expand for broadcasting
    log_p_exp = log_p.unsqueeze(-2)      # [..., 1, nbits]
    log_1mp_exp = log_1mp.unsqueeze(-2)  # [..., 1, nbits]
    
    # log P(v) = sum_i [ bit_i * log(p_i) + (1-bit_i) * log(1-p_i) ]
    log_prob = (binary * log_p_exp + (1 - binary) * log_1mp_exp).sum(dim=-1)
    # Shape: [..., K]
    
    p = torch.softmax(log_prob, dim=-1)
    
    return p, k

def k_under_pmf(k, logits):
    """
    Get probability of integer k under bitwise distribution.
    
    k: integer tensor [...] 
    logits: [..., nbits] logits for each bit
    
    P(k) = prod_i [ p_i^bit_i * (1-p_i)^(1-bit_i) ]
    """
    nbits = logits.size(-1)
    
    # Convert k to binary representation
    mask = 2 ** torch.arange(nbits, device=logits.device, dtype=torch.long)
    bits = (k.long() & mask).ne(0).float()  # [..., nbits]
    
    # log P(k) = sum_i [ bit_i * log(p_i) + (1-bit_i) * log(1-p_i) ]
    log_p = torch.nn.functional.logsigmoid(logits)       # log(p)
    log_1mp = torch.nn.functional.logsigmoid(-logits)    # log(1-p)
    
    log_prob = (bits * log_p + (1 - bits) * log_1mp).sum(-1)
    return log_prob.exp()
