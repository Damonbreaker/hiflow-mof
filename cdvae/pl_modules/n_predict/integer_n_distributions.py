"""
Integer N distributions from Maat & Bloem (2026) "Predicting integers from continuous parameters".

Bounded support [n_min, n_max] for MOF atom counts (default 1..50).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

NLossName = Literal["dalap", "bitwise", "dnormal", "mse", "ddpn"]

DEFAULT_N_MIN = 1
DEFAULT_N_MAX = 50


def _log_gamma_pow(gamma: torch.Tensor, exp: torch.Tensor) -> torch.Tensor:
    gamma = gamma.clamp(1e-6, 1.0 - 1e-6)
    return exp * torch.log(gamma)


def dalap_bounded_log_partition(
    mu: torch.Tensor,
    gamma: torch.Tensor,
    n_min: int,
    n_max: int,
) -> torch.Tensor:
    """log z for Dalap on [n_min, n_max] (paper Eq. bounded partition)."""
    l = float(n_min)
    u = float(n_max)
    floor_mu = torch.floor(mu)
    ceil_mu = torch.ceil(mu)
    f = mu - floor_mu
    c = ceil_mu - mu
    gamma = gamma.clamp(1e-6, 1.0 - 1e-6)

    t1 = torch.exp(_log_gamma_pow(gamma, f))
    t2 = torch.exp(_log_gamma_pow(gamma, c))
    t3 = torch.exp(_log_gamma_pow(gamma, 1.0 + mu - l))
    t4 = torch.exp(_log_gamma_pow(gamma, 1.0 - mu + u))
    z_num = (t1 + t2 - t3 - t4).clamp(min=1e-12)
    one_m_gamma = (1.0 - gamma).clamp(min=1e-6)
    return torch.log(z_num) - torch.log(one_m_gamma)


def dalap_bounded_log_prob(
    n: torch.Tensor,
    mu: torch.Tensor,
    gamma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    """log p(n | mu, gamma) on [n_min, n_max]."""
    gamma = gamma.clamp(1e-6, 1.0 - 1e-6)
    log_z = dalap_bounded_log_partition(mu, gamma, n_min, n_max)
    abs_diff = torch.abs(n.float() - mu)
    return torch.log(1.0 - gamma) - log_z + abs_diff * torch.log(gamma)


def dalap_nll(
    n: torch.Tensor,
    mu: torch.Tensor,
    gamma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    return -dalap_bounded_log_prob(n, mu, gamma, n_min=n_min, n_max=n_max)


def dalap_point_predict(mu: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    pred = torch.round(mu)
    return pred.clamp(n_min, n_max)


def _num_bits_for_range(n_min: int, n_max: int) -> int:
    span = max(n_max - n_min, 1)
    return max(1, int(math.ceil(math.log2(span + 1))))


def _load_paper_bitwise():
    """Import official Maat & Bloem bitwise module (vendored paper_repo)."""
    import importlib.util
    import sys
    from pathlib import Path

    here = Path(__file__).resolve().parent
    candidates = [
        # cdvae_stepwise: pipelines/bitwise/paper_repo/...
        here.parents[1]
        / "bitwise"
        / "paper_repo"
        / "integer_distributions"
        / "bitwise"
        / "bitwise.py",
        # Inverse-Design-MOF-pipeline / local vendor next to this file
        here / "paper_bitwise_maat_bloem.py",
        # optional nest under 6_globalheads/paper_repo
        here
        / "paper_repo"
        / "integer_distributions"
        / "bitwise"
        / "bitwise.py",
    ]
    paper_bw = next((p for p in candidates if p.is_file()), None)
    if paper_bw is None:
        raise FileNotFoundError(
            "Paper bitwise module not found. Tried:\n  "
            + "\n  ".join(str(p) for p in candidates)
        )
    # Prefer package import if paper_repo is on path.
    if paper_bw.name == "bitwise.py" and paper_bw.parent.name == "bitwise":
        paper_repo = paper_bw.parents[2]
        if str(paper_repo) not in sys.path:
            sys.path.insert(0, str(paper_repo))
        try:
            from integer_distributions.bitwise import bitwise as mod  # type: ignore

            return mod
        except Exception:
            pass
    spec = importlib.util.spec_from_file_location(
        "paper_bitwise_maat_bloem", paper_bw
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {paper_bw}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_PAPER_BW = None


def _paper_bw():
    global _PAPER_BW
    if _PAPER_BW is None:
        _PAPER_BW = _load_paper_bitwise()
    return _PAPER_BW


def int_to_bits(n: torch.Tensor, n_bits: int, n_min: int) -> torch.Tensor:
    """n -> (..., n_bits) float {0,1}, encoding (n - n_min) via paper ``binary``."""
    idx = (n.long() - int(n_min)).clamp(min=0)
    return _paper_bw().binary(idx, n_bits, signed=False).to(dtype=torch.float32)


def bits_to_int(bits: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    """Hard bits / probs → int in [n_min, n_max] via paper ``from_binary``."""
    bw = _paper_bw()
    n_bits = int(bits.shape[-1])
    # from_binary expects bit values; threshold soft probs like argmax decode.
    hard = (bits >= 0.5).to(dtype=bits.dtype)
    offset = bw.from_binary(hard, n_bits, signed=False).long()
    return (offset + int(n_min)).clamp(int(n_min), int(n_max))


def bitwise_nll(
    logits: torch.Tensor,
    n: torch.Tensor,
    n_bits: int,
    n_min: int = DEFAULT_N_MIN,
    *,
    weighted: bool = True,
) -> torch.Tensor:
    """
    Paper Bitwise NLL (Maat & Bloem ``bitwise.logprob``).

    - Target bits: paper ``binary(n - n_min)`` (unsigned, LSB = 2^0).
    - Train (weighted=True): BCE × 2^i per bit then sum — paper ``set_='train'``.
    - Eval (weighted=False): unweighted BCE sum — paper val/test path.
    """
    bw = _paper_bw()
    idx = (n.long() - int(n_min)).clamp(min=0)
    target = bw.binary(idx, n_bits, signed=False).to(dtype=logits.dtype)
    # logprob expects matching shapes; flatten batch then restore.
    flat_logits = logits.reshape(-1, n_bits)
    flat_target = target.reshape(-1, n_bits)
    set_ = "train" if weighted else "val"
    loss = bw.logprob(
        flat_logits,
        flat_target,
        reduction="none",
        set_=set_,
        nbits=n_bits,
        repeat_size=flat_logits.shape[0],
        signed=False,
    )
    return loss.reshape(logits.shape[:-1]) if logits.dim() > 1 else loss.reshape(-1)


def bitwise_predict(
    logits: torch.Tensor,
    n_min: int,
    n_max: int,
) -> torch.Tensor:
    """
    Point estimate via paper ``get_mean`` (E[X] from bit probs), then round+clamp.

    Matches tabular decode spirit (expected integer under independent Bernoullis)
    rather than hard ≥0.5 bit thresholding.
    """
    bw = _paper_bw()
    flat = logits.reshape(-1, logits.shape[-1])
    mean_offset = bw.get_mean(flat, signed=False)
    pred = mean_offset.round().long() + int(n_min)
    pred = pred.clamp(int(n_min), int(n_max))
    return pred.reshape(logits.shape[:-1]) if logits.dim() > 1 else pred


def _normal_cdf(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (1.0 + torch.erf(x / math.sqrt(2.0)))


def dnormal_log_prob(
    n: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    """Discretized Normal: mass on [n-0.5, n+0.5)."""
    sigma = sigma.clamp(min=1e-4)
    hi = (n.float() + 0.5 - mu) / sigma
    lo = (n.float() - 0.5 - mu) / sigma
    mass = (_normal_cdf(hi) - _normal_cdf(lo)).clamp(min=1e-12)
    return torch.log(mass)


def dnormal_nll(
    n: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
) -> torch.Tensor:
    return -dnormal_log_prob(n, mu, sigma, n_min=n_min, n_max=n_max)


def dnormal_point_predict(mu: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    return torch.round(mu).clamp(n_min, n_max).long()


def mse_n_loss(n: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    return (mu - n.float()) ** 2


def mse_point_predict(mu: torch.Tensor, n_min: int, n_max: int) -> torch.Tensor:
    return torch.round(mu).clamp(n_min, n_max).long()


@dataclass
class NLossOutput:
    loss: torch.Tensor
    mu: torch.Tensor
    n_pred: torch.Tensor


def compute_n_loss(
    loss_name: NLossName,
    head_out: torch.Tensor,
    true_n: torch.Tensor,
    *,
    n_min: int = DEFAULT_N_MIN,
    n_max: int = DEFAULT_N_MAX,
    n_bits: int | None = None,
    train: bool = True,
) -> NLossOutput:
    """Dispatch N loss; head_out shape depends on loss_name.

    For ``bitwise``, ``train=True`` applies paper bit-weighting (2^i); eval uses
    unweighted BCE (paper val/test path).
    """
    y = true_n.reshape(-1)
    if loss_name == "dalap":
        mu = head_out[:, 0]
        gamma = torch.sigmoid(head_out[:, 1])
        loss = dalap_nll(y, mu, gamma, n_min=n_min, n_max=n_max)
        pred = dalap_point_predict(mu, n_min, n_max).long()
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "bitwise":
        n_b = n_bits or _num_bits_for_range(n_min, n_max)
        logits = head_out if head_out.dim() >= 2 else head_out.unsqueeze(0)
        loss = bitwise_nll(logits, y, n_b, n_min=n_min, weighted=bool(train))
        pred = bitwise_predict(logits, n_min, n_max)
        mu = pred.float()
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "dnormal":
        mu = head_out[:, 0]
        sigma = F.softplus(head_out[:, 1]) + 1e-4
        loss = dnormal_nll(y, mu, sigma, n_min=n_min, n_max=n_max)
        pred = dnormal_point_predict(mu, n_min, n_max)
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "mse":
        mu = F.softplus(head_out[:, 0])
        loss = mse_n_loss(y, mu)
        pred = mse_point_predict(mu, n_min, n_max)
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    if loss_name == "ddpn":
        mu = head_out[:, 0].clamp(min=1e-6)
        gamma = head_out[:, 1].clamp(min=1e-6)
        y_safe = y.float().clamp(min=1e-6)
        term1 = -0.5 * torch.log(gamma)
        term2 = gamma * mu
        term3 = -gamma * y_safe * (1.0 + torch.log(mu) - torch.log(y_safe))
        loss = term1 + term2 + term3
        pred = torch.round(mu).clamp(n_min, n_max).long()
        return NLossOutput(loss=loss, mu=mu, n_pred=pred)

    raise ValueError(f"unknown loss_name: {loss_name}")
