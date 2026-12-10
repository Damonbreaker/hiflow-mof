"""Bitwise atom-count head: crystal latent z [384] -> integer N.

Adapted from ``cdvae/pl_modules/n_predict/`` in uma_aligned_pipeline (Maat & Bloem
bitwise method). Takes per-structure ``mu`` or ``z`` from ``uma384_attention_vae.py``
(``train_z384.pt``) and predicts atom count N.

Default bounds: ``n_min=1``, ``n_max=52`` (6 bits) — covers perov_5, mp_20, carbon_24,
and mpts_52 in one head. Override with ``--n-max`` only if needed.

Usage:
  python n_bitwise_head_384.py --smoke

  python n_bitwise_head_384.py \\
      --input outputs/uma_latent/perov_5/train_z384.pt \\
      --output outputs/n_pred/perov_5/train_n_pred.pt
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

import paper_bitwise_maat_bloem as paper_bw

LATENT_DIM = 384
DEFAULT_HIDDEN_DIM = 384
DEFAULT_N_MIN = 1
DEFAULT_N_MAX = 52  # union max across perov_5 / mp_20 / carbon_24 / mpts_52

DatasetName = Literal["perov_5", "mp_20", "carbon_24", "mpts_52"]
KNOWN_DATASETS = ("perov_5", "mp_20", "carbon_24", "mpts_52")


def num_bits_for_range(n_min: int, n_max: int) -> int:
    span = max(n_max - n_min, 1)
    return max(1, int(math.ceil(math.log2(span + 1))))


def resolve_n_bounds(
    *,
    n_min: int | None = None,
    n_max: int | None = None,
) -> tuple[int, int]:
    lo = DEFAULT_N_MIN if n_min is None else n_min
    hi = DEFAULT_N_MAX if n_max is None else n_max
    if lo < 1 or hi < lo:
        raise ValueError(f"invalid bounds n_min={lo}, n_max={hi}")
    return lo, hi


class BitwiseNHead384(nn.Module):
    """MLP: z [384] -> bitwise logits [n_bits] for N in [n_min, n_max]."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        n_min: int = DEFAULT_N_MIN,
        n_max: int = DEFAULT_N_MAX,
    ) -> None:
        super().__init__()
        self.n_min = n_min
        self.n_max = n_max
        self.n_bits = num_bits_for_range(n_min, n_max)
        self.backbone = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Dropout(0.2),
        )
        self.out = nn.Linear(hidden_dim, self.n_bits)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.out(self.backbone(z))


def bitwise_predict(
    logits: torch.Tensor,
    n_min: int,
    n_max: int,
) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1])
    mean_offset = paper_bw.get_mean(flat, signed=False)
    pred = mean_offset.round().long() + int(n_min)
    pred = pred.clamp(int(n_min), int(n_max))
    return pred.reshape(logits.shape[:-1]) if logits.dim() > 1 else pred


def bitwise_nll(
    logits: torch.Tensor,
    n: torch.Tensor,
    n_bits: int,
    n_min: int = DEFAULT_N_MIN,
    *,
    weighted: bool = True,
) -> torch.Tensor:
    idx = (n.long() - int(n_min)).clamp(min=0)
    target = paper_bw.binary(idx, n_bits, signed=False).to(dtype=logits.dtype)
    flat_logits = logits.reshape(-1, n_bits)
    flat_target = target.reshape(-1, n_bits)
    set_ = "train" if weighted else "val"
    loss = paper_bw.logprob(
        flat_logits,
        flat_target,
        reduction="none",
        set_=set_,
        nbits=n_bits,
        repeat_size=flat_logits.shape[0],
        signed=False,
    )
    return loss.reshape(logits.shape[:-1]) if logits.dim() > 1 else loss.reshape(-1)


@dataclass
class BitwiseNLossOutput:
    loss: torch.Tensor
    n_pred: torch.Tensor
    logits: torch.Tensor


def compute_bitwise_n_loss(
    logits: torch.Tensor,
    true_n: torch.Tensor,
    *,
    n_min: int,
    n_max: int,
    train: bool = True,
) -> BitwiseNLossOutput:
    n_bits = num_bits_for_range(n_min, n_max)
    y = true_n.reshape(-1)
    flat_logits = logits if logits.dim() >= 2 else logits.unsqueeze(0)
    loss = bitwise_nll(flat_logits, y, n_bits, n_min=n_min, weighted=bool(train))
    pred = bitwise_predict(flat_logits, n_min, n_max)
    return BitwiseNLossOutput(loss=loss, n_pred=pred, logits=flat_logits)


def build_bitwise_n_head_384(
    *,
    n_min: int | None = None,
    n_max: int | None = None,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    latent_dim: int = LATENT_DIM,
) -> BitwiseNHead384:
    lo, hi = resolve_n_bounds(n_min=n_min, n_max=n_max)
    return BitwiseNHead384(
        latent_dim=latent_dim,
        hidden_dim=hidden_dim,
        n_min=lo,
        n_max=hi,
    )


@torch.no_grad()
def predict_n_from_latent_file(
    input_path: Path,
    output_path: Path,
    *,
    dataset: str | None = None,
    n_min: int | None = None,
    n_max: int | None = None,
    checkpoint: Path | None = None,
    device: torch.device | str = "cpu",
    use_mu: bool = True,
) -> dict:
    """Load ``*_z384.pt`` and write per-crystal N predictions."""
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    latent_dim = int(payload.get("latent_dim", LATENT_DIM))
    if latent_dim != LATENT_DIM:
        raise ValueError(f"expected latent_dim={LATENT_DIM}, got {latent_dim}")

    key = "mu" if use_mu else "z"
    latent_list: list[torch.Tensor] = payload[key]
    true_n = payload.get("num_atoms")

    lo, hi = resolve_n_bounds(n_min=n_min, n_max=n_max)
    head = build_bitwise_n_head_384(n_min=lo, n_max=hi).to(device)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location=device, weights_only=False)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        head.load_state_dict(state, strict=True)
    head.eval()

    logits_list: list[torch.Tensor] = []
    pred_list: list[int] = []
    for vec in latent_list:
        z = vec.to(device=device, dtype=torch.float32)
        logits = head(z)
        n_pred = int(bitwise_predict(logits, lo, hi).item())
        logits_list.append(logits.squeeze(0).cpu())
        pred_list.append(n_pred)

    out: dict = {
        "source": str(input_path),
        "dataset": dataset,
        "n_min": lo,
        "n_max": hi,
        "n_bits": num_bits_for_range(lo, hi),
        "num_crystals": len(pred_list),
        "material_ids": payload.get("material_ids"),
        "n_pred": pred_list,
        "n_logits": logits_list,
        "metadata": {
            "head": "BitwiseNHead384",
            "latent_key": key,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "note": "Untrained random weights unless --checkpoint is set",
        },
    }
    if true_n is not None:
        true_list = [int(x) for x in true_n]
        out["num_atoms"] = true_list
        correct = sum(p == t for p, t in zip(pred_list, true_list))
        out["exact_match"] = correct / max(len(true_list), 1)
        out["mae"] = sum(abs(p - t) for p, t in zip(pred_list, true_list)) / max(
            len(true_list), 1
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output_path)
    return out


def _smoke() -> None:
    torch.manual_seed(0)
    lo, hi = DEFAULT_N_MIN, DEFAULT_N_MAX
    head = BitwiseNHead384()
    z = torch.randn(LATENT_DIM)
    logits = head(z)
    n_bits = num_bits_for_range(lo, hi)
    assert logits.shape == (1, n_bits)
    n_pred = bitwise_predict(logits, lo, hi)
    assert lo <= int(n_pred) <= hi
    true_n = torch.tensor([1, 20, 52])
    loss_out = compute_bitwise_n_loss(
        head(torch.randn(3, LATENT_DIM)), true_n, n_min=lo, n_max=hi
    )
    assert loss_out.loss.shape == (3,)
    print(f"  default bounds [{lo}, {hi}], n_bits={n_bits}, sample_pred={int(n_pred)}")
    print("smoke OK")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bitwise N head: z [384] -> atom count"
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="path to *_z384.pt from uma384_attention_vae.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="where to save n_pred / logits (.pt)",
    )
    parser.add_argument(
        "--dataset",
        choices=sorted(KNOWN_DATASETS),
        help="optional label stored in output (does not change n_max)",
    )
    parser.add_argument("--n-min", type=int, default=DEFAULT_N_MIN, help="lower bound")
    parser.add_argument(
        "--n-max", type=int, default=DEFAULT_N_MAX, help="upper bound (default 52)"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="trained BitwiseNHead384 state_dict (.pt)",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="cpu or cuda",
    )
    parser.add_argument(
        "--use-z",
        action="store_true",
        help="use sampled z instead of deterministic mu",
    )
    parser.add_argument("--smoke", action="store_true", help="shape / loss check only")
    args = parser.parse_args()

    if args.smoke:
        _smoke()
        return

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --smoke")

    lo, hi = resolve_n_bounds(n_min=args.n_min, n_max=args.n_max)
    out = predict_n_from_latent_file(
        args.input,
        args.output,
        dataset=args.dataset,
        n_min=lo,
        n_max=hi,
        checkpoint=args.checkpoint,
        device=torch.device(args.device),
        use_mu=not args.use_z,
    )
    print(f"saved {out['num_crystals']} predictions -> {args.output}")
    print(f"bounds [{lo}, {hi}], n_bits={out['n_bits']}")
    if "exact_match" in out:
        print(f"exact match (untrained demo): {out['exact_match']:.2%}, mae={out['mae']:.2f}")


if __name__ == "__main__":
    main()
