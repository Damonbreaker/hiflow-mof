"""Global lattice + composition heads: crystal latent z [384] -> lattice & composition.

Adapted from ``aligned_pipeline/joint_model.py`` (same ``build_mlp`` heads as CDVAE /
uma_aligned_pipeline joint training). Takes per-structure ``mu`` or ``z`` from
``uma384_attention_vae.py`` (``train_z384.pt``).

  z [384]  ->  LatticeHead384   -> scaled_lattice [6]  (3 lengths + 3 angles)
  z [384]  ->  CompositionHead384 (repeated per atom) -> logits [N, 100]

Lattice decoding matches joint training: inverse ``lattice_scaler``, optional
``scale_length`` un-scaling by ``N^(1/3)``, then clamp for matrix construction.

Usage:
  python global_heads_384.py --smoke

  python global_heads_384.py \\
      --input outputs/uma_latent/perov_5/train_z384.pt \\
      --output outputs/global_pred/perov_5/train_global.pt \\
      --lattice-scaler outputs/cache/perov_5/lattice_scaler.pt
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 384
DEFAULT_HIDDEN_DIM = 384
DEFAULT_FC_NUM_LAYERS = 1
LATTICE_OUT_DIM = 6
NUM_ELEMENTS = 100


def lattice_params_to_matrix_torch(lengths: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Batched lattice matrix from lengths (A) and angles (deg) — ``data_utils`` copy."""
    angles_r = torch.deg2rad(angles)
    coses = torch.cos(angles_r)
    sins = torch.sin(angles_r)

    val = (coses[:, 0] * coses[:, 1] - coses[:, 2]) / (sins[:, 0] * sins[:, 1])
    val = torch.clamp(val, -1.0, 1.0)
    gamma_star = torch.arccos(val)

    vector_a = torch.stack(
        [
            lengths[:, 0] * sins[:, 1],
            torch.zeros(lengths.size(0), device=lengths.device),
            lengths[:, 0] * coses[:, 1],
        ],
        dim=1,
    )
    vector_b = torch.stack(
        [
            -lengths[:, 1] * sins[:, 0] * torch.cos(gamma_star),
            lengths[:, 1] * sins[:, 0] * torch.sin(gamma_star),
            lengths[:, 1] * coses[:, 0],
        ],
        dim=1,
    )
    vector_c = torch.stack(
        [
            torch.zeros(lengths.size(0), device=lengths.device),
            torch.zeros(lengths.size(0), device=lengths.device),
            lengths[:, 2],
        ],
        dim=1,
    )
    return torch.stack([vector_a, vector_b, vector_c], dim=1)


def build_mlp(
    in_dim: int,
    hidden_dim: int,
    num_hidden_layers: int,
    out_dim: int,
) -> nn.Sequential:
    """Same MLP builder as ``aligned_pipeline/joint_model.py``."""
    layers: list[nn.Module] = []
    current = in_dim
    for _ in range(num_hidden_layers):
        layers.extend([nn.Linear(current, hidden_dim), nn.ReLU()])
        current = hidden_dim
    layers.append(nn.Linear(current, out_dim))
    return nn.Sequential(*layers)


class LatticeHead384(nn.Module):
    """z [384] -> scaled lattice [6] (lengths a,b,c + angles alpha,beta,gamma)."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        fc_num_layers: int = DEFAULT_FC_NUM_LAYERS,
    ) -> None:
        super().__init__()
        self.head = build_mlp(latent_dim, hidden_dim, fc_num_layers, LATTICE_OUT_DIM)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.head(z)


class CompositionHead384(nn.Module):
    """z [384] -> composition logits [100] (CDVAE element classes 1..100)."""

    def __init__(
        self,
        latent_dim: int = LATENT_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        fc_num_layers: int = DEFAULT_FC_NUM_LAYERS,
        num_elements: int = NUM_ELEMENTS,
    ) -> None:
        super().__init__()
        self.num_elements = num_elements
        self.head = build_mlp(latent_dim, hidden_dim, fc_num_layers, num_elements)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if z.dim() == 1:
            z = z.unsqueeze(0)
        return self.head(z)


def _largest_remainder_counts(probabilities: torch.Tensor, total: int) -> torch.Tensor:
    """Hamilton largest-remainder apportionment (``aligned_pipeline/composition.py``)."""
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
    """Build atomic-number vector from composition logits (joint hard bridge)."""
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
        crystal_types = torch.repeat_interleave(element_indices + 1, counts)
        if crystal_types.numel() != n:
            raise RuntimeError("composition apportionment did not preserve atom count")
        atom_types.append(crystal_types)
        offset += n
    return torch.cat(atom_types, dim=0)


def decode_scaled_lattice(
    scaled_lattice: torch.Tensor,
    num_atoms: torch.Tensor,
    lattice_scaler,
    *,
    lattice_scale_method: str = "scale_length",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Inverse-scale lattice params (``joint_model._decode_lattice``)."""
    if lattice_scaler is None:
        raise ValueError("lattice_scaler is required to decode lengths and angles")
    if scaled_lattice.dim() == 1:
        scaled_lattice = scaled_lattice.unsqueeze(0)
    if num_atoms.dim() == 0:
        num_atoms = num_atoms.unsqueeze(0)

    lattice_scaler.match_device(scaled_lattice)
    unscaled = lattice_scaler.inverse_transform(scaled_lattice)
    lengths = unscaled[:, :3]
    if lattice_scale_method == "scale_length":
        lengths = lengths * num_atoms.view(-1, 1).float().pow(1.0 / 3.0)
    angles = unscaled[:, 3:]
    safe_lengths = lengths.clamp_min(1e-3)
    safe_angles = angles.clamp(30.0, 150.0)
    return lengths, angles, safe_lengths, safe_angles


@dataclass
class GlobalHeads384:
    lattice: LatticeHead384
    composition: CompositionHead384


def build_global_heads_384(
    *,
    hidden_dim: int = DEFAULT_HIDDEN_DIM,
    fc_num_layers: int = DEFAULT_FC_NUM_LAYERS,
    latent_dim: int = LATENT_DIM,
    num_elements: int = NUM_ELEMENTS,
) -> GlobalHeads384:
    return GlobalHeads384(
        lattice=LatticeHead384(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            fc_num_layers=fc_num_layers,
        ),
        composition=CompositionHead384(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            fc_num_layers=fc_num_layers,
            num_elements=num_elements,
        ),
    )


def _load_head_state(
    heads: GlobalHeads384,
    checkpoint: Path,
    device: torch.device,
) -> None:
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    if isinstance(state, dict):
        if "lattice_head" in state and "composition_head" in state:
            heads.lattice.load_state_dict(state["lattice_head"], strict=True)
            heads.composition.load_state_dict(state["composition_head"], strict=True)
            return
        if "state_dict" in state:
            state = state["state_dict"]
        lattice_prefix = "lattice_head."
        comp_prefix = "composition_head."
        lattice_sd = {
            k.removeprefix(lattice_prefix): v
            for k, v in state.items()
            if k.startswith(lattice_prefix)
        }
        comp_sd = {
            k.removeprefix(comp_prefix): v
            for k, v in state.items()
            if k.startswith(comp_prefix)
        }
        if lattice_sd:
            heads.lattice.load_state_dict(lattice_sd, strict=True)
        if comp_sd:
            heads.composition.load_state_dict(comp_sd, strict=True)
            return
    raise ValueError(
        f"checkpoint {checkpoint} must contain lattice_head/composition_head weights"
    )


@torch.no_grad()
def predict_global_from_latent_file(
    input_path: Path,
    output_path: Path,
    *,
    checkpoint: Path | None = None,
    lattice_scaler_path: Path | None = None,
    lattice_scale_method: str = "scale_length",
    device: torch.device | str = "cpu",
    use_mu: bool = True,
) -> dict:
    """Load ``*_z384.pt`` and write lattice + composition predictions."""
    payload = torch.load(input_path, map_location="cpu", weights_only=False)
    latent_dim = int(payload.get("latent_dim", LATENT_DIM))
    if latent_dim != LATENT_DIM:
        raise ValueError(f"expected latent_dim={LATENT_DIM}, got {latent_dim}")

    key = "mu" if use_mu else "z"
    latent_list: list[torch.Tensor] = payload[key]
    num_atoms_list = payload.get("num_atoms")
    if num_atoms_list is None:
        raise ValueError(
            "input z384 file must include num_atoms (from UMA embedding save step)"
        )

    heads = build_global_heads_384().to(device)
    if checkpoint is not None:
        _load_head_state(heads, checkpoint, torch.device(device))
    heads.lattice.eval()
    heads.composition.eval()

    lattice_scaler = None
    if lattice_scaler_path is not None:
        lattice_scaler = torch.load(
            lattice_scaler_path, map_location="cpu", weights_only=False
        )

    scaled_lattice_list: list[torch.Tensor] = []
    lengths_list: list[torch.Tensor] = []
    angles_list: list[torch.Tensor] = []
    lattice_mat_list: list[torch.Tensor] = []
    composition_logits_list: list[torch.Tensor] = []
    atom_types_list: list[torch.Tensor] = []

    for vec, n_raw in zip(latent_list, num_atoms_list):
        z = vec.to(device=device, dtype=torch.float32).unsqueeze(0)
        n = int(n_raw)
        num_atoms = torch.tensor([n], device=device, dtype=torch.long)

        scaled_lattice = heads.lattice(z).squeeze(0).cpu()
        scaled_lattice_list.append(scaled_lattice)

        comp_logits = heads.composition(z.repeat_interleave(n, dim=0)).cpu()
        composition_logits_list.append(comp_logits)
        atom_types = composition_logits_to_atom_types(comp_logits, num_atoms.cpu())
        atom_types_list.append(atom_types)

        if lattice_scaler is not None:
            lengths, angles, safe_lengths, safe_angles = decode_scaled_lattice(
                scaled_lattice.unsqueeze(0).to(device),
                num_atoms,
                lattice_scaler,
                lattice_scale_method=lattice_scale_method,
            )
            lengths_list.append(lengths.squeeze(0).cpu())
            angles_list.append(angles.squeeze(0).cpu())
            lattice_mat = lattice_params_to_matrix_torch(
                safe_lengths, safe_angles
            ).squeeze(0).cpu()
            lattice_mat_list.append(lattice_mat)

    out: dict = {
        "source": str(input_path),
        "latent_dim": LATENT_DIM,
        "num_crystals": len(latent_list),
        "material_ids": payload.get("material_ids"),
        "num_atoms": [int(x) for x in num_atoms_list],
        "scaled_lattice": scaled_lattice_list,
        "composition_logits": composition_logits_list,
        "atom_types": atom_types_list,
        "metadata": {
            "heads": "LatticeHead384 + CompositionHead384",
            "latent_key": key,
            "lattice_scale_method": lattice_scale_method,
            "lattice_scaler": str(lattice_scaler_path)
            if lattice_scaler_path
            else None,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "note": "Untrained random weights unless --checkpoint is set",
        },
    }
    if lattice_scaler is not None:
        out["lengths"] = lengths_list
        out["angles"] = angles_list
        out["lattice_mat"] = lattice_mat_list

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, output_path)
    return out


def _smoke() -> None:
    torch.manual_seed(0)
    heads = build_global_heads_384()
    z = torch.randn(LATENT_DIM)
    z_batch = z.unsqueeze(0)
    scaled = heads.lattice(z_batch)
    assert scaled.shape == (1, LATTICE_OUT_DIM)

    n = 5
    comp = heads.composition(z_batch.repeat_interleave(n, dim=0))
    assert comp.shape == (n, NUM_ELEMENTS)
    atom_types = composition_logits_to_atom_types(comp, torch.tensor([n]))
    assert atom_types.shape == (n,)
    assert int(atom_types.min()) >= 1
    assert int(atom_types.max()) <= NUM_ELEMENTS

    print(f"  lattice out: {tuple(scaled.shape)}")
    print(f"  composition out: {tuple(comp.shape)}, atom_types: {tuple(atom_types.shape)}")
    print("smoke OK")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Global lattice + composition heads from z [384]"
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="path to *_z384.pt from uma384_attention_vae.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="where to save lattice/composition predictions (.pt)",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="trained lattice/composition weights (.pt or Lightning state_dict)",
    )
    parser.add_argument(
        "--lattice-scaler",
        type=Path,
        help="lattice_scaler.pt from training cache (enables lengths/angles/matrix)",
    )
    parser.add_argument(
        "--lattice-scale-method",
        default="scale_length",
        choices=("scale_length", "none"),
        help="match dataset lattice_scale_method (default scale_length)",
    )
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    parser.add_argument(
        "--use-z",
        action="store_true",
        help="use sampled z instead of deterministic mu",
    )
    parser.add_argument("--smoke", action="store_true", help="shape check only")
    args = parser.parse_args()

    if args.smoke:
        _smoke()
        return

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless --smoke")

    scale_method = (
        "scale_length"
        if args.lattice_scale_method == "scale_length"
        else "none"
    )
    out = predict_global_from_latent_file(
        args.input,
        args.output,
        checkpoint=args.checkpoint,
        lattice_scaler_path=args.lattice_scaler,
        lattice_scale_method=scale_method,
        device=torch.device(args.device),
        use_mu=not args.use_z,
    )
    print(f"saved {out['num_crystals']} crystals -> {args.output}")
    if args.lattice_scaler is None:
        print("scaled_lattice only (pass --lattice-scaler for decoded lengths/angles)")


if __name__ == "__main__":
    main()
