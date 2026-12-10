"""De-novo generation from a jointly trained UMA/global-head/flow run."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from aligned_pipeline.checkpoints import load_joint_run
from aligned_pipeline.io import write_cif


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--output-dir", default="outputs/generated")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device != "cuda" or torch.cuda.is_available()
        else "cpu"
    )
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    model, _, checkpoint = load_joint_run(args.run_dir, device)
    print(f"Joint checkpoint: {checkpoint}")
    final, _, source = model.sample(args.num_samples, args.ode_steps)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "final": {key: value.detach().cpu() for key, value in final.items()},
            "source": {
                key: value.detach().cpu() for key, value in source.items()
            },
            "seed": args.seed,
            "ode_steps": args.ode_steps,
        },
        output_dir / "samples.pt",
    )

    offset = 0
    for index, n_tensor in enumerate(source["num_atoms"]):
        n = int(n_tensor.item())
        write_cif(
            output_dir / f"sample_{index:04d}.cif",
            final["atom_types"][offset : offset + n].cpu().numpy(),
            final["frac_coords"][offset : offset + n].cpu().numpy(),
            final["lattices"][index].cpu().numpy(),
        )
        offset += n
    print(f"wrote {args.num_samples} CIFs and samples.pt to {output_dir}")


if __name__ == "__main__":
    main()
