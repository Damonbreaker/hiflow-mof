"""De-novo generation from a sequential Part A + Part B run.

    python after_break/scripts/generate.py --run-dir <PART_B_RUN_DIR> \
        --num-samples 1000 --batch-size 50 --prior aggregate

Writes ``samples.pt``, per-sample CIFs and a CrystalFlow-format
``eval_gen[_<label>].pt`` (frac_coords, num_atoms, atom_types, lengths,
angles) for ``compute_metrics.py --tasks gen``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from after_break.checkpoints import load_seq_flow_run
from aligned_pipeline.io import write_cif
from after_break.seq_flow import load_latent_stats
from diffcsp.common.data_utils import lattices_to_params_shape


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument(
        "--prior",
        choices=("standard", "aggregate"),
        default="standard",
        help="z ~ N(0,I) or Gaussian fitted to Part A train mu (latent_stats.pt)",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--label", default="")
    parser.add_argument("--no-cif", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--true-natoms-csv",
        default="",
        help="CSV with a natoms column. Generation uses these counts instead of Stage 1.",
    )
    args = parser.parse_args()

    device = torch.device(
        args.device
        if args.device != "cuda" or torch.cuda.is_available()
        else "cpu"
    )
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    run_dir = Path(args.run_dir).resolve()
    model, _, checkpoint = load_seq_flow_run(run_dir, device)
    print(f"Part B checkpoint: {checkpoint}")
    latent_stats = (
        load_latent_stats(model.hparams.prior_run_dir)
        if args.prior == "aggregate"
        else None
    )

    true_natoms = None
    if args.true_natoms_csv:
        column = pd.read_csv(args.true_natoms_csv, usecols=["natoms"])["natoms"].to_numpy()
        if len(column) < args.num_samples:
            raise SystemExit(
                f"{args.true_natoms_csv} has {len(column)} rows, need {args.num_samples}"
            )
        picker = torch.Generator().manual_seed(args.seed)
        choice = torch.randperm(len(column), generator=picker)[: args.num_samples]
        true_natoms = torch.tensor(column[choice.numpy()], dtype=torch.long)
        print(f"true N from {args.true_natoms_csv}: mean {true_natoms.float().mean():.1f}")

    finals = []
    sources = []
    start = time.time()
    done = 0
    while done < args.num_samples:
        n = min(args.batch_size, args.num_samples - done)
        batch_n = None if true_natoms is None else true_natoms[done : done + n]
        final, _, source = model.sample(n, args.ode_steps, latent_stats, num_atoms=batch_n)
        done += n
        finals.append({k: v.detach().cpu() for k, v in final.items()})
        sources.append({k: v.detach().cpu() for k, v in source.items()})
        print(f"sampled {done}/{args.num_samples}")
    elapsed = time.time() - start

    final = {
        key: torch.cat([item[key] for item in finals], dim=0)
        for key in ("num_atoms", "atom_types", "frac_coords", "lattices")
    }
    source = {
        key: torch.cat([item[key] for item in sources], dim=0)
        for key in sources[0]
    }
    lengths, angles = lattices_to_params_shape(final["lattices"])

    label = f"_{args.label}" if args.label else ""
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else run_dir / (
            f"generated_{args.prior}_trueN{label}"
            if args.true_natoms_csv
            else f"generated_{args.prior}{label}"
        )
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "final": final,
            "source": source,
            "seed": args.seed,
            "ode_steps": args.ode_steps,
            "prior": args.prior,
        },
        output_dir / "samples.pt",
    )
    # Same flat layout as baselines/crystalflow/scripts/generation.py
    # (compute_metrics --tasks gen reads it with batch_idx=-2).
    torch.save(
        {
            "eval_setting": vars(args),
            "frac_coords": final["frac_coords"],
            "num_atoms": final["num_atoms"],
            "atom_types": final["atom_types"],
            "lengths": lengths,
            "angles": angles,
            "time": elapsed,
        },
        output_dir / f"eval_gen{label}.pt",
    )

    if not args.no_cif:
        offset = 0
        for index, n_tensor in enumerate(final["num_atoms"]):
            n = int(n_tensor.item())
            write_cif(
                output_dir / f"sample_{index:05d}.cif",
                final["atom_types"][offset : offset + n].numpy(),
                final["frac_coords"][offset : offset + n].numpy(),
                final["lattices"][index].numpy(),
            )
            offset += n
    print(f"wrote {args.num_samples} samples to {output_dir} in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
