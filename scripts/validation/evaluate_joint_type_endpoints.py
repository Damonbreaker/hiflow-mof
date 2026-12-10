#!/usr/bin/env python3
"""Evaluate joint composition source and final type-flow formulas on test data.

Unlike flow_type_loss (velocity MSE), this reports atom and exact-formula
accuracy before and after the full type ODE. It is intended for the
composition→DNG type-CE ablation and can be capped for a quick smoke run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_scatter import scatter

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from aligned_pipeline.checkpoints import load_joint_run
from diffcsp.pl_data.dataset import CrystDataset


def _formula_matches(pred_types, target_types, batch_index) -> torch.Tensor:
    pred_counts = scatter(
        F.one_hot(pred_types - 1, num_classes=100).float(),
        batch_index,
        dim=0,
        reduce="sum",
    )
    target_counts = scatter(
        F.one_hot(target_types - 1, num_classes=100).float(),
        batch_index,
        dim=0,
        reduce="sum",
    )
    return (pred_counts == target_counts).all(dim=-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", default="data/perov_5")
    parser.add_argument("--uma-embeddings-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap for a quick check; omit for the complete test split.",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    run_dir = Path(args.run_dir).resolve()
    data_root = Path(args.data_root).resolve()
    model, _, checkpoint = load_joint_run(run_dir, device)
    print(f"joint checkpoint: {checkpoint}")

    dataset = CrystDataset(
        name="joint-type-endpoints-test",
        path=str(data_root / "test.csv"),
        save_path=str(data_root / "test_ori.pt"),
        prop="heat_ref",
        properties=["heat_ref"],
        niggli=True,
        primitive=False,
        graph_method="crystalnn",
        lattice_scale_method="scale_length",
        preprocess_workers=1,
        tolerance=0.01,
        use_space_group=False,
        use_pos_index=False,
        uma_embeddings_path=args.uma_embeddings_path,
    )
    dataset.lattice_scaler = torch.load(
        run_dir / "lattice_scaler.pt", map_location="cpu", weights_only=False
    )
    dataset.scaler = torch.load(
        run_dir / "prop_scaler.pt", map_location="cpu", weights_only=False
    )
    scalers_path = run_dir / "prop_scalers.pt"
    dataset.scalers = (
        torch.load(scalers_path, map_location="cpu", weights_only=False)
        if scalers_path.exists()
        else [dataset.scaler]
    )

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    total_graphs = total_atoms = 0
    source_formula_correct = final_formula_correct = 0
    source_atom_correct = final_atom_correct = 0

    with torch.no_grad():
        for batch in loader:
            if args.max_samples is not None and total_graphs >= args.max_samples:
                break
            batch = batch.to(device)
            if args.max_samples is not None:
                remaining = args.max_samples - total_graphs
                if batch.num_graphs > remaining:
                    # Preserve exact graph boundaries; a partial PyG batch would
                    # make per-graph count metrics misleading.
                    break
            final, _, source = model.reconstruct(batch, ode_steps=args.ode_steps)
            source_types = source["atom_types"]
            final_types = final["atom_types"]
            target_types = batch.atom_types

            source_formula_correct += int(
                _formula_matches(source_types, target_types, batch.batch).sum()
            )
            final_formula_correct += int(
                _formula_matches(final_types, target_types, batch.batch).sum()
            )
            source_atom_correct += int((source_types == target_types).sum())
            final_atom_correct += int((final_types == target_types).sum())
            total_graphs += int(batch.num_graphs)
            total_atoms += int(batch.num_nodes)
            print(
                f"processed {total_graphs} graphs: "
                f"source_formula={source_formula_correct / total_graphs:.4f}, "
                f"final_formula={final_formula_correct / total_graphs:.4f}"
            )

    if total_graphs == 0:
        raise RuntimeError("No complete batches evaluated")
    report = {
        "checkpoint": str(checkpoint),
        "graphs": total_graphs,
        "atoms": total_atoms,
        "ode_steps": args.ode_steps,
        "source_formula_accuracy": source_formula_correct / total_graphs,
        "final_formula_accuracy": final_formula_correct / total_graphs,
        "source_atom_type_accuracy": source_atom_correct / total_atoms,
        "final_atom_type_accuracy": final_atom_correct / total_atoms,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
