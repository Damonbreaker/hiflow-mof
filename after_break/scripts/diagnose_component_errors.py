"""Attribute reconstruction error by component on the ODAC test (or val) split.

Part A (encode real crystal → decode heads):
  - atom count: predicted N vs true N
  - lattice: MAE on lengths (Å) and angles (°)
  - composition: wrong-atom fraction, exact match, metal-id accuracy
    (posterior decode, true N — same as Part B training sources)

Part B (optional, ``--partb-run-dir``): ODE from Part A sources → final structure
  - lattice MAE after flow
  - coordinate wrap-error (fractional, min-image) and cart RMS (Å)
  - type accuracy of the flow output (and Part A source mismatch before flow)

    python after_break/scripts/diagnose_component_errors.py \\
      --parta-run-dir $SEQ_PARTA_RUN_DIR \\
      --partb-run-dir $SEQ_PARTB_RUN_DIR \\
      --split test --ode-steps 50 --max-batches 40

Writes ``component_errors_{split}.json`` under the Part B run dir (or Part A
if Part B is omitted).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from torch_geometric.data import Batch, Data

from after_break.checkpoints import load_prior_run, load_seq_flow_run
from after_break.scripts.check_prior_samples import reconstruction_scores
from aligned_pipeline.lattice_bridge import scaled_global_lattice_to_physical
from diffcsp.common.data_utils import lattice_params_to_matrix_torch, lattices_to_params_shape


def _counts(atom_types: torch.Tensor, num_atoms: torch.Tensor) -> np.ndarray:
    rows = []
    offset = 0
    for n_t in num_atoms:
        n = int(n_t.item())
        idx = (atom_types[offset : offset + n].long() - 1).clamp(0, 99)
        rows.append(torch.bincount(idx, minlength=100).numpy())
        offset += n
    return np.stack(rows)


def _wrap_frac_err(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    d = (pred - true + 0.5) % 1.0 - 0.5
    return d.abs().mean()


@torch.no_grad()
def score_parta(model, loader, device) -> dict:
    n_ok, n_tot = 0, 0
    n_abs = []
    len_mae, ang_mae = [], []
    pred_counts, true_counts = [], []
    type_top1 = []
    for batch in loader:
        batch = batch.to(device)
        z, mu, _ = model.encode(batch)
        out = model.heads(mu)
        n_pred = model.predict_num_atoms_from_out(out)
        n_true = batch.num_atoms
        n_ok += int((n_pred == n_true).sum().item())
        n_tot += int(n_true.numel())
        n_abs.append((n_pred.float() - n_true.float()).abs().cpu())

        lengths, angles = scaled_global_lattice_to_physical(
            out["scaled_lattice"],
            n_true,
            model.lattice_scaler,
            lattice_scale_method=model.lattice_scale_method,
        )
        len_mae.append((lengths - batch.lengths).abs().mean(dim=-1).cpu())
        ang_mae.append((angles - batch.angles).abs().mean(dim=-1).cpu())

        # Posterior composition at true N (Part B training path).
        atom_types = model.composition_to_atom_types(
            out["composition_logits"], n_true, posterior=True
        )
        pred_counts.append(_counts(atom_types, n_true))
        true_counts.append(_counts(batch.atom_types, n_true))

        per_atom = out["composition_logits"].repeat_interleave(n_true, dim=0)
        target = (batch.atom_types.long() - 1).clamp(0, 99)
        type_top1.append((per_atom.argmax(-1) == target).float().mean().cpu())

    pred = np.concatenate(pred_counts)
    true = np.concatenate(true_counts)
    comp = reconstruction_scores(pred, true)
    n_abs = torch.cat(n_abs).numpy()
    return {
        "n_crystals": n_tot,
        "atom_count": {
            "accuracy": n_ok / max(n_tot, 1),
            "mae": float(n_abs.mean()),
            "median_abs": float(np.median(n_abs)),
        },
        "lattice": {
            "mae_lengths_A": float(torch.cat(len_mae).mean()),
            "mae_angles_deg": float(torch.cat(ang_mae).mean()),
        },
        "composition": {
            **comp,
            "logit_top1_accuracy": float(torch.stack(type_top1).mean()),
        },
    }


@torch.no_grad()
def score_partb(model, loader, device, ode_steps: int, max_batches: int | None) -> dict:
    """ODE reconstruction: Part A sources (true N) → flow → compare to GT."""
    len_mae, ang_mae = [], []
    frac_err, cart_rms = [], []
    type_acc, source_mismatch = [], []
    n_done = 0
    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        batch = batch.to(device)
        sources = model.build_sources(batch)
        n_crystals = int(batch.num_graphs)
        data_list = []
        offset = 0
        for n_t in batch.num_atoms:
            n = int(n_t.item())
            data_list.append(
                Data(
                    atom_types=sources["atom_types"][offset : offset + n],
                    num_atoms=torch.tensor([n]),
                    num_nodes=n,
                )
            )
            offset += n
        gen_batch = Batch.from_data_list(data_list).to(device)
        lattice_rep = (
            sources["lattice_polar"]
            if model.flow.lattice_polar
            else sources["lattice_mat"]
        )
        final, _ = model.flow.sample(
            gen_batch,
            N=ode_steps,
            init_lattice_rep=lattice_rep,
            init_atom_type_features=sources["type_features"],
            init_frac_coords=sources["frac_coords"],
            source_cemb=sources["z"],
        )

        pred_len, pred_ang = lattices_to_params_shape(final["lattices"])
        len_mae.append((pred_len - batch.lengths).abs().mean(dim=-1).cpu())
        ang_mae.append((pred_ang - batch.angles).abs().mean(dim=-1).cpu())

        # Types: flow may refine type features; use final atom_types if present.
        if "atom_types" in final:
            pred_types = final["atom_types"]
        else:
            pred_types = sources["atom_types"]
        type_acc.append((pred_types == batch.atom_types).float().mean().cpu())
        source_mismatch.append(
            (sources["atom_types"] != batch.atom_types).float().mean().cpu()
        )

        # Coordinates: per-crystal mean wrap error + cart RMS with GT lattice.
        true_lat = lattice_params_to_matrix_torch(batch.lengths, batch.angles)
        offset = 0
        for i, n_t in enumerate(batch.num_atoms):
            n = int(n_t.item())
            pf = final["frac_coords"][offset : offset + n]
            tf = batch.frac_coords[offset : offset + n]
            frac_err.append(_wrap_frac_err(pf, tf).cpu())
            d = (pf - tf + 0.5) % 1.0 - 0.5
            cart = d @ true_lat[i]
            cart_rms.append(cart.norm(dim=-1).mean().cpu())
            offset += n
        n_done += n_crystals

    return {
        "n_crystals": n_done,
        "ode_steps": ode_steps,
        "lattice": {
            "mae_lengths_A": float(torch.cat(len_mae).mean()),
            "mae_angles_deg": float(torch.cat(ang_mae).mean()),
        },
        "coordinates": {
            "frac_wrap_mae": float(torch.stack(frac_err).mean()),
            "cart_rms_A": float(torch.stack(cart_rms).mean()),
        },
        "atom_types": {
            "source_mismatch_before_flow": float(torch.stack(source_mismatch).mean()),
            "final_type_accuracy": float(torch.stack(type_acc).mean()),
        },
    }


def print_table(report: dict) -> None:
    a = report["parta"]
    print("\n=== Component error on", report["split"], f"(n={a['n_crystals']}) ===\n")
    print(f"{'Component':<22} {'Metric':<28} {'Value':>12}  Notes")
    print("-" * 78)
    print(
        f"{'Atom count (Part A)':<22} {'accuracy':<28} "
        f"{a['atom_count']['accuracy']*100:11.1f}%  "
        f"MAE={a['atom_count']['mae']:.2f} atoms"
    )
    print(
        f"{'Lattice (Part A)':<22} {'MAE lengths / angles':<28} "
        f"{a['lattice']['mae_lengths_A']:8.2f} Å / {a['lattice']['mae_angles_deg']:.1f}°"
    )
    print(
        f"{'Composition (Part A)':<22} {'wrong-atom fraction':<28} "
        f"{a['composition']['wrong_atom_fraction']*100:11.1f}%  "
        f"exact={a['composition'].get('metal_count_exact', float('nan')):.3f} "
        f"metal-id={a['composition']['metal_id_accuracy']*100:.1f}%"
    )
    print(
        f"{'':22} {'logit top-1 (per atom)':<28} "
        f"{a['composition']['logit_top1_accuracy']*100:11.1f}%"
    )
    if "partb" in report:
        b = report["partb"]
        print(
            f"{'Lattice (Part B ODE)':<22} {'MAE lengths / angles':<28} "
            f"{b['lattice']['mae_lengths_A']:8.2f} Å / {b['lattice']['mae_angles_deg']:.1f}°"
        )
        print(
            f"{'Coordinates (Part B)':<22} {'cart RMS / frac wrap MAE':<28} "
            f"{b['coordinates']['cart_rms_A']:8.2f} Å / "
            f"{b['coordinates']['frac_wrap_mae']:.3f}"
        )
        print(
            f"{'Atom types (Part B)':<22} {'final accuracy':<28} "
            f"{b['atom_types']['final_type_accuracy']*100:11.1f}%  "
            f"source mismatch={b['atom_types']['source_mismatch_before_flow']*100:.1f}%"
        )
    print()
    print("Where error is largest (rule of thumb for this pipeline):")
    print("  Part A: composition wrong atoms + lattice MAE; N is usually fine.")
    print("  Part B: coordinates dominate the flow loss; lattice/type are small.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--parta-run-dir", required=True)
    parser.add_argument("--partb-run-dir", default="")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ode-steps", type=int, default=50)
    parser.add_argument("--max-batches", type=int, default=None,
                        help="Cap Part B ODE batches (Part A always full split)")
    parser.add_argument("--partb-max-batches", type=int, default=40,
                        help="Default cap for expensive Part B ODE (override with 0=all)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    parta_dir = Path(args.parta_run_dir).resolve()
    prior, cfg, ckpt_a = load_prior_run(parta_dir, device)
    print(f"Part A: {ckpt_a}")

    cfg.data.datamodule.batch_size.train = args.batch_size
    cfg.data.datamodule.batch_size.val = args.batch_size
    cfg.data.datamodule.batch_size.test = args.batch_size
    dm = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(parta_dir), _recursive_=False
    )
    if args.split == "test":
        dm.setup("test")
        loader = dm.test_dataloader()
    else:
        dm.setup("fit")
        loader = dm.val_dataloader()
    if isinstance(loader, (list, tuple)):
        loader = loader[0]

    report = {
        "split": args.split,
        "parta_checkpoint": str(ckpt_a),
        "parta": score_parta(prior, loader, device),
    }
    print_table(report)

    if args.partb_run_dir:
        partb_dir = Path(args.partb_run_dir).resolve()
        flow, _, ckpt_b = load_seq_flow_run(partb_dir, device)
        print(f"Part B: {ckpt_b}")
        # rebuild loader (Part B needs same batches; re-instantiate)
        if args.split == "test":
            dm.setup("test")
            loader = dm.test_dataloader()
        else:
            dm.setup("fit")
            loader = dm.val_dataloader()
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        cap = args.max_batches
        if cap is None:
            cap = None if args.partb_max_batches == 0 else args.partb_max_batches
        report["partb_checkpoint"] = str(ckpt_b)
        report["partb"] = score_partb(flow, loader, device, args.ode_steps, cap)
        print_table(report)
        out = partb_dir / f"component_errors_{args.split}.json"
    else:
        out = parta_dir / f"component_errors_{args.split}.json"

    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
