"""Reconstruct a few ODAC test crystals and compare each one to itself.

Protocol:
  encode the real crystal and keep the posterior mean (no prior sample)
  keep the true atom count
  predict lattice and composition from that code
  run the flow ODE
  score with pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

The matcher is the CDVAE reconstruction matcher. RMS is in Ångströms and is
reported only when the two crystals match under those tolerances. Atom order
does not have to agree.

    python after_break/scripts/reconstruct_samples.py \\
      --run-dir $SEQ_PARTB_RUN_DIR --num-samples 8 --ode-steps 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import hydra
import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from torch_geometric.data import Batch, Data

from after_break.checkpoints import load_seq_flow_run
from diffcsp.common.data_utils import lattices_to_params_shape


MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)


def _vec3(value) -> torch.Tensor:
    return value.detach().cpu().reshape(-1)[:3]


def _structure(lengths, angles, species, frac) -> Structure | None:
    try:
        lattice = Lattice.from_parameters(
            float(lengths[0]), float(lengths[1]), float(lengths[2]),
            float(angles[0]), float(angles[1]), float(angles[2]),
        )
        return Structure(
            lattice,
            [int(z) for z in species],
            frac.detach().cpu().numpy(),
            coords_are_cartesian=False,
        )
    except Exception:
        return None


def _struct_valid(structure: Structure | None) -> bool:
    if structure is None or len(structure) == 0:
        return False
    dist = structure.distance_matrix
    dist = dist + np.eye(len(structure)) * 10.5
    return bool(dist.min() >= 0.5 and structure.volume >= 0.1)


def _take(loader, n: int) -> tuple[list, list[str]]:
    """First n crystals of an unshuffled loader, with material ids from the cache."""
    dataset = loader.dataset
    cached = getattr(dataset, "cached_data", None)
    if len(dataset) < n:
        raise RuntimeError(f"split has {len(dataset)} crystals, need {n}")
    chosen = [dataset[i] for i in range(n)]
    ids = []
    for i in range(n):
        mp = ""
        if cached is not None and i < len(cached):
            mp = str(cached[i].get("mp_id", ""))
        ids.append(mp)
    return chosen, ids


@torch.no_grad()
def reconstruct(model, data_list, material_ids: list[str], ode_steps: int, device) -> list[dict]:
    batch = Batch.from_data_list(data_list).to(device)
    _, mu, _ = model.prior.encode(batch)
    head = model.prior.heads(mu)
    n_pred = model.prior.predict_num_atoms_from_out(head).detach().cpu()
    sources = model.prior.predict_sources(
        mu, num_atoms=batch.num_atoms, posterior=True
    )
    atom_types = sources["atom_types"]
    data_out = []
    offset = 0
    for n_t in batch.num_atoms:
        n = int(n_t.item())
        data_out.append(
            Data(
                atom_types=atom_types[offset : offset + n],
                num_atoms=torch.tensor([n]),
                num_nodes=n,
            )
        )
        offset += n
    gen_batch = Batch.from_data_list(data_out).to(device)
    lattice = sources["lattice"]
    lattice_rep = (
        lattice.lattice_polar if model.flow.lattice_polar else lattice.lattice_mat
    )
    final, _ = model.flow.sample(
        gen_batch,
        N=ode_steps,
        init_lattice_rep=lattice_rep,
        init_atom_type_features=model.flow.type_encoding(atom_types).float(),
        init_frac_coords=model._initial_coords(lattice.lattice_mat, batch.num_atoms),
        source_cemb=mu,
    )
    pred_len, pred_ang = lattices_to_params_shape(final["lattices"])
    pred_types = final["atom_types"] if "atom_types" in final else atom_types
    rows = []
    offset = 0
    for i, n_t in enumerate(batch.num_atoms):
        n = int(n_t.item())
        gt = _structure(
            _vec3(batch.lengths[i]),
            _vec3(batch.angles[i]),
            batch.atom_types[offset : offset + n].detach().cpu(),
            batch.frac_coords[offset : offset + n].detach().cpu(),
        )
        pred = _structure(
            _vec3(pred_len[i]),
            _vec3(pred_ang[i]),
            pred_types[offset : offset + n].detach().cpu(),
            final["frac_coords"][offset : offset + n].detach().cpu(),
        )
        print(f"matching {material_ids[i] or i} (N={n})", flush=True)
        rms = None
        if gt is not None and pred is not None:
            try:
                got = MATCHER.get_rms_dist(pred, gt)
                rms = None if got is None else float(got[0])
            except Exception:
                rms = None
        len_mae = float((pred_len[i] - batch.lengths[i]).abs().mean())
        ang_mae = float((pred_ang[i] - batch.angles[i]).abs().mean())
        gt_types = batch.atom_types[offset : offset + n].detach().cpu().long()
        pr_types = pred_types[offset : offset + n].detach().cpu().long()
        width = int(max(int(gt_types.max()), int(pr_types.max()), 0)) + 1
        gt_count = torch.bincount(gt_types.clamp(min=0), minlength=width)
        pr_count = torch.bincount(pr_types.clamp(min=0), minlength=width)
        rows.append(
            {
                "material_id": material_ids[i],
                "n_true": n,
                "n_pred": int(n_pred[i].item()),
                "length_mae_A": len_mae,
                "angle_mae_deg": ang_mae,
                "composition_exact": bool(torch.equal(gt_count, pr_count)),
                "struct_valid": _struct_valid(pred),
                "match": rms is not None,
                "rms_A": rms,
            }
        )
        offset += n
        rows[-1]["_gt"] = gt
        rows[-1]["_pred"] = pred
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    if args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")

    torch.manual_seed(0)
    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    run_dir = Path(args.run_dir).resolve()
    model, cfg, ckpt = load_seq_flow_run(run_dir, device)
    print(f"Part B checkpoint: {ckpt}")

    cfg.data.datamodule.batch_size.test = args.num_samples
    cfg.data.datamodule.batch_size.val = args.num_samples
    dm = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    if args.split == "test":
        dm.setup("test")
        loader = dm.test_dataloader()
    else:
        dm.setup("fit")
        loader = dm.val_dataloader()
    if isinstance(loader, (list, tuple)):
        loader = loader[0]
    data_list, material_ids = _take(loader, args.num_samples)

    out_dir = Path(args.output_dir) if args.output_dir else run_dir / f"recon_n{args.num_samples}"
    cif_dir = out_dir / "cif"
    cif_dir.mkdir(parents=True, exist_ok=True)

    rows = reconstruct(model, data_list, material_ids, args.ode_steps, device)
    for i, row in enumerate(rows):
        gt = row.pop("_gt")
        pred = row.pop("_pred")
        tag = row["material_id"] or f"idx{i}"
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in tag)
        if gt is not None:
            gt.to(filename=str(cif_dir / f"{i:02d}_{safe}_true.cif"))
        if pred is not None:
            pred.to(filename=str(cif_dir / f"{i:02d}_{safe}_recon.cif"))

    matched = [r["rms_A"] for r in rows if r["match"]]
    summary = {
        "protocol": (
            "posterior mean, true N, predicted lattice and composition, "
            f"ODE {args.ode_steps}, StructureMatcher stol=0.5 angle_tol=10 ltol=0.3"
        ),
        "checkpoint": str(ckpt),
        "split": args.split,
        "n_samples": len(rows),
        "match_rate": sum(r["match"] for r in rows) / len(rows),
        "rms_A_mean_of_matches": (sum(matched) / len(matched)) if matched else None,
        "struct_valid_rate": sum(r["struct_valid"] for r in rows) / len(rows),
        "composition_exact_rate": sum(r["composition_exact"] for r in rows) / len(rows),
        "n_exact_rate": sum(r["n_pred"] == r["n_true"] for r in rows) / len(rows),
        "crystals": rows,
    }
    out = out_dir / "recon.json"
    out.write_text(json.dumps(summary, indent=2))

    print(
        f"\n{'id':<24} {'N':>5} {'Nhat':>5} {'lenMAE':>8} {'angMAE':>8} "
        f"{'valid':>6} {'match':>6} {'RMS A':>8}"
    )
    for row in rows:
        rms = "" if row["rms_A"] is None else f"{row['rms_A']:.3f}"
        print(
            f"{row['material_id'][:24]:<24} {row['n_true']:5d} {row['n_pred']:5d} "
            f"{row['length_mae_A']:8.2f} {row['angle_mae_deg']:8.2f} "
            f"{str(row['struct_valid']):>6} {str(row['match']):>6} {rms:>8}"
        )
    print(
        f"\nmatch_rate={summary['match_rate']:.3f}  "
        f"mean RMS of matches={summary['rms_A_mean_of_matches']}  "
        f"struct_valid={summary['struct_valid_rate']:.3f}  "
        f"composition_exact={summary['composition_exact_rate']:.3f}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
