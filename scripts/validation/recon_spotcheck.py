#!/usr/bin/env python3
"""5-point reconstruction spot-check (CDVAE / CrystalFlow RecEval protocol).

Canonical paper comparison (not train loss):
  CDVAE ``compute_metrics.py`` / CrystalFlow ``compute_metrics.py`` RecEval
  → pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
  → report match (bool) and RMS distance when matched.

Tasks by backend (intentionally different, as in the original repos):
  joint       : encode → global heads → CrystalFlow ODE (CDVAE-like recon)
  crystalflow : ``model.sample(batch)`` as in CrystalFlow ``evaluate.py``
                (CSP: GT types fixed; DNG: types also denoised from noise)
  cdvae       : encode → Langevin dynamics (CDVAE ``evaluate.py --tasks recon``)

Example (same 5 test indices for every model)::

  python scripts/validation/recon_spotcheck.py \\
    --backend joint --run-dir <joint_run> --data-root data/perov_5 \\
    --indices 0,100,500,1000,2000 --output-dir outputs/spotcheck/joint

  python scripts/validation/recon_spotcheck.py \\
    --backend crystalflow --run-dir <cf_run> ...

  python scripts/validation/recon_spotcheck.py \\
    --backend cdvae --run-dir <cdvae_run> ...

  python scripts/validation/summarize_recon_spotcheck.py \\
    outputs/spotcheck/joint/results.json \\
    outputs/spotcheck/crystalflow/results.json \\
    outputs/spotcheck/cdvae/results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pymatgen.core.lattice import Lattice
from pymatgen.core.structure import Structure
from pymatgen.core.periodic_table import Element
from pymatgen.analysis.structure_matcher import StructureMatcher
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

# Repo root on PYTHONPATH
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


MATCHER = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)


def _parse_indices(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _to_structure(atom_types, frac_coords, lengths, angles) -> Structure | None:
    try:
        lengths = np.asarray(lengths, dtype=float).reshape(3)
        angles = np.asarray(angles, dtype=float).reshape(3)
        if (lengths <= 0).any():
            return None
        return Structure(
            lattice=Lattice.from_parameters(*lengths.tolist(), *angles.tolist()),
            species=np.asarray(atom_types, dtype=int).tolist(),
            coords=np.asarray(frac_coords, dtype=float),
            coords_are_cartesian=False,
        )
    except Exception:
        return None


def _formula(structure: Structure | None) -> str:
    if structure is None:
        return "invalid"
    return structure.composition.reduced_formula


def _formula_from_atom_types(atom_types) -> str:
    counts = Counter(int(z) for z in np.asarray(atom_types).reshape(-1))
    return "".join(
        f"{Element.from_Z(z).symbol}{count if count > 1 else ''}"
        for z, count in sorted(counts.items())
    )


def _same_formula(atom_types_a, atom_types_b) -> bool:
    return Counter(np.asarray(atom_types_a).reshape(-1).tolist()) == Counter(
        np.asarray(atom_types_b).reshape(-1).tolist()
    )


def _position_type_accuracy(atom_types_a, atom_types_b) -> float | None:
    """Index-wise type accuracy is undefined when predicted atom counts differ."""
    first = np.asarray(atom_types_a).reshape(-1)
    second = np.asarray(atom_types_b).reshape(-1)
    if first.shape != second.shape:
        return None
    return float((first == second).mean())


def _match_rms(pred: Structure | None, gt: Structure | None):
    if pred is None or gt is None:
        return False, None
    try:
        rms = MATCHER.get_rms_dist(pred, gt)
        if rms is None:
            return False, None
        return True, float(rms[0])
    except Exception:
        return False, None


def _lattice_params_from_batch_item(data):
    lengths = data.lengths.view(-1).detach().cpu().numpy()
    angles = data.angles.view(-1).detach().cpu().numpy()
    return lengths, angles


def _record(
    *,
    index: int,
    material_id,
    gt_struct: Structure | None,
    gt_atom_types,
    gt_frac,
    pred_struct: Structure | None,
    pred_atom_types,
    pred_frac,
    pred_lengths,
    pred_angles,
    notes: dict | None = None,
) -> dict:
    matched, rms = _match_rms(pred_struct, gt_struct)
    return {
        "index": int(index),
        "material_id": str(material_id) if material_id is not None else None,
        "gt_formula": _formula(gt_struct),
        "pred_formula": _formula(pred_struct),
        "match": bool(matched),
        "rms_dist": rms,
        "gt_num_atoms": int(np.asarray(gt_atom_types).reshape(-1).size),
        "gt_atom_types": [int(x) for x in np.asarray(gt_atom_types).reshape(-1)],
        "gt_frac_coords": np.asarray(gt_frac, dtype=float).reshape(-1, 3).tolist(),
        "gt_lengths": None if gt_struct is None else gt_struct.lattice.abc,
        "gt_angles": None if gt_struct is None else gt_struct.lattice.angles,
        "pred_num_atoms": int(np.asarray(pred_atom_types).reshape(-1).size),
        "pred_lengths": [float(x) for x in np.asarray(pred_lengths).reshape(3)],
        "pred_angles": [float(x) for x in np.asarray(pred_angles).reshape(3)],
        "pred_atom_types": [int(x) for x in np.asarray(pred_atom_types).reshape(-1)],
        "pred_frac_coords": np.asarray(pred_frac, dtype=float).reshape(-1, 3).tolist(),
        "notes": notes or {},
    }


def _load_test_subset(
    data_root: Path,
    indices: list[int],
    uma_embeddings_path: str | None,
    *,
    backend: str,
):
    if backend == "cdvae":
        cdvae_root = _ROOT / "baselines" / "cdvae"
        if str(cdvae_root) not in sys.path:
            sys.path.insert(0, str(cdvae_root))
        from cdvae.pl_data.dataset import CrystDataset
    else:
        from diffcsp.pl_data.dataset import CrystDataset

    kwargs = dict(
        name="spotcheck-test",
        path=str(data_root / "test.csv"),
        prop="heat_ref",
        niggli=True,
        primitive=False,
        graph_method="crystalnn",
        lattice_scale_method="scale_length",
        # CDVAE preprocess uses pathos Pool; 0 workers raises ValueError.
        preprocess_workers=1,
        tolerance=0.01,
        use_space_group=False,
        use_pos_index=False,
    )
    if backend == "cdvae":
        kwargs["save_path"] = str(data_root / "test.pt")
    else:
        kwargs["save_path"] = str(data_root / "test_ori.pt")
        kwargs["properties"] = ["heat_ref"]
        if uma_embeddings_path:
            kwargs["uma_embeddings_path"] = uma_embeddings_path
    dataset = CrystDataset(**kwargs)
    n = len(dataset)
    for idx in indices:
        if idx < 0 or idx >= n:
            raise IndexError(f"index {idx} out of range for test set size {n}")
    return dataset


def _attach_scalers(dataset, run_dir: Path, *, backend: str) -> None:
    """CrystDataset.__getitem__ needs lattice/prop scalers from the training run."""
    run_dir = Path(run_dir)
    lattice_path = run_dir / "lattice_scaler.pt"
    if not lattice_path.exists():
        raise FileNotFoundError(f"missing {lattice_path}")
    dataset.lattice_scaler = torch.load(
        lattice_path, map_location="cpu", weights_only=False
    )
    prop_path = run_dir / "prop_scaler.pt"
    if prop_path.exists():
        dataset.scaler = torch.load(
            prop_path, map_location="cpu", weights_only=False
        )
    if backend != "cdvae" and hasattr(dataset, "properties"):
        scalers_path = run_dir / "prop_scalers.pt"
        if scalers_path.exists():
            dataset.scalers = torch.load(
                scalers_path, map_location="cpu", weights_only=False
            )
        elif getattr(dataset, "scaler", None) is not None:
            dataset.scalers = [dataset.scaler]


def _gt_structure_from_data(data) -> Structure | None:
    lengths, angles = _lattice_params_from_batch_item(data)
    return _to_structure(
        data.atom_types.detach().cpu().numpy(),
        data.frac_coords.detach().cpu().numpy(),
        lengths,
        angles,
    )


def _material_id(dataset, index: int):
    cached = dataset.cached_data[index]
    return cached.get("mp_id", cached.get("material_id"))


def run_joint(args, dataset, indices: list[int]) -> list[dict]:
    from aligned_pipeline.checkpoints import load_joint_run
    from aligned_pipeline.io import write_cif
    from diffcsp.common.data_utils import lattices_to_params_shape

    device = torch.device(args.device)
    model, _, ckpt = load_joint_run(args.run_dir, device)
    print(f"joint checkpoint: {ckpt}")

    rows = []
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for index in indices:
        data = dataset[index].to(device)
        batch = Batch.from_data_list([data]).to(device)
        final, _, source = model.reconstruct(batch, ode_steps=args.ode_steps)
        n = int(final["num_atoms"][0].item())
        lattices = final["lattices"][0].detach().cpu()
        lengths, angles = lattices_to_params_shape(lattices.unsqueeze(0))
        lengths = lengths[0].numpy()
        angles = angles[0].numpy()
        atom_types = final["atom_types"][:n].detach().cpu().numpy()
        frac = final["frac_coords"][:n].detach().cpu().numpy()
        pred = _to_structure(atom_types, frac, lengths, angles)
        gt = _gt_structure_from_data(data.cpu())
        gt_atom_types = data.atom_types.detach().cpu().numpy()
        gt_frac = data.frac_coords.detach().cpu().numpy()
        mid = _material_id(dataset, index)
        row = _record(
            index=index,
            material_id=mid,
            gt_struct=gt,
            gt_atom_types=gt_atom_types,
            gt_frac=gt_frac,
            pred_struct=pred,
            pred_atom_types=atom_types,
            pred_frac=frac,
            pred_lengths=lengths,
            pred_angles=angles,
            notes={
                "type_bridge": model.type_bridge,
                "source_atom_types": [
                    int(x)
                    for x in source["atom_types"][:n].detach().cpu().numpy().tolist()
                ],
            },
        )
        source_types = source["atom_types"][:n].detach().cpu().numpy()
        gt_types = gt_atom_types
        row["notes"].update(
            {
                "source_formula": _formula_from_atom_types(source_types),
                "source_formula_matches_gt": _same_formula(source_types, gt_types),
                "source_type_accuracy": _position_type_accuracy(
                    source_types, gt_types
                ),
                "final_formula_matches_gt": _same_formula(atom_types, gt_types),
                "final_type_accuracy": _position_type_accuracy(
                    atom_types, gt_types
                ),
            }
        )
        write_cif(out / f"idx{index:04d}_pred.cif", atom_types, frac, lattices.numpy())
        if gt is not None:
            gt.to(filename=str(out / f"idx{index:04d}_gt.cif"))
        rows.append(row)
        print(
            f"[joint] idx={index} gt={row['gt_formula']} pred={row['pred_formula']} "
            f"match={row['match']} rms={row['rms_dist']}"
        )
    return rows


def run_crystalflow(args, dataset, indices: list[int]) -> list[dict]:
    from aligned_pipeline.checkpoints import load_crystalflow_run
    from aligned_pipeline.io import write_cif
    from diffcsp.common.data_utils import lattices_to_params_shape

    device = torch.device(args.device)
    model, _, ckpt = load_crystalflow_run(args.run_dir, device)
    print(f"crystalflow checkpoint: {ckpt}")

    rows = []
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for index in indices:
        data = dataset[index].to(device)
        batch = Batch.from_data_list([data]).to(device)
        sample_kwargs = {"N": args.ode_steps}
        if args.anneal_coords:
            sample_kwargs["anneal_coords"] = True
            sample_kwargs["anneal_slope"] = args.anneal_slope
        final, _ = model.sample(batch, **sample_kwargs)
        n = int(final["num_atoms"][0].item())
        lattices = final["lattices"][0].detach().cpu()
        lengths, angles = lattices_to_params_shape(lattices.unsqueeze(0))
        lengths = lengths[0].numpy()
        angles = angles[0].numpy()
        atom_types = final["atom_types"][:n].detach().cpu().numpy()
        frac = final["frac_coords"][:n].detach().cpu().numpy()
        pred = _to_structure(atom_types, frac, lengths, angles)
        gt = _gt_structure_from_data(data.cpu())
        gt_atom_types = data.atom_types.detach().cpu().numpy()
        gt_frac = data.frac_coords.detach().cpu().numpy()
        mid = _material_id(dataset, index)
        row = _record(
            index=index,
            material_id=mid,
            gt_struct=gt,
            gt_atom_types=gt_atom_types,
            gt_frac=gt_frac,
            pred_struct=pred,
            pred_atom_types=atom_types,
            pred_frac=frac,
            pred_lengths=lengths,
            pred_angles=angles,
            notes={
                "pred_type": bool(getattr(model, "pred_type", False)),
                "task": (
                    "dng_sample_from_noise"
                    if getattr(model, "pred_type", False)
                    else "csp_sample_gt_types"
                ),
            },
        )
        write_cif(out / f"idx{index:04d}_pred.cif", atom_types, frac, lattices.numpy())
        if gt is not None:
            gt.to(filename=str(out / f"idx{index:04d}_gt.cif"))
        rows.append(row)
        print(
            f"[crystalflow] idx={index} gt={row['gt_formula']} pred={row['pred_formula']} "
            f"match={row['match']} rms={row['rms_dist']}"
        )
    return rows


def run_cdvae(args, dataset, indices: list[int]) -> list[dict]:
    # Prefer local baseline clone for imports matching the checkpoint.
    # PROJECT_ROOT must be baselines/cdvae so GemNet finds gemnet-dT.json.
    import os

    cdvae_root = _ROOT / "baselines" / "cdvae"
    os.environ["PROJECT_ROOT"] = str(cdvae_root)
    if str(cdvae_root) not in sys.path:
        sys.path.insert(0, str(cdvae_root))

    from aligned_pipeline.checkpoints import load_cdvae_run
    from aligned_pipeline.io import write_cif
    from cdvae.common.data_utils import lattice_params_to_matrix_torch

    device = torch.device(args.device)
    model, _, ckpt = load_cdvae_run(args.run_dir, device)
    print(f"cdvae checkpoint: {ckpt}")
    print(
        "CDVAE Langevin: "
        f"n_step_each={args.n_step_each} × num_sigma_levels "
        "(GemNet; often several minutes per crystal). "
        "Progress bar enabled."
    )

    ld_kwargs = SimpleNamespace(
        n_step_each=args.n_step_each,
        step_lr=args.step_lr,
        min_sigma=args.min_sigma,
        save_traj=False,
        disable_bar=False,  # show Langevin progress (otherwise looks hung)
    )

    rows = []
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for index in indices:
        data = dataset[index].to(device)
        batch = Batch.from_data_list([data]).to(device)
        _, _, z = model.encode(batch)
        outputs = model.langevin_dynamics(z, ld_kwargs)
        n = int(outputs["num_atoms"][0].item())
        atom_types = outputs["atom_types"][:n].detach().cpu().numpy()
        frac = outputs["frac_coords"][:n].detach().cpu().numpy()
        lengths = outputs["lengths"][0].detach().cpu().numpy()
        angles = outputs["angles"][0].detach().cpu().numpy()
        lattice = (
            lattice_params_to_matrix_torch(
                outputs["lengths"][:1], outputs["angles"][:1]
            )[0]
            .detach()
            .cpu()
            .numpy()
        )
        pred = _to_structure(atom_types, frac, lengths, angles)
        gt = _gt_structure_from_data(data.cpu())
        gt_atom_types = data.atom_types.detach().cpu().numpy()
        gt_frac = data.frac_coords.detach().cpu().numpy()
        mid = _material_id(dataset, index)
        row = _record(
            index=index,
            material_id=mid,
            gt_struct=gt,
            gt_atom_types=gt_atom_types,
            gt_frac=gt_frac,
            pred_struct=pred,
            pred_atom_types=atom_types,
            pred_frac=frac,
            pred_lengths=lengths,
            pred_angles=angles,
            notes={},
        )
        write_cif(out / f"idx{index:04d}_pred.cif", atom_types, frac, lattice)
        if gt is not None:
            gt.to(filename=str(out / f"idx{index:04d}_gt.cif"))
        rows.append(row)
        print(
            f"[cdvae] idx={index} gt={row['gt_formula']} pred={row['pred_formula']} "
            f"match={row['match']} rms={row['rms_dist']}"
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--backend",
        required=True,
        choices=("joint", "crystalflow", "cdvae"),
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-root", default="data/perov_5")
    parser.add_argument(
        "--indices",
        default="0,100,500,1000,2000",
        help="Comma-separated test-set indices (default: 5 fixed points).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--uma-embeddings-path", default=None)
    parser.add_argument("--anneal-coords", action="store_true")
    parser.add_argument("--anneal-slope", type=float, default=5.0)
    # CDVAE Langevin defaults from evaluate.py
    parser.add_argument("--n-step-each", type=int, default=100)
    parser.add_argument("--step-lr", type=float, default=1e-4)
    parser.add_argument("--min-sigma", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    torch.manual_seed(args.seed)

    indices = _parse_indices(args.indices)
    if len(indices) != 5:
        print(
            f"warning: expected 5 indices for the spot-check, got {len(indices)}",
            file=sys.stderr,
        )

    data_root = Path(args.data_root)
    uma_path = args.uma_embeddings_path
    if args.backend == "joint" and uma_path is None:
        # Prefer cached UMA features when present beside the CSV.
        candidate = data_root / "uma_node_embeddings_test.pt"
        if candidate.exists():
            uma_path = str(candidate)

    dataset = _load_test_subset(data_root, indices, uma_path, backend=args.backend)
    _attach_scalers(dataset, Path(args.run_dir), backend=args.backend)

    if args.backend == "joint":
        rows = run_joint(args, dataset, indices)
    elif args.backend == "crystalflow":
        rows = run_crystalflow(args, dataset, indices)
    else:
        rows = run_cdvae(args, dataset, indices)

    n_match = sum(1 for r in rows if r["match"])
    rms_vals = [r["rms_dist"] for r in rows if r["rms_dist"] is not None]
    summary = {
        "backend": args.backend,
        "run_dir": str(Path(args.run_dir).resolve()),
        "data_root": str(data_root.resolve()),
        "indices": indices,
        "protocol": {
            "matcher": "StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)",
            "source": "CDVAE/CrystalFlow RecEval",
        },
        "match_rate": n_match / max(len(rows), 1),
        "mean_rms_dist": float(np.mean(rms_vals)) if rms_vals else None,
        "rows": rows,
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("backend", "match_rate", "mean_rms_dist")}, indent=2))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
