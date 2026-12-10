"""Relax an ``eval_gen.pt`` with UMA and write a new file.

CrystalFlow draws a structure, then relaxes it with a frozen potential
before the stability check. Here that potential is uma-s-1p2 on the
``odac`` task: FIRE, force cutoff 0.1 eV/A, at most 500 steps, cell free,
ambient pressure. The cached node field is not used. Forces come from a
live forward of the original checkpoint.

Crystals whose closest atoms are already within 0.6 A are left unchanged.
Atom types and atom counts are not changed. The UMA energy is a diagnostic
on UMA's own zero; it is not the ODAC ``energy_total`` query. The input
file is not overwritten.

    python after_break/scripts/relax_eval_gen.py \
        --input path/to/eval_gen.pt \
        --output-dir path/to/generated_uma \
        --checkpoint $UMA_CHECKPOINT
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch


MIN_DISTANCE_A = 0.6


def _load(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _as_numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _min_distance(atoms) -> float:
    if len(atoms) < 2:
        return float("inf")
    distances = atoms.get_all_distances(mic=True)
    np.fill_diagonal(distances, np.inf)
    return float(np.min(distances))


def _structure_from_arrays(frac, types, lengths, angles):
    from pymatgen.core import Lattice, Structure

    lattice = Lattice.from_parameters(
        float(lengths[0]),
        float(lengths[1]),
        float(lengths[2]),
        float(angles[0]),
        float(angles[1]),
        float(angles[2]),
    )
    species = [int(z) for z in np.asarray(types).tolist()]
    coords = np.mod(np.asarray(frac, dtype=np.float64), 1.0)
    return Structure(lattice, species, coords, coords_are_cartesian=False)


def _arrays_from_structure(structure):
    frac = np.mod(np.asarray(structure.frac_coords, dtype=np.float64), 1.0)
    lengths = np.asarray(structure.lattice.abc, dtype=np.float64)
    angles = np.asarray(structure.lattice.angles, dtype=np.float64)
    return frac, lengths, angles


def _max_force(atoms) -> float:
    forces = np.asarray(atoms.get_forces(), dtype=np.float64)
    if forces.size == 0 or not np.isfinite(forces).all():
        return float("nan")
    return float(np.max(np.abs(forces)))


def _prepare_atoms(atoms, task_name: str) -> None:
    try:
        from fairchem.core.units.mlip_unit.api.inference import validate_uma_atoms_data

        validate_uma_atoms_data(atoms, task_name)
        return
    except Exception:
        pass
    atoms.info["charge"] = 0
    atoms.info["spin"] = 1 if task_name == "omol" else 0


def _uma_calculator(checkpoint: str, device: str, task_name: str):
    try:
        from fairchem.core import FAIRChemCalculator
    except ImportError:
        from fairchem.core.calculate.ase_calculator import FAIRChemCalculator
    from fairchem.core.units.mlip_unit import load_predict_unit

    try:
        predictor = load_predict_unit(checkpoint, device=device)
    except TypeError:
        predictor = load_predict_unit(checkpoint)
    return FAIRChemCalculator(predictor, task_name=task_name)


def _cell_filter(atoms):
    try:
        from ase.filters import FrechetCellFilter
    except ImportError:
        FrechetCellFilter = None
    if FrechetCellFilter is not None:
        try:
            return FrechetCellFilter(atoms, scalar_pressure=0.0)
        except TypeError:
            return FrechetCellFilter(atoms)
    try:
        from ase.filters import UnitCellFilter
    except ImportError:
        from ase.constraints import UnitCellFilter
    return UnitCellFilter(atoms, scalar_pressure=0.0)


def _relax_atoms(atoms, calculator, fmax: float, steps: int, task_name: str):
    from ase.optimize import FIRE

    _prepare_atoms(atoms, task_name)
    atoms.calc = calculator
    filt = _cell_filter(atoms)
    FIRE(filt, logfile=None).run(fmax=fmax, steps=steps)
    return filt.atoms if hasattr(filt, "atoms") else atoms


def _save(path: Path, payload: dict, frac, lengths, angles, args) -> None:
    setting = dict(payload.get("eval_setting") or {})
    setting["relax"] = {
        "model": "uma-s-1p2",
        "task_name": args.task,
        "checkpoint": args.checkpoint,
        "optimizer": "FIRE",
        "fmax_eV_A": args.fmax,
        "steps": args.steps,
        "relax_cell": True,
        "pressure_gpa": 0.0,
        "min_distance_skip_A": MIN_DISTANCE_A,
    }
    out = dict(payload)
    out["frac_coords"] = torch.as_tensor(frac, dtype=torch.float32)
    out["lengths"] = torch.as_tensor(lengths, dtype=torch.float32)
    out["angles"] = torch.as_tensor(angles, dtype=torch.float32)
    out["eval_setting"] = setting
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)


def _counts(records: list[dict]) -> dict[str, int]:
    counts = {"n": len(records), "converged": 0, "max_steps": 0, "skipped_close": 0, "failed": 0}
    for row in records:
        status = str(row["status"])
        if status == "converged":
            counts["converged"] += 1
        elif status == "max_steps":
            counts["max_steps"] += 1
        elif status == "skipped_close":
            counts["skipped_close"] += 1
        else:
            counts["failed"] += 1
    return counts


def _write_summary(path: Path, src: Path, args, records: list[dict], done: np.ndarray) -> None:
    payload = {
        "input": str(src),
        "model": "uma-s-1p2",
        "task_name": args.task,
        "checkpoint": args.checkpoint,
        "optimizer": "FIRE",
        "fmax_eV_A": args.fmax,
        "steps": args.steps,
        "pressure_gpa": 0.0,
        "min_distance_skip_A": MIN_DISTANCE_A,
        "n_done": int(done.sum()),
        "n_total": int(done.shape[0]),
        "complete": bool(done.all()),
        **_counts(records),
        "crystals": sorted(records, key=lambda row: int(row["index"])),
    }
    path.write_text(json.dumps(payload, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--input", required=True, help="Unrelaxed eval_gen.pt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--checkpoint", default=os.environ.get("UMA_CHECKPOINT", ""))
    parser.add_argument("--task", default="odac")
    parser.add_argument("--fmax", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save-every", type=int, default=20)
    args = parser.parse_args()

    src = Path(args.input).resolve()
    out_dir = Path(args.output_dir).resolve()
    if src.parent == out_dir:
        raise SystemExit("--output-dir must differ from the input directory")
    payload = _load(src)
    num_atoms = _as_numpy(payload["num_atoms"]).astype(np.int64).reshape(-1)
    frac = _as_numpy(payload["frac_coords"]).astype(np.float64)
    types = _as_numpy(payload["atom_types"]).astype(np.int64).reshape(-1)
    lengths = _as_numpy(payload["lengths"]).astype(np.float64)
    angles = _as_numpy(payload["angles"]).astype(np.float64)
    n_cryst = int(num_atoms.shape[0])
    if int(num_atoms.sum()) != int(frac.shape[0]) or lengths.shape[0] != n_cryst:
        raise SystemExit(f"inconsistent arrays in {src}")

    out_pt = out_dir / "eval_gen.pt"
    done_path = out_dir / "relax_done.npy"
    summary_path = out_dir / "relax_summary.json"
    done = np.zeros(n_cryst, dtype=bool)
    records: list[dict] = []
    if out_pt.is_file() and done_path.is_file() and summary_path.is_file():
        previous = _load(out_pt)
        prev_done = np.load(done_path)
        same_shape = (
            prev_done.shape == done.shape
            and _as_numpy(previous["frac_coords"]).shape == frac.shape
        )
        if same_shape:
            done = prev_done.astype(bool)
            frac = _as_numpy(previous["frac_coords"]).astype(np.float64)
            lengths = _as_numpy(previous["lengths"]).astype(np.float64)
            angles = _as_numpy(previous["angles"]).astype(np.float64)
            records = json.loads(summary_path.read_text()).get("crystals", [])
            print(f"resume: {int(done.sum())}/{n_cryst} already finished", flush=True)

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        print("cuda unavailable, using cpu", flush=True)
    from pymatgen.io.ase import AseAtomsAdaptor

    if not args.checkpoint or not Path(args.checkpoint).is_file():
        raise SystemExit(
            "Pass --checkpoint or set UMA_CHECKPOINT to uma-s-1p2.pt. "
            "The flow checkpoint is not an energy model."
        )
    calculator = _uma_calculator(args.checkpoint, device, args.task)
    offset = 0
    since_save = 0
    for index, count in enumerate(num_atoms.tolist()):
        count = int(count)
        stop = offset + count
        if done[index]:
            offset = stop
            continue
        structure = _structure_from_arrays(
            frac[offset:stop], types[offset:stop], lengths[index], angles[index]
        )
        atoms = AseAtomsAdaptor.get_atoms(structure)
        initial_distance = _min_distance(atoms)
        status = "skipped_close"
        energy = float("nan")
        max_force = float("nan")
        if np.isfinite(initial_distance) and initial_distance > MIN_DISTANCE_A:
            try:
                relaxed = _relax_atoms(atoms, calculator, args.fmax, args.steps, args.task)
                final = AseAtomsAdaptor.get_structure(relaxed)
                new_frac, new_lengths, new_angles = _arrays_from_structure(final)
                frac[offset:stop] = new_frac
                lengths[index] = new_lengths
                angles[index] = new_angles
                max_force = _max_force(relaxed)
                energy = float(relaxed.get_potential_energy())
                status = "converged" if max_force <= args.fmax else "max_steps"
            except Exception as exc:
                status = f"failed:{type(exc).__name__}"
        records = [row for row in records if int(row["index"]) != index]
        records.append(
            {
                "index": index,
                "status": status,
                "min_distance_initial_A": initial_distance,
                "max_force_eV_A": max_force,
                "uma_energy_eV": energy,
                "num_atoms": count,
            }
        )
        done[index] = True
        since_save += 1
        offset = stop
        if since_save >= args.save_every or int(done.sum()) == n_cryst:
            _save(out_pt, payload, frac, lengths, angles, args)
            np.save(done_path, done)
            _write_summary(summary_path, src, args, records, done)
            since_save = 0
            print(f"finished {int(done.sum())}/{n_cryst}", flush=True)

    counts = _counts(records)
    print("done " + " ".join(f"{key}={value}" for key, value in counts.items()), flush=True)


if __name__ == "__main__":
    main()
