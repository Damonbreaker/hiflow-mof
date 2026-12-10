#!/usr/bin/env python3
"""10-structure CDVAE Langevin RecEval spot-check (paper StructureMatcher).

Dataset for A1/A2/A3 mean ablations: **mpts_52** (MPTS-52), not mp_20.
(``eval_model_name: mp20`` in data yaml is only the GenEval property model.)

Protocol matches CDVAE RecEval / evaluate.py reconstructon defaults used for
Table-1 style scoring when ``--force_num_atoms --force_atom_types``:
  encode → Langevin (n_step_each=100, step_lr=1e-4) with GT N + types
  → pymatgen StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
  → match_rate, rms_dist

Usage (GPU node, after common_env + UMA embeds):
  $CDVAE_PYTHON -u pragya/receval_mpts52_spotcheck.py \\
    --model_path /path/to/mpts52-cdvae-uma-mean-bitwise-1000ep-v6 \\
    --n_structures 10
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pymatgen.analysis.structure_matcher import StructureMatcher
from torch_geometric.data import Batch

# --- bootstrapping (same as run_cdvae_eval.py) ---
_PIPELINE = Path(__file__).resolve().parents[1]
_UPDATED = _PIPELINE / "baselines" / "updated_Cdvae"
_UPSTREAM = _UPDATED / "cdvae_upstream"
_PRAGYA = _UPDATED / "pragya"
_SCRIPTS = _UPSTREAM / "scripts"

os.environ.setdefault("SETUPTOOLS_USE_DISTUTILS", "local")
os.environ["PROJECT_ROOT"] = str(_UPSTREAM.resolve())
os.environ.setdefault(
    "HYDRA_JOBS", str((_UPDATED / "outputs" / "hydra_jobs").resolve())
)

sys.path.insert(0, str(_PRAGYA))
import fix_distutils  # noqa: E402, F401
import fix_matminer_yaml  # noqa: E402, F401

_orig_torch_load = torch.load


def _torch_load_compat(*args, **kwargs):
    kwargs.pop("weights_only", None)
    try:
        return _orig_torch_load(*args, weights_only=False, **kwargs)
    except TypeError as exc:
        if "weights_only" not in str(exc):
            raise
        return _orig_torch_load(*args, **kwargs)


torch.load = _torch_load_compat  # type: ignore[assignment]

sys.path = [str(_UPSTREAM), str(_SCRIPTS)] + [
    p for p in sys.path if p not in (str(_UPSTREAM), str(_SCRIPTS), "")
]
os.chdir(_UPSTREAM)

from eval_utils import get_crystals_list, load_model  # noqa: E402
from compute_metrics import Crystal  # noqa: E402


def _take_n_from_loader(loader, n: int, seed: int) -> list:
    """Collect up to n Data objects from the test loader (deterministic)."""
    rng = np.random.RandomState(seed)
    all_data = []
    for batch in loader:
        all_data.extend(batch.to_data_list())
        if len(all_data) >= max(n * 4, n):
            break
    if len(all_data) < n:
        raise RuntimeError(
            f"test set only yielded {len(all_data)} structures, need {n}"
        )
    # Prefer first n in loader order (stable); optional shuffle via seed!=0
    if seed != 0:
        idx = rng.choice(len(all_data), size=n, replace=False)
        return [all_data[i] for i in sorted(idx.tolist())]
    return all_data[:n]


@torch.no_grad()
def reconstruct_batch(model, data_list, device, ld_kwargs, force_gt: bool):
    batch = Batch.from_data_list(data_list).to(device)
    _, _, z = model.encode(batch)
    gt_n = batch.num_atoms if force_gt else None
    gt_types = batch.atom_types if force_gt else None
    out = model.langevin_dynamics(z, ld_kwargs, gt_n, gt_types)
    return {
        "frac_coords": out["frac_coords"].detach().cpu(),
        "atom_types": out["atom_types"].detach().cpu(),
        "num_atoms": out["num_atoms"].detach().cpu(),
        "lengths": out["lengths"].detach().cpu(),
        "angles": out["angles"].detach().cpu(),
        "input_batch": batch.to("cpu"),
    }


def score_receval(pred_dict, gt_batch) -> dict:
    pred_list = get_crystals_list(
        pred_dict["frac_coords"],
        pred_dict["atom_types"],
        pred_dict["lengths"],
        pred_dict["angles"],
        pred_dict["num_atoms"],
    )
    gt_list = get_crystals_list(
        gt_batch.frac_coords,
        gt_batch.atom_types,
        gt_batch.lengths,
        gt_batch.angles,
        gt_batch.num_atoms,
    )
    preds = [Crystal(x) for x in pred_list]
    gts = [Crystal(x) for x in gt_list]
    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)

    rows = []
    rms_vals = []
    for i, (pred, gt) in enumerate(zip(preds, gts)):
        mid = getattr(gt_batch, "mp_id", None)
        if mid is not None:
            try:
                mid = mid[i]
            except Exception:
                mid = str(mid)
        rms = None
        if pred.valid:
            try:
                r = matcher.get_rms_dist(pred.structure, gt.structure)
                rms = None if r is None else float(r[0])
            except Exception:
                rms = None
        matched = rms is not None
        if matched:
            rms_vals.append(rms)
        rows.append(
            {
                "index": i,
                "material_id": None if mid is None else str(mid),
                "n_atoms_gt": int(gt_batch.num_atoms[i].item()),
                "pred_valid": bool(pred.valid),
                "match": matched,
                "rms_dist": rms,
            }
        )

    n = len(rows)
    match_rate = sum(r["match"] for r in rows) / n if n else 0.0
    mean_rms = float(np.mean(rms_vals)) if rms_vals else None
    return {
        "n_structures": n,
        "match_rate": match_rate,
        "rms_dist": mean_rms,
        "n_matched": len(rms_vals),
        "per_structure": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model_path", required=True, type=Path)
    ap.add_argument("--n_structures", type=int, default=10)
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="0 = first N in test loader order; else RNG subset",
    )
    ap.add_argument("--n_step_each", type=int, default=100)
    ap.add_argument("--step_lr", type=float, default=1e-4)
    ap.add_argument(
        "--unconstrained",
        action="store_true",
        help="Also run without forcing GT N/types (diagnostic)",
    )
    ap.add_argument(
        "--out_json",
        type=Path,
        default=None,
        help="Default: <model_path>/receval_spotcheck_10.json",
    )
    args = ap.parse_args()

    model_path = args.model_path.resolve()
    if not model_path.is_dir():
        raise SystemExit(f"model_path not a directory: {model_path}")
    if not any(model_path.glob("*.ckpt")):
        raise SystemExit(f"no *.ckpt under {model_path}")

    for key in ("UMA_EMBED_TRAIN", "UMA_EMBED_VAL", "UMA_EMBED_TEST"):
        if not os.environ.get(key):
            raise SystemExit(
                f"{key} unset — source updated_Cdvae/pragya/set_uma_embeds.sh mpts_52"
            )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    print(f"model_path={model_path}", flush=True)

    model, test_loader, cfg = load_model(model_path, load_data=True, testing=True)
    model = model.to(device)
    model.eval()
    root = str(cfg.data.root_path)
    print(f"data.root_path={root}", flush=True)
    print(f"data.max_atoms={cfg.data.max_atoms}", flush=True)
    if "mp_20" in root:
        print("dataset=mp_20 (compare to paper CDVAE Table-1 MP-20)", flush=True)
    elif "mpts_52" in root:
        print("dataset=mpts_52 (MPTS-52)", flush=True)
    else:
        print(f"dataset_root={root}", flush=True)

    data_list = _take_n_from_loader(test_loader, args.n_structures, args.seed)
    print(f"selected {len(data_list)} test structures (seed={args.seed})", flush=True)

    ld_kwargs = SimpleNamespace(
        n_step_each=args.n_step_each,
        step_lr=args.step_lr,
        min_sigma=0.0,
        save_traj=False,
        disable_bar=False,
    )

    dataset_name = "mp_20" if "mp_20" in root else (
        "mpts_52" if "mpts_52" in root else root
    )
    results = {
        "dataset": dataset_name,
        "model_path": str(model_path),
        "n_structures": args.n_structures,
        "seed": args.seed,
        "n_step_each": args.n_step_each,
        "step_lr": args.step_lr,
        "protocol": "RecEval StructureMatcher stol=0.5 angle_tol=10 ltol=0.3",
    }

    # Paper-style RecEval: force GT N + atom types, recover coords/lattice.
    t0 = time.time()
    print("=== Langevin recon (force GT N + types) ===", flush=True)
    forced = reconstruct_batch(
        model, data_list, device, ld_kwargs, force_gt=True
    )
    forced_metrics = score_receval(forced, forced["input_batch"])
    forced_metrics["seconds"] = time.time() - t0
    results["forced_gt_n_types"] = forced_metrics
    print(
        f"match_rate={forced_metrics['match_rate']:.4f} "
        f"rms_dist={forced_metrics['rms_dist']} "
        f"({forced_metrics['n_matched']}/{forced_metrics['n_structures']}) "
        f"in {forced_metrics['seconds']:.1f}s",
        flush=True,
    )
    for row in forced_metrics["per_structure"]:
        print(
            f"  [{row['index']}] id={row['material_id']} "
            f"N={row['n_atoms_gt']} match={row['match']} rms={row['rms_dist']}",
            flush=True,
        )

    if args.unconstrained:
        t0 = time.time()
        print("=== Langevin recon (unconstrained N/types) ===", flush=True)
        free = reconstruct_batch(
            model, data_list, device, ld_kwargs, force_gt=False
        )
        free_metrics = score_receval(free, free["input_batch"])
        free_metrics["seconds"] = time.time() - t0
        results["unconstrained"] = free_metrics
        print(
            f"match_rate={free_metrics['match_rate']:.4f} "
            f"rms_dist={free_metrics['rms_dist']} "
            f"in {free_metrics['seconds']:.1f}s",
            flush=True,
        )

    out_json = args.out_json or (
        model_path / f"receval_spotcheck_{args.n_structures}.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
