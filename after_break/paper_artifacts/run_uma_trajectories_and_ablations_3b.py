#!/usr/bin/env python3
"""Sprint 3B — UMA FIRE trajectories + n=60 SHCF leave-one-out ablations (read-only).

Part 1: per-step FIRE logs on the uma_scaled_60 strict-novel panel (PORMake / SHCF /
SHCF+HardFlow) under fixed-cell and Fréchet-cell filters.

Part 2: unified UMA metrics for w/o Halo, w/o Sequential Order, w/o Physics Loss vs
SHCF (Ours) on the same 60 query IDs.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A32 = ROOT / "after_break" / "ablation_32_seq_phys_chunk_cfm"
SCRIPTS = ROOT / "after_break" / "scripts"
DEFAULT_BRIDGE = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
DEFAULT_PANEL = HERE / "icml_baselines" / "uma_scaled_60"

sys.path.insert(0, str(A32))
sys.path.insert(0, str(A30))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))

from run_uma_scaled_panel import (  # noqa: E402
    build_hardflow_cif,
    gather_strict_novel_panel,
    load_calculator,
    load_hardflow_bundle,
    relax_one,
)

TRAJ_ARMS = (
    ("as_assembled", "As-Assembled (PORMake)"),
    ("shcf", "SHCF (Ours)"),
    ("shcf_hardflow", "SHCF+HardFlow"),
)

ABLATION_DIRS = {
    "w/o Periodic Halo": "ab32_abl_no_halo",
    "w/o Sequential Order": "ab32_abl_parallel_stages",
    "w/o Physics Loss": "ab32_abl_no_physics",
    "SHCF (Ours)": "ab32_abl_no_strain_prior",
}


def _refine_cif_map(refine_dir: Path) -> dict[str, Path]:
    rj = refine_dir / "results.json"
    if not rj.is_file():
        return {}
    blob = json.loads(rj.read_text())
    out: dict[str, Path] = {}
    for r in blob.get("rows", []):
        if "error" in r or not r.get("refined_cif"):
            continue
        p = refine_dir / r["refined_cif"]
        if p.is_file():
            out[str(r["query_id"])] = p
    return out


def load_panel_from_shards(panel_dir: Path) -> list[str]:
    qids: list[str] = []
    seen: set[str] = set()
    for sh in sorted(panel_dir.glob("shard_*.jsonl")):
        for line in sh.read_text().splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            q = str(o.get("query_id", ""))
            if q and q not in seen:
                seen.add(q)
                qids.append(q)
    return sorted(qids)


def resolve_trajectory_cif(
    qid: str,
    arm: str,
    *,
    bridge: Path,
    panel_dir: Path,
    hf_cif: Path | None,
) -> Path | None:
    if arm == "as_assembled":
        p = bridge / "pormake_cifs" / f"{qid}.cif"
        return p if p.is_file() else None
    if arm == "shcf":
        for sub in ("ab32_abl_no_strain_prior", "ab32_seq_phys", "ab32_refine"):
            m = _refine_cif_map(bridge / sub)
            if qid in m:
                return m[qid]
        loc = panel_dir / "shcf_cifs" / f"{qid}__shcf.cif"
        return loc if loc.is_file() else None
    if arm == "shcf_hardflow" and hf_cif is not None:
        return hf_cif if hf_cif.is_file() else None
    return None


def fire_trajectory(
    cif_path: Path,
    calc,
    *,
    task: str,
    fmax: float,
    max_steps: int,
    use_frechet: bool,
    tag: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from ase.io import read
    from ase.optimize import FIRE
    from relax_eval_gen import _cell_filter, _prepare_atoms

    atoms = read(str(cif_path))
    n = len(atoms)
    _prepare_atoms(atoms, task)
    atoms.calc = calc

    if use_frechet:
        filt = _cell_filter(atoms)
        opt = FIRE(filt, logfile=None)
        force_target = filt
    else:
        opt = FIRE(atoms, logfile=None)
        force_target = atoms

    traj: list[dict[str, Any]] = []
    t0 = time.time()
    for step in range(max_steps + 1):
        forces = np.asarray(force_target.get_forces(), dtype=float)
        fmax_now = float(np.linalg.norm(forces, axis=1).max()) if forces.size else float("nan")
        try:
            e_pa = float(atoms.get_potential_energy()) / n
        except Exception:
            e_pa = float("nan")
        traj.append(
            {
                "step": int(step),
                "energy_per_atom": e_pa,
                "max_force": fmax_now,
            }
        )
        if step == max_steps or (math.isfinite(fmax_now) and fmax_now <= fmax):
            break
        opt.run(fmax=fmax, steps=1)

    ff = float(np.linalg.norm(atoms.get_forces(), axis=1).max())
    summary = {
        "tag": tag,
        "src": str(cif_path),
        "n_atoms": n,
        "cell_filter": "frechet" if use_frechet else "fixed",
        "status": "converged" if ff <= fmax else "max_steps",
        "steps": int(opt.nsteps),
        "max_force_final": ff,
        "sec": round(time.time() - t0, 2),
        "n_traj_points": len(traj),
    }
    return traj, summary


def run_trajectories(
    *,
    panel_qids: list[str],
    bridge: Path,
    panel_dir: Path,
    out_jsonl: Path,
    checkpoint: str,
    device: str,
    task: str,
    hf_ckpt: Path,
    fmax: float,
    max_steps: int,
    max_atoms: int,
    limit: int,
) -> dict[str, Any]:
    calc, _ = load_calculator(checkpoint, device, task, dummy=False)
    hf_model, y_mean, y_std = load_hardflow_bundle(hf_ckpt, device)
    hf_dir = panel_dir / "shcf_hardflow_cifs"
    hf_dir.mkdir(parents=True, exist_ok=True)

    items = gather_strict_novel_panel(bridge, n_total=60, seed=0)
    by_qid = {it["query_id"]: it for it in items}
    qids = [q for q in panel_qids if q in by_qid]
    if limit > 0:
        qids = qids[:limit]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n_lines = 0
    meta = {"n_queries": len(qids), "arms": [a[0] for a in TRAJ_ARMS], "filters": ["fixed", "frechet"]}

    with out_jsonl.open("w") as fout:
        for qid in qids:
            it = by_qid[qid]
            y = float(it.get("y", float("nan")))
            hf_out = hf_dir / f"{qid}__hardflow.cif"
            if not hf_out.is_file() and math.isfinite(y):
                src_shcf = resolve_trajectory_cif(qid, "shcf", bridge=bridge, panel_dir=panel_dir, hf_cif=None)
                if src_shcf:
                    build_hardflow_cif(
                        cif_in=str(src_shcf),
                        y=y,
                        model=hf_model,
                        y_mean=y_mean,
                        y_std=y_std,
                        out_cif=hf_out,
                        device=device,
                        seed=abs(hash(qid)) % (2**31),
                        t_start=0.50,
                    )

            for arm, arm_label in TRAJ_ARMS:
                cif = resolve_trajectory_cif(
                    qid, arm, bridge=bridge, panel_dir=panel_dir, hf_cif=hf_out if arm == "shcf_hardflow" else None,
                )
                if cif is None or not cif.is_file():
                    continue
                from ase.io import read

                try:
                    if len(read(str(cif))) > max_atoms:
                        continue
                except Exception:
                    continue

                for use_frechet, flab in ((False, "fixed"), (True, "frechet")):
                    tag = f"{qid}__{arm}__{flab}"
                    try:
                        traj, summary = fire_trajectory(
                            cif, calc, task=task, fmax=fmax, max_steps=max_steps, use_frechet=use_frechet, tag=tag,
                        )
                    except Exception as e:  # noqa: BLE001
                        fout.write(
                            json.dumps(
                                {
                                    "query_id": qid,
                                    "arm": arm,
                                    "arm_label": arm_label,
                                    "cell_filter": flab,
                                    "status": f"failed:{type(e).__name__}",
                                }
                            )
                            + "\n"
                        )
                        n_lines += 1
                        continue
                    for pt in traj:
                        rec = {
                            "query_id": qid,
                            "arm": arm,
                            "arm_label": arm_label,
                            "cell_filter": flab,
                            **summary,
                            **pt,
                        }
                        fout.write(json.dumps(rec) + "\n")
                        n_lines += 1
                    fout.flush()
                    print(f"[traj] {tag} steps={summary.get('steps')} status={summary.get('status')}", flush=True)
    meta["n_jsonl_lines"] = n_lines
    meta["out_jsonl"] = str(out_jsonl)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge-dir", type=Path, default=DEFAULT_BRIDGE)
    ap.add_argument("--panel-dir", type=Path, default=DEFAULT_PANEL)
    ap.add_argument("--checkpoint", default=os.environ.get("UMA_CHECKPOINT", ""))
    ap.add_argument("--hardflow-ckpt", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--task", default="odac")
    ap.add_argument("--fmax", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--max-atoms", type=int, default=800)
    ap.add_argument("--limit-trajectories", type=int, default=0, help="debug: cap number of queries for part 1")
    ap.add_argument("--skip-trajectories", action="store_true")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument(
        "--traj-jsonl",
        type=Path,
        default=HERE / "sprint3b_fire_trajectories.jsonl",
    )
    ap.add_argument(
        "--ablations-json",
        type=Path,
        default=HERE / "sprint3b_n60_ablations.json",
    )
    args = ap.parse_args(argv)

    if not args.checkpoint or not Path(args.checkpoint).is_file():
        raise SystemExit(f"FATAL: UMA checkpoint missing: {args.checkpoint!r}")
    if not args.bridge_dir.is_dir():
        raise SystemExit(f"FATAL: bridge dir missing: {args.bridge_dir}")

    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    hf_ckpt = args.hardflow_ckpt or Path(
        os.environ.get("ABL32_CKPT", hydra / "singlerun" / "ablation_32_abl_no_strain_prior" / "seq_phys_cfm.pt")
    )
    if not hf_ckpt.is_file():
        raise SystemExit(f"FATAL: HardFlow/SHCF ckpt missing: {hf_ckpt}")

    panel_qids = load_panel_from_shards(args.panel_dir)
    if not panel_qids:
        items = gather_strict_novel_panel(args.bridge_dir, n_total=60, seed=0)
        panel_qids = [it["query_id"] for it in items]
    print(f"[panel] n={len(panel_qids)} from {args.panel_dir}", flush=True)

    summary: dict[str, Any] = {"panel_n": len(panel_qids), "bridge": str(args.bridge_dir)}

    if not args.skip_trajectories:
        summary["trajectories"] = run_trajectories(
            panel_qids=panel_qids,
            bridge=args.bridge_dir,
            panel_dir=args.panel_dir,
            out_jsonl=args.traj_jsonl,
            checkpoint=args.checkpoint,
            device=args.device,
            task=args.task,
            hf_ckpt=hf_ckpt,
            fmax=args.fmax,
            max_steps=args.steps,
            max_atoms=args.max_atoms,
            limit=args.limit_trajectories,
        )

    if not args.skip_ablations:
        # Evaluate SHCF (Ours) first so win counts vs baseline are defined
        order = ["SHCF (Ours)"] + [k for k in ABLATION_DIRS if k != "SHCF (Ours)"]
        abl_payload: dict[str, Any] = {
            "panel_qids": panel_qids,
            "checkpoint": args.checkpoint,
            "arms": {},
        }
        calc, calc_name = load_calculator(args.checkpoint, args.device, args.task, dummy=False)
        abl_payload["calculator"] = calc_name
        ours_rows: list[dict] = []
        for label in order:
            subdir = ABLATION_DIRS[label]
            cmap = _refine_cif_map(args.bridge_dir / subdir)
            rows = []
            for qid in panel_qids:
                cif = cmap.get(qid)
                if not cif:
                    continue
                row = relax_one(
                    str(cif), calc, fmax=args.fmax, steps=args.steps, task=args.task,
                    tag=f"{qid}__{subdir}", max_atoms=args.max_atoms,
                )
                row.update(query_id=qid, ablation=label, ablation_dir=subdir)
                rows.append(row)
            if label == "SHCF (Ours)":
                ours_rows = rows
            wins = None
            if label != "SHCF (Ours)":
                ours_map = {r["query_id"]: r.get("max_force_initial") for r in ours_rows}
                wins = sum(
                    1
                    for r in rows
                    if r.get("max_force_initial") is not None
                    and ours_map.get(r["query_id"]) is not None
                    and float(r["max_force_initial"]) < float(ours_map[r["query_id"]])
                )
            f0 = np.array([r.get("max_force_initial", float("nan")) for r in rows], float)
            abl_payload["arms"][label] = {
                "n": len(rows),
                "median_F0_initial": float(np.nanmedian(f0)) if len(f0) else float("nan"),
                "wins_vs_ours_F0_lower_is_better": wins,
                "per_query": rows,
            }
        args.ablations_json.parent.mkdir(parents=True, exist_ok=True)
        args.ablations_json.write_text(json.dumps(abl_payload, indent=2))
        summary["ablations_json"] = str(args.ablations_json)
        print(f"[done] ablations -> {args.ablations_json}", flush=True)

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())