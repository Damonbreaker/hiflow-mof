#!/usr/bin/env python3
"""Sprint 3 — scaled paired UMA-s-1p2/ODAC benchmark (read-only w.r.t. Flagship/bridges).

Mirrors ``ablation_30_dual_enc_jepa/uma_relax_mofs.py`` settings:
  FIRE + FrechetCellFilter (ambient), fmax=0.1 eV/Å, ≤500 steps, task=odac.

Four paired arms per strictly-novel structure:
  1. As-Assembled (PORMake)
  2. Uncoupled Chunk Flow  (ab31_refine)
  3. SHCF (Ours)           (ab32_abl_no_strain_prior)
  4. SHCF + HardFlow (t_start=0.50)  — written only under --out-dir (never into the bridge)

Sharding: ``--n-total 60 --shard-idx 0 --n-shards 3``
Merge: ``--merge-only`` → ``icml_baselines/uma_scaled_60_summary.json``
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A32 = ROOT / "after_break" / "ablation_32_seq_phys_chunk_cfm"
SCRIPTS = ROOT / "after_break" / "scripts"
DEFAULT_BRIDGE = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
DEFAULT_OUT = HERE / "icml_baselines" / "uma_scaled_60"

ARMS = (
    "as_assembled",
    "uncoupled",
    "shcf",
    "shcf_hardflow",
)

sys.path.insert(0, str(A30))
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(A32))
sys.path.insert(0, str(HERE))


def _canon_recipe(mofid: str) -> str:
    parts = [p.strip() for p in str(mofid).split(";;")]
    if len(parts) < 3:
        return str(mofid).strip()
    metal, linkers, topo = parts[0], parts[1], parts[2]
    links = sorted(x for x in linkers.replace(",", "|").split("|") if x)
    return f"{metal};;{'|'.join(links)};;{topo}"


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


def gather_strict_novel_panel(bridge: Path, n_total: int, seed: int) -> list[dict]:
    """Seeded permutation of distinct strict-novel recipes with pre+ab31+shcf CIFs."""
    nov_path = bridge / "full_arc_novelty_recipes.csv"
    if not nov_path.is_file():
        raise SystemExit(f"FATAL: missing {nov_path}")
    nov = pd.read_csv(nov_path)
    col_r = "recipe_canonical" if "recipe_canonical" in nov.columns else "canonical"
    novel_set = {
        str(r)
        for r, v in zip(nov[col_r], nov["in_full_arc_strict"])
        if not bool(v)
    }

    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    ab31 = _refine_cif_map(bridge / "ab31_refine")
    shcf = _refine_cif_map(bridge / "ab32_abl_no_strain_prior")
    if not shcf:
        shcf = _refine_cif_map(bridge / "ab32_seq_phys")

    qpath = bridge / "ab31_queries.csv"
    if not qpath.is_file():
        for cand in ("ab32_queries_distinct.csv", "ab32_queries.csv"):
            if (bridge / cand).is_file():
                qpath = bridge / cand
                break
    ymap: dict[str, float] = {}
    if qpath.is_file():
        q = pd.read_csv(qpath)
        q["query_id"] = q["query_id"].astype(str)
        ycol = "y" if "y" in q.columns else ("prop_y" if "prop_y" in q.columns else "y_star")
        if ycol in q.columns:
            ymap = dict(zip(q["query_id"], pd.to_numeric(q[ycol], errors="coerce")))

    items = []
    seen: set[str] = set()
    for _, r in log.iterrows():
        qid = str(r["query_id"])
        recipe = str(r.get("pred_mofid") or "")
        ck = _canon_recipe(recipe)
        if ck not in novel_set or ck in seen:
            continue
        pre = str(r.get("cif_path") or "")
        if not (pre and Path(pre).is_file() and qid in ab31 and qid in shcf):
            continue
        seen.add(ck)
        items.append(
            {
                "query_id": qid,
                "recipe": recipe,
                "canonical": ck,
                "y": float(ymap.get(qid, float("nan"))),
                "as_assembled": pre,
                "uncoupled": str(ab31[qid]),
                "shcf": str(shcf[qid]),
            }
        )
    items.sort(key=lambda d: (d["canonical"], d["query_id"]))
    order = np.random.default_rng(seed).permutation(len(items))
    items = [items[i] for i in order]
    if n_total > 0:
        items = items[:n_total]
    return items


def shard_items(items: list[dict], shard_idx: int, n_shards: int) -> list[dict]:
    if n_shards <= 1:
        return items
    if not (0 <= shard_idx < n_shards):
        raise SystemExit(f"FATAL: shard-idx {shard_idx} not in [0,{n_shards})")
    return [it for i, it in enumerate(items) if i % n_shards == shard_idx]


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:120]


def load_hardflow_bundle(ckpt: Path, device: str):
    import torch
    from seq_flow import SeqPhysFlow

    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model = SeqPhysFlow.load_bundle(str(ckpt), map_location=device).to(device).eval()
    y_mean = float(blob.get("y_mean", 0.0))
    y_std = float(blob.get("y_std", 1.0)) or 1.0
    return model, y_mean, y_std


def build_hardflow_cif(
    *,
    cif_in: str,
    y: float,
    model,
    y_mean: float,
    y_std: float,
    out_cif: Path,
    device: str,
    seed: int,
    n_steps: int = 50,
    t_start: float = 0.50,
    d_min: float = 0.85,
) -> dict:
    """Run SHCF+HardFlow into out_cif (outside the bridge)."""
    from ase import Atoms
    from ase.io import write

    import halo as H
    from ablation_hardflow_ab32 import refine_cell_variant

    if out_cif.is_file():
        return {"status": "cached", "cif": str(out_cif)}
    if not math_isfinite(y):
        return {"status": "skip_nan_y"}

    rec, Z, frac, cell = H.cif_to_record(cif_in)
    fout = refine_cell_variant(
        model, Z, frac, cell, y=float(y), y_mean=y_mean, y_std=y_std,
        n_steps=n_steps, n_passes=1, cfg_scale=1.0, device=device, seed=seed,
        mode="hardflow", d_min=d_min, t_start=t_start,
    )
    atoms = Atoms(numbers=Z, scaled_positions=fout, cell=cell, pbc=True)
    out_cif.parent.mkdir(parents=True, exist_ok=True)
    write(str(out_cif), atoms)
    return {"status": "wrote", "cif": str(out_cif)}


def math_isfinite(x: float) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except Exception:
        return False


def load_calculator(checkpoint: str, device: str, task: str, dummy: bool = False):
    if dummy:
        from ase.calculators.lj import LennardJones

        print("WARNING: --dummy-lj-calc plumbing test only", flush=True)
        return LennardJones(sigma=2.5, epsilon=0.01, rc=7.0), "dummy_lj"
    import torch
    from relax_eval_gen import _uma_calculator

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL: --device cuda but CUDA unavailable")
    if not checkpoint or not Path(checkpoint).is_file():
        raise SystemExit(f"FATAL: UMA checkpoint missing: {checkpoint}")
    return _uma_calculator(checkpoint, device, task), f"uma-s-1p2/{task}"


def relax_one(path: str, calc, *, fmax: float, steps: int, task: str, tag: str, max_atoms: int) -> dict:
    """Exact same metrics contract as uma_relax_mofs.relax_one."""
    from ase.io import read
    from ase.optimize import FIRE
    from relax_eval_gen import _cell_filter, _prepare_atoms
    from uma_relax_mofs import _bonds, _min_dist

    out: dict[str, Any] = {"tag": tag, "src": path}
    t0 = time.time()
    try:
        atoms = read(path)
    except Exception as e:  # noqa: BLE001
        return {**out, "status": f"read_failed:{type(e).__name__}"}
    n = len(atoms)
    out["n_atoms"] = n
    if n > max_atoms:
        return {**out, "status": "skipped_large"}
    atoms0 = atoms.copy()
    bonds0 = _bonds(atoms0)
    out["min_dist_initial"] = _min_dist(atoms0)
    try:
        _prepare_atoms(atoms, task)
        atoms.calc = calc
        f0 = np.linalg.norm(atoms.get_forces(), axis=1)
        e0 = float(atoms.get_potential_energy())
        out.update(
            e_initial_eV_per_atom=e0 / n,
            max_force_initial=float(f0.max()),
            rms_force_initial=float(np.sqrt((f0**2).mean())),
        )
        filt = _cell_filter(atoms)
        opt = FIRE(filt, logfile=None)
        opt.run(fmax=fmax, steps=steps)
        ff = np.linalg.norm(filt.get_forces(), axis=1).max()
        e1 = float(atoms.get_potential_energy())
    except Exception as e:  # noqa: BLE001
        return {
            **out,
            "status": f"failed:{type(e).__name__}:{str(e)[:80]}",
            "sec": round(time.time() - t0, 1),
        }
    s0 = atoms0.get_scaled_positions(wrap=False)
    s1 = atoms.get_scaled_positions(wrap=False)
    ds = s1 - s0
    ds -= np.round(ds)
    disp = np.linalg.norm(ds @ np.asarray(atoms0.cell), axis=1)
    bonds1 = _bonds(atoms)
    out.update(
        status="converged" if ff <= fmax else "max_steps",
        steps=int(opt.nsteps),
        max_force_final=float(np.linalg.norm(atoms.get_forces(), axis=1).max()),
        filter_force_final=float(ff),
        e_final_eV_per_atom=e1 / n,
        dE_eV_per_atom=(e1 - e0) / n,
        volume_ratio=float(atoms.get_volume() / atoms0.get_volume()),
        max_disp_A=float(disp.max()),
        rms_disp_A=float(np.sqrt((disp**2).mean())),
        bond_retention=float(len(bonds0 & bonds1) / max(len(bonds0), 1)),
        n_new_bonds=int(len(bonds1 - bonds0)),
        n_bonds_initial=int(len(bonds0)),
        min_dist_final=_min_dist(atoms),
        sec=round(time.time() - t0, 1),
    )
    return out


def _median_iqr(xs: np.ndarray) -> dict[str, float]:
    xs = xs[np.isfinite(xs)]
    if len(xs) == 0:
        return {"n": 0, "median": float("nan"), "iqr": float("nan"), "p25": float("nan"), "p75": float("nan")}
    p25, p75 = np.quantile(xs, [0.25, 0.75])
    return {
        "n": int(len(xs)),
        "median": float(np.median(xs)),
        "iqr": float(p75 - p25),
        "p25": float(p25),
        "p75": float(p75),
    }


def _bootstrap_ci(xs: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    xs = xs[np.isfinite(xs)]
    if len(xs) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        samp = rng.choice(xs, size=len(xs), replace=True)
        boots.append(float(np.median(samp)))
    return [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]


def _wilcoxon_p(delta: np.ndarray) -> float:
    from scipy.stats import wilcoxon

    delta = delta[np.isfinite(delta)]
    if len(delta) < 5 or np.allclose(delta, 0):
        return float("nan")
    try:
        return float(wilcoxon(delta, alternative="two-sided").pvalue)
    except Exception:
        return float("nan")


def merge_shards(out_dir: Path, n_total: int) -> dict:
    rows = []
    for p in sorted(out_dir.glob("shard_*.jsonl")):
        for line in p.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    # also accept flat results.jsonl
    flat = out_dir / "results.jsonl"
    if flat.is_file():
        for line in flat.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))

    # dedup by tag
    by_tag: dict[str, dict] = {}
    for r in rows:
        by_tag[r.get("tag") or f"{r.get('query_id')}__{r.get('arm')}"] = r
    rows = list(by_tag.values())

    ok = [r for r in rows if r.get("status") in ("converged", "max_steps")]
    summary: dict[str, Any] = {
        "n_total_requested": n_total,
        "n_jsonl_rows": len(rows),
        "n_ok": len(ok),
        "fmax": 0.1,
        "max_steps": 500,
        "arms": {},
        "paired_vs_as_assembled": {},
        "notes": [
            "UMA-s-1p2/ODAC FIRE+Frechet; read-only on Flagship/bridges.",
            "Win = lower max_force_initial than As-Assembled on the same query_id.",
        ],
    }

    # per-arm aggregates
    for arm in ARMS:
        arm_rows = [r for r in ok if r.get("arm") == arm]
        f0 = np.array([r.get("max_force_initial", float("nan")) for r in arm_rows], dtype=float)
        de = np.array([r.get("dE_eV_per_atom", float("nan")) for r in arm_rows], dtype=float)
        steps = np.array([r.get("steps", float("nan")) for r in arm_rows], dtype=float)
        bond = np.array([r.get("bond_retention", float("nan")) for r in arm_rows], dtype=float)
        conv = np.array([1.0 if r.get("status") == "converged" else 0.0 for r in arm_rows], dtype=float)
        summary["arms"][arm] = {
            "n": len(arm_rows),
            "F0": {**_median_iqr(f0), "median_ci95": _bootstrap_ci(f0)},
            "dE_per_atom": {**_median_iqr(de), "median_ci95": _bootstrap_ci(de)},
            "FIRE_steps": _median_iqr(steps),
            "bond_retention": _median_iqr(bond),
            "convergence_pct": float(100.0 * np.mean(conv)) if len(conv) else float("nan"),
        }

    # paired wins vs as_assembled
    by_q: dict[str, dict[str, dict]] = {}
    for r in ok:
        by_q.setdefault(str(r["query_id"]), {})[r["arm"]] = r
    for arm in ARMS:
        if arm == "as_assembled":
            continue
        deltas = []
        wins = 0
        n_pairs = 0
        for qid, arms in by_q.items():
            if "as_assembled" not in arms or arm not in arms:
                continue
            a = float(arms["as_assembled"]["max_force_initial"])
            b = float(arms[arm]["max_force_initial"])
            if not (np.isfinite(a) and np.isfinite(b)):
                continue
            n_pairs += 1
            deltas.append(b - a)
            if b < a:
                wins += 1
        d = np.array(deltas, dtype=float)
        summary["paired_vs_as_assembled"][arm] = {
            "n_pairs": n_pairs,
            "win_rate": float(wins / n_pairs) if n_pairs else float("nan"),
            "wins": wins,
            "median_F0_delta_arm_minus_pormake": float(np.median(d)) if len(d) else float("nan"),
            "wilcoxon_pvalue": _wilcoxon_p(d),
        }

    out_json = HERE / "icml_baselines" / f"uma_scaled_{n_total}_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"[merge] wrote {out_json}", flush=True)
    return summary


def run_shard(args: argparse.Namespace) -> int:
    bridge = args.bridge_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hardflow_cifs").mkdir(parents=True, exist_ok=True)

    items = gather_strict_novel_panel(bridge, args.n_total, args.seed)
    items = shard_items(items, args.shard_idx, args.n_shards)
    print(
        f"[uma-scaled] bridge={bridge.name} shard={args.shard_idx}/{args.n_shards} "
        f"n={len(items)} device={args.device}",
        flush=True,
    )
    if not items:
        raise SystemExit("FATAL: no panel items for this shard (check novelty CSV + refine CIFs)")

    # HardFlow ckpt (read-only)
    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    hf_ckpt = args.hardflow_ckpt or Path(
        os.environ.get(
            "ABL32_CKPT",
            hydra / "singlerun" / "ablation_32_abl_no_strain_prior" / "seq_phys_cfm.pt",
        )
    )
    if not hf_ckpt.is_file():
        alt = hydra / "singlerun" / "ablation_32_co2_wc_seq_phys" / "seq_phys_cfm.pt"
        if alt.is_file():
            hf_ckpt = alt

    calc, calc_name = load_calculator(args.checkpoint, args.device, args.task, args.dummy_lj_calc)
    hf_model = hf_y_mean = hf_y_std = None
    if hf_ckpt.is_file() and not args.dummy_lj_calc:
        try:
            hf_device = args.device
            hf_model, hf_y_mean, hf_y_std = load_hardflow_bundle(hf_ckpt, hf_device)
            print(f"[hardflow] loaded {hf_ckpt}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[warn] HardFlow ckpt load failed: {type(e).__name__}:{e}", flush=True)

    jsonl = out_dir / f"shard_{args.shard_idx:02d}.jsonl"
    done = set()
    if jsonl.is_file():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add(r.get("tag"))

    t0 = time.time()
    n_new = 0
    with open(jsonl, "a") as f:
        for it in items:
            qid = it["query_id"]
            # ensure HardFlow CIF (written only under out_dir)
            hf_cif = out_dir / "hardflow_cifs" / f"{_safe(qid)}__hardflow.cif"
            if not hf_cif.is_file() and hf_model is not None:
                try:
                    info = build_hardflow_cif(
                        cif_in=it["as_assembled"],
                        y=float(it["y"]),
                        model=hf_model,
                        y_mean=hf_y_mean,
                        y_std=hf_y_std,
                        out_cif=hf_cif,
                        device=args.device,
                        seed=args.seed,
                        n_steps=args.hardflow_steps,
                        t_start=0.50,
                        d_min=0.85,
                    )
                    print(f"[hardflow] {qid} -> {info.get('status')}", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"[hardflow] FAIL {qid}: {type(e).__name__}:{e}", flush=True)

            arm_paths = {
                "as_assembled": it["as_assembled"],
                "uncoupled": it["uncoupled"],
                "shcf": it["shcf"],
                "shcf_hardflow": str(hf_cif) if hf_cif.is_file() else "",
            }
            for arm, path in arm_paths.items():
                tag = f"{_safe(qid)}__{arm}"
                if tag in done:
                    continue
                if not path or not Path(path).is_file():
                    r = {
                        "tag": tag,
                        "query_id": qid,
                        "recipe": it["recipe"],
                        "canonical": it["canonical"],
                        "arm": arm,
                        "status": "missing_cif",
                    }
                else:
                    if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
                        print(f"[uma-scaled] time budget {args.max_minutes} min; resume later", flush=True)
                        return 2
                    r = relax_one(
                        path, calc,
                        fmax=args.fmax, steps=args.steps, task=args.task,
                        tag=tag, max_atoms=args.max_atoms,
                    )
                    r.update(
                        query_id=qid,
                        recipe=it["recipe"],
                        canonical=it["canonical"],
                        arm=arm,
                        calculator=calc_name,
                    )
                f.write(json.dumps(r) + "\n")
                f.flush()
                done.add(tag)
                n_new += 1
                if n_new % 2 == 0:
                    print(f"[uma-scaled] +{n_new} last={r.get('status')} ({time.time()-t0:.0f}s)", flush=True)

    print(f"[uma-scaled] shard done -> {jsonl}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--checkpoint", default=os.environ.get("UMA_CHECKPOINT", ""))
    ap.add_argument("--hardflow-ckpt", type=Path, default=None)
    ap.add_argument("--task", default="odac")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fmax", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--hardflow-steps", type=int, default=50)
    ap.add_argument("--n-total", type=int, default=60)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-atoms", type=int, default=1500)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--dummy-lj-calc", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    args = ap.parse_args(argv)

    if args.bridge_dir is None:
        args.bridge_dir = Path(os.environ.get("PAPER_BRIDGE_MS3ALL", DEFAULT_BRIDGE))
    if args.merge_only:
        merge_shards(args.out_dir.resolve(), args.n_total)
        return 0
    return run_shard(args)


if __name__ == "__main__":
    raise SystemExit(main())
