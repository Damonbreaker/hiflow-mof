#!/usr/bin/env python3
"""UMA (uma-s-1p2, task ``odac``) relaxation of the de novo MOFs of an assemble bridge - the same calculator and
optimizer as ablation 7 (``after_break/scripts/relax_eval_gen.py``): FIRE, cell free, ambient pressure,
fmax 0.1 eV/A, <= 500 steps; atom types / counts are not changed. Nothing is generated or retrained.

It is an *independent physical check* of the geometry produced by PORMake (+ Ab31 + clash relief), not a
property evaluation:
  * how far the structure is from a UMA minimum (initial max force, energy drop per atom),
  * whether the framework survives relaxation (bond retention, volume change, atomic displacement),
  * with --also-pre: UMA-relaxes BOTH the raw PORMake CIF and the Ab31+relief CIF of the same query, so the
    claim "Ab31 is a geometric relaxation" can be checked against a real potential (does Ab31's geometry start
    closer to the UMA minimum than the PORMake geometry?).
UMA energies are on UMA's own zero: only differences between structures of the SAME composition (pre vs final of
one recipe) are meaningful; this script makes no stability / energy-above-hull claim.

Inputs (from <bridge>): assembly_log.csv (query_id, pred_mofid, cif_path) and ab31_refine/results.json
(query_id -> refined_cif). Only queries that Ab31 refined (= de novo PORMake rows) are used. Structures are
deduplicated by recipe (several queries share a recipe) and a fixed seeded permutation is taken, so
``--n-structures 100`` is a prefix of ``--n-structures 400`` and results/resume are consistent.

    python uma_relax_mofs.py --bridge-dir results/assemble_bridge_co2_wc_ms3all_n64 --n-structures 100 \
        --checkpoint $UMA_CHECKPOINT --device cuda
Resume: finished structures are read from <out>/results.jsonl and skipped; rerun the same command.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))  # relax_eval_gen.py: ablation-7 UMA helpers (copy vendored next to this file, preferred)


def _load_calculator(args):
    if args.dummy_lj_calc:
        from ase.calculators.lj import LennardJones

        print("WARNING: --dummy-lj-calc is a PLUMBING TEST ONLY (no UMA)", flush=True)
        return LennardJones(sigma=2.5, epsilon=0.01, rc=7.0), "dummy_lj (TEST ONLY)"
    import torch

    dev = args.device
    if dev.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL uma_relax_mofs.py: --device cuda but CUDA is unavailable (run on a PBS GPU node, not a login node)")
    if not args.checkpoint or not Path(args.checkpoint).is_file():
        raise SystemExit(f"FATAL: --checkpoint / $UMA_CHECKPOINT must point at uma-s-1p2.pt (got '{args.checkpoint}')")
    from relax_eval_gen import _uma_calculator

    return _uma_calculator(args.checkpoint, dev, args.task), f"uma-s-1p2/{args.task}"


def collect(bridge: Path, dedup: bool, seed: int) -> list[dict]:
    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    rj = json.loads((bridge / "ab31_refine" / "results.json").read_text())
    ref_name = {
        str(r["query_id"]): r["refined_cif"]
        for r in rj.get("rows", [])
        if "error" not in r and r.get("refined_cif")
    }
    refine_dir = bridge / "ab31_refine"
    items = []
    for _, r in log.iterrows():
        q = str(r["query_id"])
        if q not in ref_name:
            continue
        pre = str(r.get("cif_path", "") or "")
        ref = refine_dir / ref_name[q]
        if not (pre and Path(pre).is_file() and ref.is_file()):
            continue
        items.append({"query_id": q, "recipe": str(r["pred_mofid"]), "pre": pre, "ref": str(ref)})
    items.sort(key=lambda d: (d["recipe"], d["query_id"]))
    if dedup:
        seen, uniq = set(), []
        for it in items:
            if it["recipe"] not in seen:
                seen.add(it["recipe"])
                uniq.append(it)
        items = uniq
    order = np.random.default_rng(seed).permutation(len(items))
    return [items[i] for i in order]


def _bonds(atoms) -> set[tuple[int, int]]:
    from ase.neighborlist import natural_cutoffs, neighbor_list

    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=1.15))
    return {(int(a), int(b)) if a < b else (int(b), int(a)) for a, b in zip(i, j) if a != b}


def _min_dist(atoms) -> float:
    from ase.neighborlist import neighbor_list

    d = neighbor_list("d", atoms, 2.0)
    return float(d.min()) if len(d) else 9.0


def relax_one(path: str, calc, args, tag: str) -> dict:
    from ase.io import read
    from ase.optimize import FIRE

    from relax_eval_gen import _cell_filter, _prepare_atoms

    out = {"tag": tag, "src": path}
    t0 = time.time()
    try:
        atoms = read(path)
    except Exception as e:  # noqa: BLE001
        return {**out, "status": f"read_failed:{type(e).__name__}"}
    n = len(atoms)
    out["n_atoms"] = n
    if n > args.max_atoms:
        return {**out, "status": "skipped_large"}
    atoms0 = atoms.copy()
    bonds0 = _bonds(atoms0)
    out["min_dist_initial"] = _min_dist(atoms0)
    try:
        if not args.dummy_lj_calc:
            _prepare_atoms(atoms, args.task)
        atoms.calc = calc
        f0 = np.linalg.norm(atoms.get_forces(), axis=1)
        e0 = float(atoms.get_potential_energy())
        out.update(
            e_initial_eV_per_atom=e0 / n, max_force_initial=float(f0.max()), rms_force_initial=float(np.sqrt((f0**2).mean()))
        )
        filt = _cell_filter(atoms)
        opt = FIRE(filt, logfile=None)
        opt.run(fmax=args.fmax, steps=args.steps)
        ff = np.linalg.norm(filt.get_forces(), axis=1).max()
        e1 = float(atoms.get_potential_energy())
    except Exception as e:  # noqa: BLE001
        return {**out, "status": f"failed:{type(e).__name__}:{str(e)[:80]}", "sec": round(time.time() - t0, 1)}
    s0, s1 = atoms0.get_scaled_positions(wrap=False), atoms.get_scaled_positions(wrap=False)
    ds = s1 - s0
    ds -= np.round(ds)
    disp = np.linalg.norm(ds @ np.asarray(atoms0.cell), axis=1)
    bonds1 = _bonds(atoms)
    out.update(
        status="converged" if ff <= args.fmax else "max_steps",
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
    if args.save_cifs:
        from ase.io import write

        dst = Path(args.out_dir) / "cifs" / f"{tag}.cif"
        dst.parent.mkdir(parents=True, exist_ok=True)
        write(dst, atoms)
        out["relaxed_cif"] = str(dst)
    return out


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:120]


def summarize(rows: list[dict], items: list[dict], args, calc_name: str) -> dict:
    df = pd.DataFrame(rows)
    ok = df[df["status"].isin(["converged", "max_steps"])] if len(df) else df
    S: dict = {
        "calculator": calc_name,
        "fmax": args.fmax,
        "max_steps": args.steps,
        "n_structures_requested": len(items),
        "n_relaxations_done": int(len(df)),
        "status_counts": df["status"].str.split(":").str[0].value_counts().to_dict() if len(df) else {},
    }

    def agg(d: pd.DataFrame) -> dict:
        if d.empty:
            return {}
        g = lambda c: float(pd.to_numeric(d[c], errors="coerce").median())  # noqa: E731
        return {
            "n": int(len(d)),
            "frac_converged": float((d["status"] == "converged").mean()),
            "median_steps": g("steps"),
            "median_max_force_initial_eV_A": g("max_force_initial"),
            "median_dE_eV_per_atom": g("dE_eV_per_atom"),
            "median_volume_ratio": g("volume_ratio"),
            "frac_volume_change_gt_10pct": float((pd.to_numeric(d["volume_ratio"], errors="coerce").sub(1).abs() > 0.10).mean()),
            "median_max_disp_A": g("max_disp_A"),
            "median_bond_retention": g("bond_retention"),
            "frac_bond_retention_lt_0.95": float((pd.to_numeric(d["bond_retention"], errors="coerce") < 0.95).mean()),
            "median_sec": g("sec"),
        }

    for tag in sorted(ok["tag"].str.rsplit("__", n=1).str[-1].unique()) if len(ok) else []:
        S[f"stage_{tag}"] = agg(ok[ok["tag"].str.endswith("__" + tag)])
    if len(ok) and {"pre", "ref"} <= set(ok["tag"].str.rsplit("__", n=1).str[-1]):
        a = ok[ok["tag"].str.endswith("__pre")].assign(k=lambda d: d["tag"].str.rsplit("__", n=1).str[0]).set_index("k")
        b = ok[ok["tag"].str.endswith("__ref")].assign(k=lambda d: d["tag"].str.rsplit("__", n=1).str[0]).set_index("k")
        j = a.join(b, lsuffix="_pre", rsuffix="_ref", how="inner")
        if len(j):
            cmp = {"n_pairs": int(len(j))}
            for c, lab in (("max_force_initial", "initial max force"), ("e_initial_eV_per_atom", "initial energy/atom")):
                d = pd.to_numeric(j[c + "_ref"]) - pd.to_numeric(j[c + "_pre"])
                cmp[f"ref_minus_pre_{c}"] = {
                    "median": float(d.median()),
                    "mean": float(d.mean()),
                    "frac_ref_lower": float((d < 0).mean()),
                    "note": f"negative = Ab31+relief geometry starts closer to the UMA minimum ({lab})",
                }
            d = pd.to_numeric(j["e_final_eV_per_atom_ref"]) - pd.to_numeric(j["e_final_eV_per_atom_pre"])
            cmp["final_energy_ref_minus_pre_eV_per_atom"] = {
                "median": float(d.median()),
                "note": "~0 means both starts relax to the same UMA minimum (expected for the same recipe)",
            }
            S["pre_vs_ref"] = cmp
    S["caveats"] = [
        "UMA odac energies/forces are a learned DFT surrogate (PBE-D3), not DFT/GCMC; energies are on UMA's own zero",
        "relaxation success shows the geometry is close to a UMA local minimum and the framework holds together; it is not a stability or synthesizability claim",
        "geometry changes do not tell whether CO2 working capacity changes: rescoring relaxed CIFs and GCMC are separate steps",
        "subset results (--n-structures) generalize only to the recipe distribution sampled by the seeded permutation",
    ]
    return S


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="default <bridge>/uma_relax")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--task", default="odac")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fmax", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--n-structures", type=int, default=100, help="0 = all (deduplicated by recipe)")
    ap.add_argument("--no-dedup", action="store_true", help="one structure per query instead of per recipe")
    ap.add_argument("--also-pre", action="store_true", help="also relax the raw PORMake CIF of the same query (pre vs Ab31 comparison)")
    ap.add_argument("--max-atoms", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop cleanly after this many minutes (exit 2 if unfinished)")
    ap.add_argument("--save-cifs", action="store_true")
    ap.add_argument("--dummy-lj-calc", action="store_true", help="PLUMBING TEST ONLY: Lennard-Jones instead of UMA")
    args = ap.parse_args()
    bridge = args.bridge_dir.resolve()
    args.out_dir = (args.out_dir or bridge / "uma_relax").resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    items = collect(bridge, not args.no_dedup, args.seed)
    if args.n_structures > 0:
        items = items[: args.n_structures]
    stages = ["ref", "pre"] if args.also_pre else ["ref"]
    todo_all = [(it, st) for it in items for st in stages]
    res_path = args.out_dir / "results.jsonl"
    rows = [json.loads(l) for l in res_path.read_text().splitlines() if l.strip()] if res_path.is_file() else []
    done = {r["tag"] for r in rows}
    tags = {(it["query_id"], st): f"{_safe(it['query_id'])}__{st}" for it, st in todo_all}
    todo = [(it, st) for it, st in todo_all if tags[(it["query_id"], st)] not in done]
    print(
        f"[uma_relax] bridge={bridge.name} structures={len(items)} stages={stages} done={len(done)} todo={len(todo)} "
        f"device={args.device} task={args.task} fmax={args.fmax} steps={args.steps}",
        flush=True,
    )
    calc, calc_name = _load_calculator(args)
    t0 = time.time()
    n_new = 0
    stopped = False
    with open(res_path, "a") as f:
        for it, st in todo:
            if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
                stopped = True
                print(f"[uma_relax] time budget {args.max_minutes} min reached; rerun to resume", flush=True)
                break
            r = relax_one(it[st], calc, args, tags[(it["query_id"], st)])
            r.update(query_id=it["query_id"], recipe=it["recipe"], stage=st)
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            n_new += 1
            if n_new % 5 == 0 or n_new == len(todo):
                el = time.time() - t0
                print(f"[uma_relax] {n_new}/{len(todo)} ({el:.0f}s, {el / n_new:.1f}s/structure, ETA {el / n_new * (len(todo) - n_new):.0f}s) last={r['status']}", flush=True)
    S = summarize(rows, items, args, calc_name)
    S["complete"] = bool(not stopped and len({r['tag'] for r in rows}) >= len(todo_all))
    (args.out_dir / "uma_relax_summary.json").write_text(json.dumps(S, indent=2))
    print(json.dumps(S, indent=2), flush=True)
    sys.exit(0 if S["complete"] else 2)


if __name__ == "__main__":
    main()
