#!/usr/bin/env python3
"""Unified GO / NO-GO evaluator for the CrystalFlow-style joint (k, F, A) arms C / B / B+C (Ablation 34).
Read-only w.r.t. everything outside this directory; outputs only under ``--out-dir``.

Built on ``eval_joint_crystalflow.py`` (same stage functions, same gates) and adds what the lattice flow needs:

  Stage 1  chemical + geometric audit (always runs)  zero-clash rate at d_min >= 0.85 A (periodic), valence / coordination sanity,
             atom-mutation breakdown (metal / organic backbone / terminal H-halogen)             [eval_joint_crystalflow.stage1]
           + cell sanity of the refined lattice (volume ratio vs the PORMake input, max length / angle change)
           + Monte-Carlo density and CO2-probe void-fraction PRESERVATION vs the input structure   [mc_geometry]
  Stage 2  UMA-s-1p2 / ODAC (FIRE + FrechetCellFilter, fmax 0.1, <= 500 steps) on the SAME n=60 strictly-novel panel:
           median F0 [95% CI], dE/atom, FIRE steps, bond retention, convergence %, UMA ``volume_ratio`` closeness to 1.0, and paired
           wins + Wilcoxon p vs As-Assembled (PORMake) AND vs SHCF (Ours)  (existing uma_scaled_60 rows reused with --reuse-uma-dir)
  Stage 3  disjoint OOF property check, folds {3,4}: MAE and Pearson r of co2_wc vs y*  (+ optional shuffled-y* control arm)

  python eval_joint_cf.py --manifest results/panel60_C/manifest_shard*.json --joint-name joint_C \
      --extra-arm joint_BC=results/panel60_BC/manifest_shard00.json --extra-arm joint_B=results/panel60_B/manifest_shard00.json \
      --reuse-uma-dir $PAPER/icml_baselines/uma_scaled_60 --checkpoint $UMA_CKPT --surrogate $ABL30_SURROGATE --out-dir results/eval_cf
Unavailable stages are reported as such and force INCONCLUSIVE (never a silent pass).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_joint_crystalflow as EV  # noqa: E402
import sandbox as SB  # noqa: E402

COMPARE_VOL = 0.005  # tolerated extra |dV| (fraction) vs PORMake for the volume-closeness gate
VOID_TOL = 0.05  # absolute tolerance of the void-fraction change
DENS_TOL = 0.10  # relative tolerance of the density change (a lattice flow may legitimately move it a few %)
PROBE_CO2 = 1.65  # A, CO2 kinetic-radius probe (geometric accessible volume)


# ======================================================================================================================
# Stage 1b: cell sanity + Monte-Carlo density / void fraction
# ======================================================================================================================
def _read(p):
    from ase.io import read

    return read(p)


def mc_geometry(atoms, probe: float = PROBE_CO2, n_mc: int = 20000, seed: int = 0) -> dict:
    """Density [g/cm^3] and probe-accessible void fraction by uniform MC in the cell (periodic images via a 3x3x3 point cloud)."""
    from ase.data import atomic_masses, covalent_radii, vdw_radii
    from scipy.spatial import cKDTree

    n = len(atoms)
    z = atoms.get_atomic_numbers()
    cell = np.asarray(atoms.cell, dtype=float)
    vol = abs(np.linalg.det(cell))
    dens = float(atomic_masses[z].sum() * 1.66053907 / vol)
    r = np.array([vdw_radii[k] if np.isfinite(vdw_radii[k]) else covalent_radii[k] + 0.9 for k in z]) + probe
    frac = atoms.get_scaled_positions(wrap=True)
    shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=float)
    pts = ((frac[None, :, :] + shifts[:, None, :]).reshape(-1, 3)) @ cell
    rr = np.tile(r, len(shifts))
    tree = cKDTree(pts)
    rng = np.random.default_rng(seed)
    q = rng.random((n_mc, 3)) @ cell
    rmax = float(rr.max())
    blocked = np.zeros(n_mc, dtype=bool)
    for idx, nb in enumerate(tree.query_ball_point(q, rmax)):
        if nb:
            d = np.linalg.norm(pts[nb] - q[idx], axis=1)
            blocked[idx] = bool((d < rr[nb]).any())
    return {"n_atoms": n, "volume_A3": float(vol), "density_g_cm3": dens, "void_fraction_probe": float(1.0 - blocked.mean())}


def cell_delta(a_in, a_out) -> dict:
    ci, co = np.asarray(a_in.cell, dtype=float), np.asarray(a_out.cell, dtype=float)
    li, lo = np.linalg.norm(ci, axis=1), np.linalg.norm(co, axis=1)

    def ang(c):
        n = np.linalg.norm(c, axis=1)
        return np.degrees([np.arccos(np.clip(c[1] @ c[2] / (n[1] * n[2]), -1, 1)), np.arccos(np.clip(c[0] @ c[2] / (n[0] * n[2]), -1, 1)),
                           np.arccos(np.clip(c[0] @ c[1] / (n[0] * n[1]), -1, 1))])

    return {"volume_ratio": float(abs(np.linalg.det(co)) / abs(np.linalg.det(ci))), "max_len_change_pct": float(100 * np.abs(lo / li - 1).max()),
            "max_angle_change_deg": float(np.abs(ang(co) - ang(ci)).max())}


def stage1b(arms: dict[str, dict[str, str]], n_mc: int) -> dict:
    ref = arms.get("as_assembled", {})
    out: dict = {"per_arm": {}}
    per: dict[str, dict[str, dict]] = {a: {} for a in arms}
    for arm, paths in arms.items():
        for qid, p in paths.items():
            try:
                at = _read(p)
                rec = mc_geometry(at, n_mc=n_mc)
                if arm != "as_assembled" and qid in ref:
                    rec.update(cell_delta(_read(ref[qid]), at))
                per[arm][qid] = rec
            except Exception as e:  # noqa: BLE001
                per[arm][qid] = {"error": f"{type(e).__name__}: {str(e)[:80]}"}
    for arm in arms:
        rows = [(q, r) for q, r in per[arm].items() if "error" not in r]
        d: dict = {"n": len(rows), "density_median": float(np.median([r["density_g_cm3"] for _, r in rows])) if rows else None,
                   "void_median": float(np.median([r["void_fraction_probe"] for _, r in rows])) if rows else None}
        if arm != "as_assembled" and rows:
            dr, dv = [], []
            for q, r in rows:
                b = per["as_assembled"].get(q)
                if b and "error" not in b:
                    dr.append(r["density_g_cm3"] / b["density_g_cm3"])
                    dv.append(r["void_fraction_probe"] - b["void_fraction_probe"])
            dr, dv = np.array(dr), np.array(dv)
            d.update({
                "density_ratio_median": float(np.median(dr)) if len(dr) else None, "density_ratio_p05_p95": [float(np.quantile(dr, .05)), float(np.quantile(dr, .95))] if len(dr) else None,
                "void_delta_median": float(np.median(dv)) if len(dv) else None, "void_delta_max_abs": float(np.abs(dv).max()) if len(dv) else None,
                "frac_density_within_tol": float((np.abs(dr - 1) <= DENS_TOL).mean()) if len(dr) else None,
                "frac_void_within_tol": float((np.abs(dv) <= VOID_TOL).mean()) if len(dv) else None,
            })
            cv = [r for _, r in rows if "volume_ratio" in r]
            if cv:
                d["cell"] = {k: float(np.median([r[k] for r in cv])) for k in ("volume_ratio", "max_len_change_pct", "max_angle_change_deg")}
                d["cell"]["max_len_change_pct_worst"] = float(max(r["max_len_change_pct"] for r in cv))
        out["per_arm"][arm] = d
    out["per_structure"] = per
    return out


# ======================================================================================================================
# Stage 2 extras: UMA volume_ratio closeness to 1.0
# ======================================================================================================================
def uma_volume_stats(rows: list[dict], arms) -> dict:
    out = {}
    for arm in arms:
        v = np.array([r.get("volume_ratio", np.nan) for r in rows if r.get("arm") == arm and r.get("status") in ("converged", "max_steps")], dtype=float)
        v = v[np.isfinite(v)]
        if len(v):
            dv = np.abs(v - 1.0)
            import run_uma_scaled_panel as U

            out[arm] = {"n": int(len(v)), "volume_ratio_median": float(np.median(v)), "abs_dV_median": float(np.median(dv)), "abs_dV_ci95": U._bootstrap_ci(dv),
                        "frac_within_2pct": float((dv < 0.02).mean()), "frac_within_5pct": float((dv < 0.05).mean())}
    return out


def collect_uma_rows(args, out_dir: Path) -> list[dict]:
    rows: list[dict] = []
    p = out_dir / "uma_rows.jsonl"
    if p.is_file():
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if args.reuse_uma_dir and args.reuse_uma_dir.is_dir():
        reuse = EV._rows_from_dir(args.reuse_uma_dir)
        have = {r.get("tag") for r in rows}
        rows += [r for t, r in reuse.items() if t not in have]
    return rows


# ======================================================================================================================
def gates_cf(base_g: dict, s1b: dict, vol: dict, joint_arms: list[str]) -> dict:
    for ja in joint_arms:
        g = base_g[ja]["gates"]
        a = s1b["per_arm"].get(ja, {})
        if a.get("density_ratio_median") is not None:
            ok = a["frac_density_within_tol"] >= 0.9 and a["frac_void_within_tol"] >= 0.9
            g["C3_density_void_preserved"] = {"pass": bool(ok), "density_ratio_median": a["density_ratio_median"], "void_delta_median": a["void_delta_median"],
                                              "frac_density_within_tol": a["frac_density_within_tol"], "frac_void_within_tol": a["frac_void_within_tol"],
                                              "tol": {"density": DENS_TOL, "void": VOID_TOL}}
        else:
            g["C3_density_void_preserved"] = {"pass": None, "reason": "no MC geometry"}
        if ja in vol and "as_assembled" in vol:
            j, r = vol[ja]["abs_dV_median"], vol["as_assembled"]["abs_dV_median"]
            sh = vol.get("shcf", {}).get("abs_dV_median")
            g["L1_uma_volume_closeness"] = {"pass": bool(j <= r + COMPARE_VOL), "strictly_closer_than_pormake": bool(j < r), "abs_dV_median": [j, r, sh]}
        else:
            g["L1_uma_volume_closeness"] = {"pass": None, "reason": "UMA volume_ratio unavailable"}
        v = base_g[ja]["verdict"]
        if g["C3_density_void_preserved"]["pass"] is False:
            v = "NO-GO (density / void fraction not preserved)"
        elif g["L1_uma_volume_closeness"]["pass"] is False and v.startswith("GO"):
            v = "NO-GO (pre-relaxed cell farther from the UMA minimum than PORMake)"
        elif g["C3_density_void_preserved"]["pass"] is None and v.startswith("GO"):
            v = "INCONCLUSIVE (geometry gate unavailable)"
        base_g[ja]["verdict"] = v
    return base_g


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", nargs="+", required=True, help="manifest json(s) from refine_joint_cf.py; its 'joint' entry becomes --joint-name")
    ap.add_argument("--joint-name", default="joint_C")
    ap.add_argument("--extra-arm", action="append", default=[], help="NAME=manifest.json (its 'joint' entry becomes arm NAME)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--skip-uma", action="store_true")
    ap.add_argument("--checkpoint", default=os.environ.get("UMA_CHECKPOINT", ""))
    ap.add_argument("--task", default="odac")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dummy-lj-calc", action="store_true", help="plumbing test only; verdict is forced INCONCLUSIVE")
    ap.add_argument("--max-atoms", type=int, default=1500)
    ap.add_argument("--reuse-uma-dir", type=Path, default=None, help="existing uma_scaled_60 dir with shard_*.jsonl (read-only)")
    ap.add_argument("--surrogate", type=Path, default=Path(os.environ["ABL30_SURROGATE"]) if os.environ.get("ABL30_SURROGATE") else None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--noninf-F0", type=float, default=0.5)
    ap.add_argument("--n-mc", type=int, default=20000)
    args = ap.parse_args()

    out_dir = SB.assert_writable(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = SB.snapshot()
    man = EV.load_manifests(args.manifest)
    arms: dict[str, dict[str, str]] = {"as_assembled": {q: v["as_assembled"] for q, v in man.items() if v.get("as_assembled")},
                                       "shcf": {q: v["shcf"] for q, v in man.items() if v.get("shcf")},
                                       args.joint_name: {q: v["joint"] for q, v in man.items() if v.get("joint")}}
    arms = {a: p for a, p in arms.items() if p}
    ymap = {q: float(v.get("y", np.nan)) for q, v in man.items()}
    joint_arms = [args.joint_name]
    for spec in args.extra_arm:
        name, mp = spec.split("=", 1)
        m2 = json.loads(Path(mp).read_text())
        arms[name] = {q: v["joint"] for q, v in m2.items() if v.get("joint")}
        for q, v in m2.items():
            ymap.setdefault(q, float(v.get("y", np.nan)))
        if "shuf" not in name:
            joint_arms.append(name)
    print(f"arms: { {a: len(p) for a, p in arms.items()} }  panel n={len(man)}", flush=True)

    t0 = time.time()
    s1 = EV.stage1(arms)
    s1b = stage1b(arms, args.n_mc)
    print(f"[stage1] done ({time.time() - t0:.0f}s)", flush=True)
    if not args.skip_uma:
        try:
            s2 = EV.stage2(arms, args, out_dir)
        except SystemExit as e:
            s2 = {"status": "unavailable", "reason": str(e)}
        except Exception as e:  # noqa: BLE001
            s2 = {"status": "unavailable", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    else:
        s2 = {"status": "skipped"}
    vol = uma_volume_stats(collect_uma_rows(args, out_dir), list(arms)) if (s2 and "arms" in s2) else {}
    if args.dummy_lj_calc and isinstance(s2, dict):
        s2["WARNING"] = "dummy LJ calculator: numbers are plumbing only"
    s3 = EV.stage3(arms, ymap, args)
    ev_args = argparse.Namespace(noninf_F0=args.noninf_F0)
    base = EV.gates(s1, s2 if (s2 and "paired" in s2 and not args.dummy_lj_calc) else None, s3, joint_arms, ev_args)
    g = gates_cf(base, s1b, vol if not args.dummy_lj_calc else {}, joint_arms)
    result = {
        "panel_n": len(man), "arms": {a: len(p) for a, p in arms.items()}, "stage1_chemical": {k: v for k, v in s1.items() if k != "per_structure"},
        "stage1b_geometry": {k: v for k, v in s1b.items() if k != "per_structure"}, "stage2_uma": s2, "stage2_uma_volume_ratio": vol,
        "stage3_oof_property": s3, "go_no_go": g, "protected_files_check": SB.verify_unchanged(snap),
    }
    SB.write_json(out_dir / "eval_joint_cf.json", result)
    SB.write_json(out_dir / "stage1_per_structure.json", s1["per_structure"])
    SB.write_json(out_dir / "stage1b_per_structure.json", s1b["per_structure"])
    md = render_md(result)
    SB.write_text(out_dir / "eval_joint_cf.md", md)
    print(md)


def render_md(r: dict) -> str:
    base = EV.render_md({**r, "stage2_uma": r["stage2_uma"]})
    L = [base.replace("# Joint (A,X) go / no-go", "# Joint (k, F, A) go / no-go (arms C / B / B+C)"), "", "## Stage 1b: cell sanity + MC density / CO2-probe void fraction", "",
         "| arm | n | density median | void median | density ratio vs PORMake | void delta | cell volume ratio | max len change % | max angle change deg |", "|---|---|---|---|---|---|---|---|---|"]
    for a, v in r["stage1b_geometry"]["per_arm"].items():
        c = v.get("cell", {})
        L.append(f"| {a} | {v['n']} | {v['density_median']} | {v['void_median']} | {v.get('density_ratio_median', '-')} | {v.get('void_delta_median', '-')} | "
                 f"{c.get('volume_ratio', '-')} | {c.get('max_len_change_pct', '-')} | {c.get('max_angle_change_deg', '-')} |")
    if r["stage2_uma_volume_ratio"]:
        L += ["", "## Stage 2b: UMA volume_ratio (relaxed / input) closeness to 1.0", "", "| arm | n | median volume_ratio | median abs dV | CI95 | within 2% | within 5% |", "|---|---|---|---|---|---|---|"]
        for a, v in r["stage2_uma_volume_ratio"].items():
            L.append(f"| {a} | {v['n']} | {v['volume_ratio_median']:.4f} | {v['abs_dV_median']:.4f} | {['%.4f' % x for x in v['abs_dV_ci95']]} | {v['frac_within_2pct']:.2f} | {v['frac_within_5pct']:.2f} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()
