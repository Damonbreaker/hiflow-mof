#!/usr/bin/env python3
"""Strict chemical + physical GO / NO-GO evaluation of joint (A, X) refined CIFs (Ablation 34). Read-only w.r.t. everything
outside this directory; all outputs are written under ``--out-dir`` (inside ablation_34_crystalflow_joint/).

Inputs: one or more *manifests* written by ``refine_joint.py`` (qid -> {as_assembled, shcf, uncoupled, joint, y}); extra
joint variants are added with ``--extra-arm NAME=manifest.json`` (their ``joint`` entry becomes arm NAME).

Stage 1  chemical integrity  (always runs; ase periodic bond graph, pymatgen ``Structure.is_valid`` if installed)
           zero-clash (d_min >= 0.85 A) rate; valence / coordination violations; % atoms mutated by class
           (metal / organic backbone / terminal H-halogen); illegal mutations; substituent bond-length sanity; N preserved.
Stage 2  independent UMA-s-1p2 / ODAC (FIRE + Frechet cell filter, fmax 0.1, <=500 steps) -- paired F0, dE/atom, bond
           retention, FIRE convergence vs As-Assembled and SHCF on the SAME panel (existing uma_scaled_60 rows are re-used
           with --reuse-uma-dir, never modified).
Stage 3  disjoint OOF property check  folds {3,4} of the ARC co2_wc surrogate: MAE |y_hat - y*| and Pearson r(y_hat, y*), paired;
           optional shuffled-y* control (``--extra-arm joint_shufy=manifest`` made with refine_joint.py --shuffle-y).

  python eval_joint_crystalflow.py --manifest results/panel60_vm/manifest_shard*.json --out-dir results/eval_vm \
      --checkpoint $UMA_CHECKPOINT --reuse-uma-dir paper_artifacts/icml_baselines/uma_scaled_60 --surrogate $ABL30_SURROGATE
Stages 2/3 degrade to "unavailable" (never silently pass) when UMA / surrogate files are missing: verdict INCONCLUSIVE.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
A30 = AFTER_BREAK / "ablation_30_dual_enc_jepa"
for _p in (HERE, A30, AFTER_BREAK / "paper_artifacts", AFTER_BREAK / "scripts", AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import elements as E  # noqa: E402
import sandbox as SB  # noqa: E402

D_MIN = 0.85
PAIRS = {"as_assembled": "PORMake (As-Assembled)", "shcf": "SHCF (Ours)", "uncoupled": "Uncoupled", "joint": "Joint (A,X)"}
NONMET_MAX_NB = {1: 1, 5: 4, 6: 4, 7: 4, 8: 2, 9: 1, 14: 4, 15: 5, 16: 6, 17: 1, 35: 1, 53: 1}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)[:120]


# ======================================================================================================================
# Stage 1 - chemical integrity
# ======================================================================================================================
def _graph(atoms, mult=1.15):
    from ase.neighborlist import natural_cutoffs, neighbor_list

    i, j = neighbor_list("ij", atoms, natural_cutoffs(atoms, mult=mult))
    nb = [[] for _ in range(len(atoms))]
    for a, b in zip(i, j):
        if a != b:
            nb[int(a)].append(int(b))
    return nb


def chem_integrity(atoms) -> dict:
    from ase.neighborlist import neighbor_list

    z = atoms.get_atomic_numbers()
    n = len(z)
    d = neighbor_list("d", atoms, 2.0)
    dmin = float(d.min()) if len(d) else 9.0
    nb = _graph(atoms)
    met = ~np.isin(z, list(E.NONMETAL_Z))
    bad_val = bad_cn = isolated = 0
    for k in range(n):
        if met[k]:
            cn = len(nb[k])
            if cn < 2 or cn > 12:
                bad_cn += 1
        else:
            nm = [m for m in nb[k] if not met[m]]
            lim = NONMET_MAX_NB.get(int(z[k]), 6)
            if len(nm) > lim:
                bad_val += 1
            if int(z[k]) in (1, 9, 17, 35, 53) and len(nb[k]) > 1 and len(nm) == 0 and len(nb[k]) > 3:
                bad_val += 1
            if len(nb[k]) == 0:
                isolated += 1
    out = {
        "n_atoms": n, "d_min": dmin, "clash_free": dmin >= D_MIN, "n_valence_viol": bad_val, "n_metal_cn_viol": bad_cn,
        "n_isolated": isolated, "valence_viol_frac": bad_val / n, "metal_cn_viol_frac": bad_cn / max(int(met.sum()), 1),
    }
    try:  # optional pymatgen sanity (not installed in the local env)
        from pymatgen.io.ase import AseAtomsAdaptor

        out["pymatgen_is_valid_0.5"] = bool(AseAtomsAdaptor.get_structure(atoms).is_valid(tol=0.5))
    except Exception:  # noqa: BLE001
        pass
    return out


def mutation_report(ref, new) -> dict:
    """Atom-wise comparison of ``new`` against the PORMake reference (same atom order)."""
    zr, zn = ref.get_atomic_numbers(), new.get_atomic_numbers()
    if len(zr) != len(zn):
        return {"n_preserved": False, "status": "n_atoms_differ"}
    cls, parent, pvec = E.classify_atoms(ref)
    ch = zr != zn
    grp = {
        "metal": np.isin(cls, (E.METAL_M2, E.METAL_M3, E.METAL_OTH)),
        "organic_backbone": cls == E.PIN,
        "terminal_H_halogen_on_C": np.isin(cls, (E.TERM_H, E.TERM_X)),
        "terminal_on_heteroatom": cls == E.TERM_HET,
    }
    n = len(zr)
    illegal = np.zeros(n, dtype=bool)
    for k in np.where(ch)[0]:
        c = int(cls[k])
        allowed = E.allowed_set_of_cls(c)
        illegal[k] = (c not in E.MUTABLE_CLS) or (int(zn[k]) not in allowed)
    # substituent bond-length sanity on mutated terminal sites
    from ase.data import covalent_radii as CR
    from ase.geometry import find_mic

    geo_ok = geo_n = 0
    for k in np.where(ch & np.isin(cls, (E.TERM_H, E.TERM_X)))[0]:
        p = int(parent[k])
        if p < 0:
            continue
        D, _ = find_mic(new.positions[p] - new.positions[k], new.cell, new.pbc)
        geo_n += 1
        geo_ok += int(abs(np.linalg.norm(D) - (CR[int(zr[p])] + CR[int(zn[k])])) <= 0.25)
    pairs: dict[str, int] = {}
    for k in np.where(ch)[0]:
        key = f"{E.SYM.get(int(zr[k]), int(zr[k]))}->{E.SYM.get(int(zn[k]), int(zn[k]))}"
        pairs[key] = pairs.get(key, 0) + 1
    return {
        "n_preserved": True, "frac_atoms_mutated": float(ch.mean()), "n_mutated": int(ch.sum()),
        "mutated_by_class_frac_of_class": {k: float((ch & m).sum() / max(int(m.sum()), 1)) for k, m in grp.items()},
        "mutated_by_class_n": {k: int((ch & m).sum()) for k, m in grp.items()},
        "n_illegal_mutations": int(illegal.sum()), "n_substituent_geom_checked": geo_n, "n_substituent_geom_ok": geo_ok,
        "mutation_pairs": pairs, "composition_changed": bool(not np.array_equal(np.sort(zr), np.sort(zn))),
    }


def stage1(arms: dict[str, dict[str, str]]) -> dict:
    from ase.io import read

    ref_paths = arms.get("as_assembled", {})
    out: dict = {"per_arm": {}, "per_structure": {}}
    for arm, paths in arms.items():
        rows = []
        for qid, p in paths.items():
            if not p or not Path(p).is_file():
                continue
            try:
                at = read(p)
                r = {"query_id": qid, **chem_integrity(at)}
                if arm != "as_assembled" and qid in ref_paths and Path(ref_paths[qid]).is_file():
                    r["mut"] = mutation_report(read(ref_paths[qid]), at)
                rows.append(r)
            except Exception as e:  # noqa: BLE001
                rows.append({"query_id": qid, "error": f"{type(e).__name__}:{str(e)[:80]}"})
        ok = [r for r in rows if "error" not in r]
        agg: dict = {
            "n": len(ok), "n_errors": len(rows) - len(ok),
            "clash_free_rate": float(np.mean([r["clash_free"] for r in ok])) if ok else None,
            "d_min_median": float(np.median([r["d_min"] for r in ok])) if ok else None,
            "valence_viol_frac_mean": float(np.mean([r["valence_viol_frac"] for r in ok])) if ok else None,
            "structures_with_valence_viol": float(np.mean([r["n_valence_viol"] > 0 for r in ok])) if ok else None,
            "metal_cn_viol_frac_mean": float(np.mean([r["metal_cn_viol_frac"] for r in ok])) if ok else None,
            "isolated_atoms_total": int(sum(r["n_isolated"] for r in ok)) if ok else None,
        }
        mu = [r["mut"] for r in ok if "mut" in r and r["mut"].get("n_preserved")]
        if mu:
            tot_m = sum(m["n_mutated"] for m in mu)
            agg["mutation"] = {
                "n_structures": len(mu),
                "frac_atoms_mutated_mean": float(np.mean([m["frac_atoms_mutated"] for m in mu])),
                "frac_structures_any_mutation": float(np.mean([m["n_mutated"] > 0 for m in mu])),
                "mutated_atoms_total": int(tot_m),
                "by_class_n": {k: int(sum(m["mutated_by_class_n"][k] for m in mu)) for k in mu[0]["mutated_by_class_n"]},
                "by_class_frac_of_class_mean": {k: float(np.mean([m["mutated_by_class_frac_of_class"][k] for m in mu])) for k in mu[0]["mutated_by_class_frac_of_class"]},
                "illegal_mutations_total": int(sum(m["n_illegal_mutations"] for m in mu)),
                "substituent_geom_ok_rate": (float(sum(m["n_substituent_geom_ok"] for m in mu) / max(sum(m["n_substituent_geom_checked"] for m in mu), 1))
                                             if sum(m["n_substituent_geom_checked"] for m in mu) else None),
                "n_atoms_preserved_all": True, "composition_changed_structures": int(sum(m["composition_changed"] for m in mu)),
            }
        bad_n = [r for r in ok if "mut" in r and not r["mut"].get("n_preserved", True)]
        if bad_n:
            agg.setdefault("mutation", {})["n_atoms_preserved_all"] = False
        out["per_arm"][arm] = agg
        out["per_structure"][arm] = rows
    return out


# ======================================================================================================================
# Stage 2 - UMA
# ======================================================================================================================
def _rows_from_dir(d: Path) -> dict[str, dict]:
    rows = {}
    for p in sorted(d.glob("shard_*.jsonl")) + [d / "results.jsonl"]:
        if p.is_file():
            for line in p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    rows[r.get("tag")] = r
    return rows


def stage2(arms, args, out_dir: Path) -> dict:
    import run_uma_scaled_panel as U

    jsonl = out_dir / "uma_rows.jsonl"
    done = {}
    if jsonl.is_file():
        for line in jsonl.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["tag"]] = r
    reuse = _rows_from_dir(args.reuse_uma_dir) if args.reuse_uma_dir and args.reuse_uma_dir.is_dir() else {}
    calc = None
    calc_name = "none"
    rows = []
    qids = sorted({q for a in arms.values() for q in a})
    with open(jsonl, "a") as f:
        for arm, paths in arms.items():
            for qid in qids:
                tag = f"{_safe(qid)}__{arm}"
                if tag in done:
                    rows.append(done[tag])
                    continue
                if tag in reuse and reuse[tag].get("status") in ("converged", "max_steps"):
                    r = dict(reuse[tag])
                    r["reused_from"] = str(args.reuse_uma_dir)
                    rows.append(r)
                    continue
                p = paths.get(qid)
                if not p or not Path(p).is_file():
                    continue
                if calc is None:
                    calc, calc_name = U.load_calculator(args.checkpoint, args.device, args.task, args.dummy_lj_calc)
                r = U.relax_one(p, calc, fmax=0.1, steps=500, task=args.task, tag=tag, max_atoms=args.max_atoms)
                r.update(query_id=qid, arm=arm, calculator=calc_name)
                f.write(json.dumps(r) + "\n")
                f.flush()
                rows.append(r)
    ok = [r for r in rows if r.get("status") in ("converged", "max_steps")]
    by_arm: dict[str, dict] = {}
    for arm in arms:
        ar = [r for r in ok if r.get("arm") == arm]
        f0 = np.array([r.get("max_force_initial", np.nan) for r in ar], dtype=float)
        de = np.array([r.get("dE_eV_per_atom", np.nan) for r in ar], dtype=float)
        st = np.array([r.get("steps", np.nan) for r in ar], dtype=float)
        br = np.array([r.get("bond_retention", np.nan) for r in ar], dtype=float)
        cv = np.array([1.0 if r.get("status") == "converged" else 0.0 for r in ar])
        by_arm[arm] = {
            "n": len(ar), "F0": {**U._median_iqr(f0), "median_ci95": U._bootstrap_ci(f0)},
            "dE_per_atom": {**U._median_iqr(de), "median_ci95": U._bootstrap_ci(de)}, "FIRE_steps": U._median_iqr(st),
            "bond_retention": U._median_iqr(br), "convergence_pct": float(100 * cv.mean()) if len(cv) else None,
            "reused_rows": int(sum("reused_from" in r for r in ar)),
        }
    q: dict[str, dict[str, dict]] = {}
    for r in ok:
        q.setdefault(str(r["query_id"]), {})[r["arm"]] = r
    paired: dict[str, dict] = {}
    for base in ("as_assembled", "shcf"):
        for arm in arms:
            if arm == base:
                continue
            dl, w = [], 0
            for qid, d in q.items():
                if base in d and arm in d:
                    a, b = float(d[base]["max_force_initial"]), float(d[arm]["max_force_initial"])
                    if np.isfinite(a) and np.isfinite(b):
                        dl.append(b - a)
                        w += int(b < a)
            dl = np.array(dl)
            paired[f"{arm}_vs_{base}"] = {
                "n_pairs": len(dl), "wins": w, "win_rate": float(w / len(dl)) if len(dl) else None,
                "median_F0_delta": float(np.median(dl)) if len(dl) else None, "wilcoxon_p": U._wilcoxon_p(dl),
            }
    return {"calculator": calc_name, "arms": by_arm, "paired": paired, "n_rows_ok": len(ok)}


# ======================================================================================================================
# Stage 3 - disjoint OOF property check
# ======================================================================================================================
def stage3(arms, ymap: dict[str, float], args) -> dict:
    sp = args.surrogate
    if not sp or not Path(sp).is_file():
        return {"status": "unavailable", "reason": f"surrogate joblib not found ({sp}); set --surrogate / ABL30_SURROGATE (PRAGYA)"}
    import joblib
    from eval_e2e_cifs import Surrogate, score_paths
    from scipy.stats import pearsonr, wilcoxon

    sur = Surrogate(joblib.load(sp))
    sur.use = [3, 4]  # folds NOT used by assemble_and_refine --rerank-models {0,1,2}
    allp = sorted({p for a in arms.values() for p in a.values() if p and Path(p).is_file()})
    sc = score_paths(allp, floor=0.6, feat_version=sur.feat_version, workers=args.workers)
    pred = {}
    for p in allp:
        feat = (sc.get(p) or {}).get("feat")
        if feat is not None:
            pred[p] = float(sur.predict(np.asarray(feat, dtype=np.float32)[None], fold=None)[0])
    out: dict = {"status": "ok", "folds": [3, 4], "n_fold_models": len(sur.models), "arms": {}, "paired": {}}
    per: dict[str, dict[str, float]] = {}
    for arm, paths in arms.items():
        qs = [q for q in paths if paths[q] in pred and np.isfinite(ymap.get(q, np.nan))]
        yh = np.array([pred[paths[q]] for q in qs])
        ys = np.array([ymap[q] for q in qs])
        per[arm] = dict(zip(qs, np.abs(yh - ys)))
        out["arms"][arm] = {
            "n": len(qs), "mae": float(np.abs(yh - ys).mean()) if len(qs) else None,
            "pearson_r": float(pearsonr(yh, ys)[0]) if len(qs) > 2 else None,
            "yhat_mean": float(yh.mean()) if len(qs) else None, "ystar_mean": float(ys.mean()) if len(qs) else None,
        }
    for base in ("as_assembled", "shcf"):
        for arm in arms:
            if arm == base or base not in per or arm not in per:
                continue
            common = sorted(set(per[base]) & set(per[arm]))
            d = np.array([per[arm][q] - per[base][q] for q in common])
            p = float("nan")
            if len(d) >= 5 and not np.allclose(d, 0):
                p = float(wilcoxon(d).pvalue)
            out["paired"][f"{arm}_vs_{base}"] = {
                "n": len(d), "mean_delta_abs_err": float(d.mean()) if len(d) else None, "frac_improved": float((d < 0).mean()) if len(d) else None,
                "wilcoxon_p": p,
            }
    return out


# ======================================================================================================================
# Gates
# ======================================================================================================================
def gates(s1, s2, s3, joint_arms: list[str], args) -> dict:
    res: dict = {}
    for ja in joint_arms:
        g: dict = {}
        a, ref = s1["per_arm"].get(ja, {}), s1["per_arm"].get("as_assembled", {})
        mu = a.get("mutation") or {}
        # C1 chemical integrity (never worse than PORMake)
        if a and ref and a.get("clash_free_rate") is not None:
            ok_clash = a["clash_free_rate"] >= ref["clash_free_rate"] - 1e-9
            ok_val = a["valence_viol_frac_mean"] <= ref["valence_viol_frac_mean"] + 0.005
            ok_cn = a["metal_cn_viol_frac_mean"] <= ref["metal_cn_viol_frac_mean"] + 0.01
            g["C1_chemical_integrity"] = {"pass": bool(ok_clash and ok_val and ok_cn), "clash_free": [a["clash_free_rate"], ref["clash_free_rate"]],
                                           "valence_viol": [a["valence_viol_frac_mean"], ref["valence_viol_frac_mean"]],
                                           "metal_cn_viol": [a["metal_cn_viol_frac_mean"], ref["metal_cn_viol_frac_mean"]]}
        else:
            g["C1_chemical_integrity"] = {"pass": None, "reason": "arm or reference missing"}
        # C2 mutation legality
        if mu:
            bb = mu["by_class_n"].get("organic_backbone", 0) + mu["by_class_n"].get("terminal_on_heteroatom", 0)
            geo = mu.get("substituent_geom_ok_rate")
            c2 = mu["illegal_mutations_total"] == 0 and mu["n_atoms_preserved_all"] and (geo is None or geo >= 0.95)
            if "unconstrained" in ja:
                c2 = bool(mu["n_atoms_preserved_all"])  # unconstrained is *expected* to break legality; report, gate only atom count
                g["C2_mutation_legality"] = {"pass": bool(c2), "note": "unconstrained arm: legality violations reported, not gated", "backbone_or_hetero_mutations": bb,
                                              "illegal_total": mu["illegal_mutations_total"], "frac_atoms_mutated": mu["frac_atoms_mutated_mean"]}
            else:
                g["C2_mutation_legality"] = {"pass": bool(c2), "illegal_total": mu["illegal_mutations_total"], "backbone_or_hetero_mutations": bb,
                                              "substituent_geom_ok_rate": geo, "frac_atoms_mutated": mu["frac_atoms_mutated_mean"]}
        else:
            g["C2_mutation_legality"] = {"pass": None, "reason": "no mutation report"}
        # U1 / U2 / U3 UMA
        if s2 and s2.get("paired"):
            pa = s2["paired"].get(f"{ja}_vs_as_assembled")
            ps = s2["paired"].get(f"{ja}_vs_shcf")
            arms2 = s2["arms"]
            if pa and pa["n_pairs"] >= 5:
                g["U1_beats_pormake"] = {"pass": bool(pa["median_F0_delta"] < 0 and pa["win_rate"] > 0.5 and (pa["wilcoxon_p"] == pa["wilcoxon_p"]) and pa["wilcoxon_p"] < 0.05), **pa}
            else:
                g["U1_beats_pormake"] = {"pass": None, "reason": "insufficient UMA pairs"}
            if ps and ps["n_pairs"] >= 5:
                better = ps["median_F0_delta"] < 0 and ps["wilcoxon_p"] == ps["wilcoxon_p"] and ps["wilcoxon_p"] < 0.05
                noninf = ps["median_F0_delta"] <= args.noninf_F0 or not (ps["wilcoxon_p"] == ps["wilcoxon_p"] and ps["wilcoxon_p"] < 0.05)
                g["U2_vs_shcf"] = {"strictly_better": bool(better), "non_inferior": bool(noninf), "pass": bool(noninf), **ps}
            else:
                g["U2_vs_shcf"] = {"pass": None, "reason": "SHCF rows/pairs missing"}
            if ja in arms2 and "shcf" in arms2:
                bj, bs = arms2[ja]["bond_retention"]["median"], arms2["shcf"]["bond_retention"]["median"]
                cj, cs = arms2[ja]["convergence_pct"], arms2["shcf"]["convergence_pct"]
                g["U3_bonds_and_convergence"] = {"pass": bool(bj >= bs - 0.005 and cj >= cs - 3.4), "bond_retention": [bj, bs], "convergence_pct": [cj, cs]}
        else:
            for k in ("U1_beats_pormake", "U2_vs_shcf", "U3_bonds_and_convergence"):
                g[k] = {"pass": None, "reason": "UMA stage not run / unavailable"}
        # P1 property
        if s3 and s3.get("status") == "ok" and ja in s3["arms"] and "as_assembled" in s3["arms"]:
            aj, ar = s3["arms"][ja], s3["arms"]["as_assembled"]
            pp = s3["paired"].get(f"{ja}_vs_as_assembled", {})
            ok = aj["mae"] <= ar["mae"] + 1e-9 and (aj["pearson_r"] is None or ar["pearson_r"] is None or aj["pearson_r"] >= ar["pearson_r"] - 0.02)
            g["P1_oof_property"] = {"pass": bool(ok), "mae": [aj["mae"], ar["mae"]], "pearson_r": [aj["pearson_r"], ar["pearson_r"]], "paired": pp}
            sh = [k for k in s3["arms"] if k.startswith(ja) and "shuf" in k]
            if sh:
                g["P2_reward_hacking_control"] = {"pass": bool(aj["mae"] < s3["arms"][sh[0]]["mae"]), "mae_true_y": aj["mae"], "mae_shuffled_y": s3["arms"][sh[0]]["mae"]}
        else:
            g["P1_oof_property"] = {"pass": None, "reason": (s3 or {}).get("reason", "property stage unavailable")}
        # verdict
        must = [g["C1_chemical_integrity"]["pass"], g["C2_mutation_legality"]["pass"], g["U1_beats_pormake"]["pass"], g["U3_bonds_and_convergence"]["pass"] if "U3_bonds_and_convergence" in g else None]
        benefit = [g["U2_vs_shcf"].get("strictly_better"), g["P1_oof_property"]["pass"]]
        if any(m is False for m in must[:2]):
            verdict = "NO-GO (chemistry / physics gate failed)"
        elif any(m is None for m in must) or g["U2_vs_shcf"]["pass"] is None:
            verdict = "INCONCLUSIVE (UMA / property stages unavailable or incomplete)"
        elif any(m is False for m in must) or g["U2_vs_shcf"]["pass"] is False:
            verdict = "NO-GO (physics not beneficial or worse than SHCF)"
        elif benefit[0] or benefit[1]:
            verdict = "GO (passes all hard gates and shows benefit over SHCF and/or property fidelity)"
        else:
            verdict = "NO-GO (safe but no benefit over SHCF)"
        res[ja] = {"gates": g, "verdict": verdict}
    return res


# ======================================================================================================================
def load_manifests(paths: list[str]) -> dict[str, dict]:
    m: dict[str, dict] = {}
    for pat in paths:
        for p in sorted(glob.glob(pat)) or [pat]:
            if Path(p).is_file():
                m.update(json.loads(Path(p).read_text()))
    return m


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", nargs="+", required=True, help="manifest json(s) from refine_joint.py (globs ok)")
    ap.add_argument("--extra-arm", action="append", default=[], help="NAME=manifest.json (its 'joint' entry becomes arm NAME)")
    ap.add_argument("--arms", default="as_assembled,shcf,joint")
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
    ap.add_argument("--noninf-F0", type=float, default=0.5, help="eV/A tolerance for 'non-inferior to SHCF'")
    args = ap.parse_args()

    out_dir = SB.assert_writable(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = SB.snapshot()
    man = load_manifests(args.manifest)
    want = [a for a in args.arms.split(",") if a]
    arms: dict[str, dict[str, str]] = {a: {q: v.get(a, "") for q, v in man.items() if v.get(a)} for a in want}
    ymap = {q: float(v.get("y", np.nan)) for q, v in man.items()}
    joint_arms = [a for a in want if a.startswith("joint")]
    for spec in args.extra_arm:
        name, mp = spec.split("=", 1)
        m2 = json.loads(Path(mp).read_text())
        arms[name] = {q: v["joint"] for q, v in m2.items() if v.get("joint")}
        for q, v in m2.items():
            ymap.setdefault(q, float(v.get("y", np.nan)))
        if not name.endswith("shufy") and "shuf" not in name:
            joint_arms.append(name)
    print(f"arms: { {a: len(p) for a, p in arms.items()} }  panel n={len(man)}", flush=True)

    t0 = time.time()
    s1 = stage1(arms)
    print(f"[stage1] done ({time.time() - t0:.0f}s)", flush=True)
    s2 = None
    if not args.skip_uma:
        try:
            s2 = stage2(arms, args, out_dir)
        except SystemExit as e:
            s2 = {"status": "unavailable", "reason": str(e)}
        except Exception as e:  # noqa: BLE001
            s2 = {"status": "unavailable", "reason": f"{type(e).__name__}: {str(e)[:200]}"}
    else:
        s2 = {"status": "skipped"}
    if args.dummy_lj_calc and isinstance(s2, dict):
        s2["WARNING"] = "dummy LJ calculator: numbers are plumbing only"
    s3 = stage3(arms, ymap, args)
    g = gates(s1, s2 if (s2 and "paired" in s2 and not args.dummy_lj_calc) else None, s3, joint_arms, args)
    result = {
        "panel_n": len(man), "arms": {a: len(p) for a, p in arms.items()}, "stage1_chemical": {k: v for k, v in s1.items() if k != "per_structure"},
        "stage2_uma": s2, "stage3_oof_property": s3, "go_no_go": g, "protected_files_check": SB.verify_unchanged(snap),
    }
    SB.write_json(out_dir / "eval_joint_crystalflow.json", result)
    SB.write_json(out_dir / "stage1_per_structure.json", s1["per_structure"])
    md = render_md(result)
    SB.write_text(out_dir / "eval_joint_crystalflow.md", md)
    print(md)


def render_md(r: dict) -> str:
    L = ["# Joint (A,X) go / no-go\n", f"panel n = {r['panel_n']}; arms = {r['arms']}\n", "## Stage 1: chemical integrity\n",
         "| arm | n | zero-clash | median d_min | valence-viol atoms | metal-CN viol | %atoms mutated | illegal mut. | subst. geom OK |", "|---|---|---|---|---|---|---|---|---|"]
    for a, v in r["stage1_chemical"]["per_arm"].items():
        mu = v.get("mutation") or {}
        L.append(f"| {a} | {v['n']} | {v['clash_free_rate']} | {v['d_min_median']} | {v['valence_viol_frac_mean']} | {v['metal_cn_viol_frac_mean']} | "
                 f"{mu.get('frac_atoms_mutated_mean', '-')} | {mu.get('illegal_mutations_total', '-')} | {mu.get('substituent_geom_ok_rate', '-')} |")
    for a, v in r["stage1_chemical"]["per_arm"].items():
        mu = v.get("mutation")
        if mu:
            L.append(f"\n`{a}` mutated atoms by input class: {mu['by_class_n']}  (mean fraction of each class: {mu['by_class_frac_of_class_mean']})")
    L.append("\n## Stage 2: UMA\n")
    s2 = r["stage2_uma"] or {}
    if "arms" in s2:
        L += ["| arm | n | F0 median [CI] | dE/atom | bond ret. | conv % | FIRE steps |", "|---|---|---|---|---|---|---|"]
        for a, v in s2["arms"].items():
            L.append(f"| {a} | {v['n']} | {v['F0']['median']:.2f} {['%.2f' % x for x in v['F0']['median_ci95']]} | {v['dE_per_atom']['median']:.3f} | {v['bond_retention']['median']:.3f} | {v['convergence_pct']} | {v['FIRE_steps']['median']} |")
        L.append(f"\npaired: {json.dumps(s2['paired'])}")
    else:
        L.append(str(s2))
    L.append("\n## Stage 3: OOF property (folds 3,4)\n")
    L.append(json.dumps(r["stage3_oof_property"], indent=1))
    L.append("\n## Gates / verdict\n")
    for ja, v in r["go_no_go"].items():
        L.append(f"### {ja}: **{v['verdict']}**")
        for k, gv in v["gates"].items():
            L.append(f"* {k}: pass={gv.get('pass')}  {({kk: vv for kk, vv in gv.items() if kk != 'pass'})}")
    L.append(f"\nprotected files unchanged: `{r['protected_files_check']['ok']}`")
    return "\n".join(L)


if __name__ == "__main__":
    main()
