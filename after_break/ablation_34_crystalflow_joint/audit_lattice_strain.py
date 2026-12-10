#!/usr/bin/env python3
"""Step-1 audit for the CrystalFlow joint module (Ablation 34): training-data contract, lattice-strain prior, per-MOF swap sites.
READ-ONLY w.r.t. everything outside this directory.

  A. training-data contract (probed on a joint cache + static facts from the Ab32 code): how CIFs -> periodic halo graphs
     (r_halo / r_cut), how the local perturbation sigma_x is drawn, whether y (co2_wc) is attached to every chunk.
  B. LATTICE STRAIN PRIOR from the UMA panel: ``volume_ratio`` (relaxed / as-assembled volume) is stored per row in
     ``uma_scaled_60/shard_*.jsonl`` (run_uma_scaled_panel.relax_one). Volume only constrains k_1+k_2+k_3 = ln(V_ratio)
     (k is the log of the polar factor P, ``lattice_polar.py``) so, assuming iid per-component strain,
         sigma_k ~= rms(ln V_ratio) / sqrt(3)               (volume-only estimate; shear needs the full 6-D drift below)
     ``--relax-drift N`` (needs UMA, PRAGYA) relaxes N PORMake CIFs and records the FULL 6-D drift  dk = k(relaxed) - k(input).
  C. per-MOF counts of isovalent-exchangeable metal sites and terminal -H/-F/-Cl/-Br sites (ARC train sample + local strict-novel PORMake).

  python audit_lattice_strain.py --uma-dir $PAPER/icml_baselines/uma_scaled_60 --cache clouds/cf_smoke_train.pt   # PRAGYA / local
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
for _p in (AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm", HERE, AFTER_BREAK / "paper_artifacts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import elements as E  # noqa: E402
import sandbox as SB  # noqa: E402

DEFAULT_UMA_DIR = AFTER_BREAK / "paper_artifacts" / "icml_baselines" / "uma_scaled_60"


def _q(x: np.ndarray) -> dict:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if not len(x):
        return {"n": 0}
    p = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {"n": int(len(x)), "mean": float(x.mean()), "p05": float(p[0]), "p25": float(p[1]), "median": float(p[2]), "p75": float(p[3]),
            "p95": float(p[4]), "min": float(x.min()), "max": float(x.max())}


# ---------------------------------------------------------------------------------------------------------------- A
def part_a(cache: Path | None) -> dict:
    import inspect

    import halo as H
    from seq_flow import FlowConfig, SeqPhysFlow

    fc = FlowConfig()
    res: dict = {
        "periodic_graph": {
            "r_cut_A (ChunkFlowNet.edges)": fc.r_cut, "r_halo_A (halo.R_HALO)": H.R_HALO, "max_halo": H.MAX_HALO, "n_max_active": H.N_MAX,
            "construction": "ASE periodic neighbour list over EVERY lattice image within r_halo of an active atom (valid for cells shorter than 2 r_halo); "
                            "halo atoms are fixed context (is_halo=1), chunk coordinates are relative to the chunk centroid",
        },
        "sigma_x_paper_recipe": {
            "sigma_local_max_A": 0.12, "draw": "sigma ~ U(0, sigma_local_max) per chunk; x0 = x1 + zero-mean N(0, sigma^2) on ACTIVE atoms (SeqPhysFlow.make_x0)",
            "shift_sigma": 0.0, "max_rot_deg": 0.0, "p_clean_internal": 0.0, "lattice": "FIXED: the cell is never perturbed in Ab32 (no lattice variable exists)",
        },
        "make_x0_source": inspect.getsource(SeqPhysFlow.make_x0).count("\n"),
    }
    if cache and cache.is_file():
        import torch

        blob = torch.load(cache, map_location="cpu", weights_only=False)
        rows, meta = blob["chunks"], blob.get("meta", {})
        ys = np.array([r["y"] for r in rows], dtype=float)
        res["cache_probe"] = {
            "cache": str(cache), "n_chunks": len(rows), "n_cells": int(meta.get("n_cells_ok", 0)), "y_label": "co2_wc (Ab29 label CSV mofid_arc_co2_wc_{split}.csv)",
            "fraction_chunks_with_finite_y": float(np.isfinite(ys).mean()), "y_mean": meta.get("y_mean"), "y_std": meta.get("y_std"),
            "chunk_row_keys": sorted(rows[0].keys()) if rows else [],
            "cells_have_exact_cell_matrix": bool(meta.get("cells")), "rows_have_centroid(cent)": bool(rows and "cent" in rows[0]),
            "y_is_attached_to_each_training_CIF": bool(np.isfinite(ys).all()),
        }
    return res


# ---------------------------------------------------------------------------------------------------------------- B
def part_b_uma(uma_dir: Path) -> dict:
    rows = []
    for p in sorted(uma_dir.glob("shard_*.jsonl")) if uma_dir.is_dir() else []:
        rows += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    if not rows:
        return {"status": "unavailable", "reason": f"no shard_*.jsonl under {uma_dir} (they live on PRAGYA; only uma_scaled_60_summary.json "
                                                  "(no volume_ratio) is in this checkout)", "pending": "rerun with --uma-dir on PRAGYA"}
    ok = [r for r in rows if r.get("status") in ("converged", "max_steps") and np.isfinite(r.get("volume_ratio", np.nan))]
    out: dict = {"status": "ok", "n_rows": len(rows), "n_ok": len(ok), "arms": {}}
    for arm in sorted({r.get("arm") for r in ok}):
        vr = np.array([r["volume_ratio"] for r in ok if r.get("arm") == arm], dtype=float)
        lv = np.log(vr)
        out["arms"][arm] = {
            "volume_ratio": _q(vr), "abs_pct_volume_change": _q(100 * np.abs(vr - 1)), "rms_ln_volume_ratio": float(np.sqrt(np.mean(lv**2))),
            "frac_within_2pct": float((np.abs(vr - 1) < 0.02).mean()), "frac_within_5pct": float((np.abs(vr - 1) < 0.05).mean()),
            "sigma_k_volume_only_iid": float(np.sqrt(np.mean(lv**2)) / np.sqrt(3.0)),
            "sigma_k_volume_only_isotropic_dk_norm_over_sqrt6": float(np.sqrt(np.mean(lv**2)) / np.sqrt(3.0) / np.sqrt(6.0) * np.sqrt(6.0)),
        }
    a = out["arms"].get("as_assembled")
    if a:
        s = a["sigma_k_volume_only_iid"]
        out["recommended_sigma_k"] = {
            "volume_only_estimate": s, "suggested_default": float(np.clip(round(s * 1.25 * 100) / 100, 0.02, 0.08)),
            "note": "PORMake -> UMA drift; the training prior k_0 = k_1 + sigma_k eps should be at least this large (x1.25 margin) so that the "
                    "flow covers the test-time strain. Shear components are NOT constrained by volume_ratio: use --relax-drift for the 6-D value.",
        }
    out["arm_volume_closeness_to_1"] = {k: v["abs_pct_volume_change"].get("median") for k, v in out["arms"].items()}
    return out


def relax_drift(cifs: list[str], args) -> dict:
    """Full 6-D drift dk = k(UMA-relaxed cell) - k(input cell) for PORMake CIFs (needs UMA or --dummy-lj-calc)."""
    import torch
    from ase.io import read
    from ase.optimize import FIRE

    import run_uma_scaled_panel as U
    from lattice_polar import lattice_to_polar, right_handed_cell
    from relax_eval_gen import _cell_filter, _prepare_atoms

    calc, name = U.load_calculator(args.checkpoint, args.device, args.task, args.dummy_lj_calc)
    recs = []
    for p in cifs:
        try:
            at = read(p)
            if len(at) > args.max_atoms:
                continue
            c0, _ = right_handed_cell(np.asarray(at.cell, dtype=float))
            _prepare_atoms(at, args.task)
            at.calc = calc
            FIRE(_cell_filter(at), logfile=None).run(fmax=0.1, steps=args.relax_steps)
            c1 = np.asarray(at.cell, dtype=float)
            if np.linalg.det(c1) < 0:
                c1, _ = right_handed_cell(c1)
            k0 = lattice_to_polar(torch.as_tensor(c0.T[None]))[1][0].numpy()
            k1 = lattice_to_polar(torch.as_tensor(c1.T[None]))[1][0].numpy()
            recs.append({"cif": p, "dk": (k1 - k0).tolist(), "volume_ratio": float(abs(np.linalg.det(c1)) / abs(np.linalg.det(c0)))})
        except Exception as e:  # noqa: BLE001
            recs.append({"cif": p, "error": f"{type(e).__name__}: {str(e)[:80]}"})
    dk = np.array([r["dk"] for r in recs if "dk" in r])
    out = {"calculator": name, "n": int(len(dk)), "relax_steps": args.relax_steps, "records": recs}
    if len(dk):
        out.update(dk_rms_per_component=np.sqrt((dk**2).mean(0)).tolist(), sigma_k_rms_all=float(np.sqrt((dk**2).mean())),
                   dk_norm=_q(np.linalg.norm(dk, axis=1)))
    return out


# ---------------------------------------------------------------------------------------------------------------- C
def part_c(n_arc: int, n_novel: int, args) -> dict:
    import audit_step1 as A

    out: dict = {}

    def per_mof(rows: list[dict]) -> dict:
        rows = [r for r in rows if r]
        c = np.array([r["cls"] for r in rows], dtype=float)
        n = np.array([r["n"] for r in rows], dtype=float)
        m2, m3 = c[:, E.METAL_M2], c[:, E.METAL_M3]
        th, tx = c[:, E.TERM_H], c[:, E.TERM_X]
        halo_by = {s: np.array([r["term_by_elem"].get(z, 0) for r in rows], dtype=float) for s, z in (("F", 9), ("Cl", 17), ("Br", 35))}
        return {
            "n_mofs": len(rows), "atoms_per_mof": _q(n), "M2_sites_per_mof": _q(m2), "M3_sites_per_mof": _q(m3), "exchangeable_metal_sites_per_mof": _q(m2 + m3),
            "terminal_H_on_C_per_mof": _q(th), "terminal_halogen_on_C_per_mof": _q(tx), "terminal_F_per_mof": _q(halo_by["F"]),
            "terminal_Cl_per_mof": _q(halo_by["Cl"]), "terminal_Br_per_mof": _q(halo_by["Br"]), "terminal_monovalent_on_C_per_mof": _q(th + tx),
            "mutable_sites_per_mof": _q(m2 + m3 + th + tx), "frac_atoms_mutable_per_mof": _q((m2 + m3 + th + tx) / n),
            "mofs_with_any_halogen_on_C": float((tx > 0).mean()), "mofs_with_M2": float((m2 > 0).mean()), "mofs_with_M3": float((m3 > 0).mean()),
            "mofs_with_both_M2_and_M3": float(((m2 > 0) & (m3 > 0)).mean()),
        }

    if n_arc > 0 and Path(args.arc_zip).is_file():
        ids = A.sample_arc(n_arc, args.seed, args.train_csv)
        out["arc_train_sample"] = per_mof(A.census([(i, False) for i in ids], A._work_arc, args.workers, A._init_zip, (str(args.arc_zip),)))
    if n_novel > 0 and Path(args.recipes).is_file():
        paths, n_all = A.sample_novel(n_novel, args.seed, args.recipes, args.novel_cifs)
        out["strict_novel_pormake_sample"] = per_mof(A.census([(p, False) for p in paths], A._work_file, args.workers))
        out["strict_novel_pormake_sample"]["pool_size_local"] = n_all
    return out


def render_md(res: dict) -> str:
    L = ["# Ab34 lattice-strain / per-MOF audit (read-only)", ""]
    a = res["A_training_data_contract"]
    L += ["## A. Training-data contract", "", "```json", json.dumps({k: v for k, v in a.items() if k != "make_x0_source"}, indent=1), "```", ""]
    b = res["B_uma_volume_ratio"]
    L += ["## B. Lattice strain prior (PORMake -> UMA-relaxed)", ""]
    if b.get("status") != "ok":
        L += [f"**{b.get('status')}**: {b.get('reason')}", "", f"Default `sigma_k = 0.04` is therefore UNCALIBRATED here ({b.get('pending')}).", ""]
    else:
        L += ["| arm | median volume_ratio | median abs dV [%] | within 2% | within 5% | sigma_k (volume-only, iid) |", "|---|---|---|---|---|---|"]
        for arm, v in b["arms"].items():
            L.append(f"| {arm} | {v['volume_ratio']['median']:.4f} | {v['abs_pct_volume_change']['median']:.2f} | {v['frac_within_2pct']:.2f} | "
                     f"{v['frac_within_5pct']:.2f} | {v['sigma_k_volume_only_iid']:.4f} |")
        L += ["", f"recommended: `{json.dumps(b.get('recommended_sigma_k'))}`", ""]
    if "D_full_6d_drift" in res:
        d = res["D_full_6d_drift"]
        L += ["### full 6-D drift (relaxed - input)", "", f"n={d.get('n')} sigma_k(rms over comps)={d.get('sigma_k_rms_all')} per-comp={d.get('dk_rms_per_component')}", ""]
    L += ["## C. Exchangeable sites per MOF", ""]
    for name, v in res.get("C_per_mof_counts", {}).items():
        L += [f"### {name} (n={v['n_mofs']})", "", "| quantity | median | p25-p75 | p05-p95 | max |", "|---|---|---|---|---|"]
        for k in ("atoms_per_mof", "M2_sites_per_mof", "M3_sites_per_mof", "exchangeable_metal_sites_per_mof", "terminal_H_on_C_per_mof", "terminal_F_per_mof",
                  "terminal_Cl_per_mof", "terminal_Br_per_mof", "terminal_monovalent_on_C_per_mof", "mutable_sites_per_mof", "frac_atoms_mutable_per_mof"):
            q = v[k]
            L.append(f"| {k} | {q['median']:.3g} | {q['p25']:.3g}-{q['p75']:.3g} | {q['p05']:.3g}-{q['p95']:.3g} | {q['max']:.3g} |")
        L += ["", f"MOFs with M2 / M3 / both: {v['mofs_with_M2']:.2f} / {v['mofs_with_M3']:.2f} / {v['mofs_with_both_M2_and_M3']:.2f}; "
                  f"with any halogen on C: {v['mofs_with_any_halogen_on_C']:.3f}", ""]
    L += [f"protected files unchanged: `{res['protected_files_check']['ok']}`"]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--uma-dir", type=Path, default=DEFAULT_UMA_DIR)
    ap.add_argument("--cache", type=Path, default=HERE / "clouds" / "cf_smoke_train.pt")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "lattice_strain_audit.json")
    ap.add_argument("--n-arc", type=int, default=500)
    ap.add_argument("--n-novel", type=int, default=300)
    ap.add_argument("--arc-zip", type=Path, default=Path("/media/user/New/Jatin/phd/obj1/ARCMOF_20230516.zip"))
    ap.add_argument("--train-csv", type=Path, default=AFTER_BREAK / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv")
    ap.add_argument("--recipes", type=Path, default=AFTER_BREAK / "paper_artifacts" / "icml_baselines" / "shared_cache" / "recipe_cache.jsonl")
    ap.add_argument("--novel-cifs", type=Path, default=AFTER_BREAK / "paper_artifacts" / "icml_baselines" / "shared_cache" / "_shared_builds" / "cifs")
    ap.add_argument("--relax-drift", type=int, default=0, help="relax N novel CIFs with UMA and record the 6-D drift (PRAGYA)")
    ap.add_argument("--relax-steps", type=int, default=300)
    ap.add_argument("--checkpoint", default="uma-s-1p2")
    ap.add_argument("--task", default="odac")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dummy-lj-calc", action="store_true")
    ap.add_argument("--max-atoms", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    SB.assert_writable(args.out)
    snap = SB.snapshot()
    # NOTE: the multiprocessing census must run BEFORE torch is imported (fork after torch/OpenMP init can deadlock)
    c_counts = part_c(args.n_arc, args.n_novel, args)
    res = {"A_training_data_contract": part_a(args.cache), "B_uma_volume_ratio": part_b_uma(args.uma_dir)}
    if args.relax_drift > 0:
        import audit_step1 as A

        paths, _ = A.sample_novel(args.relax_drift, args.seed, args.recipes, args.novel_cifs)
        res["D_full_6d_drift"] = relax_drift(paths, args)
    res["C_per_mof_counts"] = c_counts
    res["protected_files_check"] = SB.verify_unchanged(snap)
    SB.write_json(args.out, res)
    md = render_md(res)
    SB.write_text(args.out.with_suffix(".md"), md)
    print(md)


if __name__ == "__main__":
    main()
