#!/usr/bin/env python3
"""Post Ab30→assemble→Ab31 refine evaluation.

Computes:
  (a) geometric validity on refined CIFs (min dist / bonded fraction)
  (b) uniqueness of recipes + novelty vs ARCMOF zip stems
  (c) y* distribution + optional property-head hook (not required)

Does NOT touch a running refine job's in-progress files beyond reading
completed ``*_refined.cif`` / ``results.json`` when present.

  python eval_assemble_bridge.py \\
    --bridge-dir results/assemble_bridge_co2_wc \\
    --arc-zip ~/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip \\
    --pred-csv results/pred_translator_co2_wc.csv \\
    --out results/assemble_bridge_co2_wc/eval_summary.json
"""
from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list


def geom_stats_from_text(cif: str) -> dict:
    atoms = read(io.StringIO(cif), format="cif")
    assert isinstance(atoms, Atoms)
    n = len(atoms)
    if n < 2:
        return {"natoms": n, "min_dist": float("nan"), "frac_bonded": 0.0, "volume": float("nan")}
    i, j, _d = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=1.2))
    D = atoms.get_all_distances(mic=True)
    np.fill_diagonal(D, np.inf)
    min_dist = float(D.min())
    bonded = set(int(a) for a in i) | set(int(b) for b in j)
    try:
        vol = float(atoms.get_volume())
    except Exception:
        vol = float("nan")
    return {
        "natoms": n,
        "min_dist": min_dist,
        "frac_bonded": float(len(bonded) / n),
        "n_bonds": int(len(i) // 2),
        "volume": vol,
    }


def load_arc_stems(zip_path: Path | None) -> set[str]:
    if zip_path is None or not zip_path.is_file():
        return set()
    stems: set[str] = set()
    with zipfile.ZipFile(zip_path) as zf:
        for n in zf.namelist():
            if n.endswith(".cif"):
                stems.add(Path(n).stem)
    return stems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--pred-csv", type=Path, default=None)
    ap.add_argument("--min-dist-floor", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0, help="max refined CIFs to score (0=all)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--eval-prop-ckpt",
        type=Path,
        default=None,
        help="optional property predictor; if missing, only y* distribution is reported",
    )
    args = ap.parse_args()

    bridge = args.bridge_dir
    refine_dir = bridge / "ab31_refine"
    cif_dir = bridge / "pormake_cifs"
    out = args.out or (bridge / "eval_summary.json")

    # --- recipe uniqueness / copy from pred or assembly_log ---
    recipe_stats: dict = {}
    pred_path = args.pred_csv
    if pred_path is None:
        cand = bridge / "assembly_log.csv"
        pred_path = cand if cand.is_file() else None
    if pred_path and pred_path.is_file():
        pred = pd.read_csv(pred_path)
        n = max(len(pred), 1)
        recipe_stats = {
            "n_queries": int(len(pred)),
            "unique_pred_recipes": int(pred["pred_mofid"].nunique()) if "pred_mofid" in pred.columns else None,
            "unique_pred_rate": float(pred["pred_mofid"].nunique() / n) if "pred_mofid" in pred.columns else None,
            "exact_recipe_rate": float(pred["exact_recipe"].mean()) if "exact_recipe" in pred.columns else None,
            "metal_ok_rate": float(pred["metal_ok"].mean()) if "metal_ok" in pred.columns else None,
            "linker_ok_rate": float(pred["linker_ok"].mean()) if "linker_ok" in pred.columns else None,
            "topo_ok_rate": float(pred["topo_ok"].mean()) if "topo_ok" in pred.columns else None,
        }
        if "neigh_mofid" in pred.columns and "pred_mofid" in pred.columns:
            recipe_stats["copy_neighbour_rate"] = float(
                (pred["pred_mofid"].astype(str) == pred["neigh_mofid"].astype(str)).mean()
            )

    # --- novelty vs ARC zip (by assemble_id / query stem) ---
    arc_stems = load_arc_stems(args.arc_zip)
    novelty: dict = {"arc_zip_stems": len(arc_stems)}
    log_path = bridge / "assembly_log.csv"
    if log_path.is_file() and arc_stems:
        log = pd.read_csv(log_path)
        aids = log.get("assemble_id", pd.Series(dtype=str)).astype(str)
        in_zip = aids.map(lambda x: x in arc_stems or (x.endswith("_repeat") and x in arc_stems))
        # template assemble_id is train ARC id → "in training zip" not novel structure source
        aids = aids.replace({"nan": ""})
        novelty["n_with_assemble_id"] = int((aids != "").sum())
        novelty["assemble_id_in_arc_zip_rate"] = float(in_zip.mean()) if len(aids) else None
        if "match" in log.columns:
            novelty["pormake_denovo_rate"] = float((log["match"].astype(str) == "denovo").mean())
        novelty["note"] = (
            "template rows copy train ARC CIFs (assemble_id in zip = known structure); "
            "match=='denovo' rows are PORMake builds with no assemble_id"
        )

    # --- geometric validity: refined (+ optional pre CIF) ---
    rows = []
    results_json = refine_dir / "results.json"
    meta_rows = []
    if results_json.is_file():
        blob = json.loads(results_json.read_text())
        meta_rows = blob.get("rows", [])
        refine_summary = blob.get("summary", {})
    else:
        refine_summary = {"note": "results.json not ready yet — scoring whatever *_refined.cif exist"}

    refined_files = sorted(refine_dir.glob("*_refined.cif")) if refine_dir.is_dir() else []
    if args.limit and args.limit > 0:
        refined_files = refined_files[: args.limit]

    by_qid = {str(r.get("query_id", "")): r for r in meta_rows}

    for fp in refined_files:
        qid = fp.name[: -len("_refined.cif")]
        try:
            g_r = geom_stats_from_text(fp.read_text())
        except Exception as e:
            rows.append({"query_id": qid, "error": f"refined:{e}", "ok": False})
            continue
        g_p = {}
        pre = cif_dir / f"{qid}.cif"
        if pre.is_file():
            try:
                g_p = geom_stats_from_text(pre.read_text())
            except Exception as e:
                g_p = {"error": str(e)}
        meta = by_qid.get(qid, {})
        ok = (
            g_r["min_dist"] == g_r["min_dist"]
            and g_r["min_dist"] >= args.min_dist_floor
            and g_r["frac_bonded"] > 0.5
        )
        rows.append(
            {
                "query_id": qid,
                "query_y": meta.get("query_y"),
                "mean_chunk_rms": meta.get("mean_chunk_rms"),
                "ref_natoms": g_r["natoms"],
                "ref_min_dist": g_r["min_dist"],
                "ref_frac_bonded": g_r["frac_bonded"],
                "ref_volume": g_r["volume"],
                "pre_natoms": g_p.get("natoms"),
                "pre_min_dist": g_p.get("min_dist"),
                "pre_frac_bonded": g_p.get("frac_bonded"),
                "pre_volume": g_p.get("volume"),
                "clash_free": bool(g_r["min_dist"] >= args.min_dist_floor),
                "ok": bool(ok),
            }
        )

    ok_rows = [r for r in rows if r.get("ok")]
    ys = [float(r["query_y"]) for r in rows if r.get("query_y") is not None and np.isfinite(r["query_y"])]
    geom = {
        "n_refined_scored": len(rows),
        "n_ok": len(ok_rows),
        "frac_ok": float(len(ok_rows) / max(len(rows), 1)),
        "mean_ref_min_dist": float(np.nanmean([r.get("ref_min_dist", np.nan) for r in rows])) if rows else None,
        "mean_pre_min_dist": float(np.nanmean([r.get("pre_min_dist", np.nan) for r in rows])) if rows else None,
        "mean_chunk_rms": float(np.nanmean([np.nan if r.get("mean_chunk_rms") is None else r["mean_chunk_rms"] for r in rows])) if rows else None,
        "mean_d_volume_ref_minus_pre": float(
            np.nanmean(
                [
                    (r["ref_volume"] - r["pre_volume"])
                    for r in rows
                    if r.get("ref_volume") == r.get("ref_volume")
                    and r.get("pre_volume") == r.get("pre_volume")
                ]
            )
        )
        if rows
        else None,
    }

    ab31_ckpt = str(refine_summary.get("ckpt") or "") or None
    ab31_prop = None
    if ab31_ckpt:
        low = ab31_ckpt.lower()
        ab31_prop = next((p for p in ("co2_wc", "co2_up", "co2_kh", "n2_up") if p in low), None)
    ab31_mismatch = None if ab31_prop is None else (ab31_prop != "co2_wc" or "odac" in (ab31_ckpt or "").lower())

    prop_block = {
        "query_y_n": len(ys),
        "query_y_mean": float(np.mean(ys)) if ys else None,
        "query_y_std": float(np.std(ys)) if ys else None,
        "query_y_p10": float(np.percentile(ys, 10)) if ys else None,
        "query_y_p50": float(np.percentile(ys, 50)) if ys else None,
        "query_y_p90": float(np.percentile(ys, 90)) if ys else None,
        "eval_prop_ckpt": str(args.eval_prop_ckpt) if args.eval_prop_ckpt else None,
        "ab31_ckpt": ab31_ckpt,
        "ab31_ckpt_prop": ab31_prop,
        "ab31_property_mismatch": ab31_mismatch,
        "eval_prop_note": (
            "y* distribution only here; |y_hat - y*| scoring is in eval_e2e_cifs.py (e2e_summary.json['e2e_eval']). "
            f"Ab31 ckpt (from ab31_refine/results.json): {ab31_ckpt or 'unknown'} -> conditioning prop "
            f"{ab31_prop or 'unknown'}" + (" (MISMATCH with ARC co2_wc)" if ab31_mismatch else "")
        ),
    }

    summary = {
        "bridge_dir": str(bridge),
        "refine_dir": str(refine_dir),
        "refine_job_summary": refine_summary,
        "recipe": recipe_stats,
        "novelty": novelty,
        "geometry": geom,
        "property": prop_block,
        "min_dist_floor": args.min_dist_floor,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "n_row_details": len(rows)}, indent=2))
    pd.DataFrame(rows).to_csv(out.with_name("eval_rows.csv"), index=False)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out} and {out.with_name('eval_rows.csv')}")


if __name__ == "__main__":
    main()
