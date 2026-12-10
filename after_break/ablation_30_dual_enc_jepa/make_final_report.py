#!/usr/bin/env python3
"""Consolidate baseline (translator) vs final (CFM-noise + Ab31 co2_wc) into FINAL_REPORT.json/.md.

  python make_final_report.py \
    --baseline-bridge results/assemble_bridge_co2_wc \
    --final-bridge    results/assemble_bridge_co2_wc_final \
    --baseline-pred   results/pred_translator_co2_wc.csv \
    --final-pred      results/pred_cfm_noise_co2_wc.csv \
    --out-dir         results/final_co2_wc_e2e

Two separate claims, reported separately:
  A. Ab30 recipe-level inverse design (y* -> metal;;linkers;;topo), with majority-class baselines.
  B. 3D: assembly (exact template / de novo PORMake / fallback template) + Ab31 refinement, scored by
     validity and an OOF surrogate, next to predict-train-mean and random-train-CIF baselines.
Missing optional inputs (eval_summary.json, e2e_summary.json) are reported as null, not fatal.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_TRAIN = HERE.parent / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv"


def majority_baselines(pred: pd.DataFrame, train: pd.DataFrame | None) -> dict:
    """Always-predict-the-train-mode and sample-from-train-marginal accuracies per component."""
    out: dict = {}
    if train is None or train.empty:
        return out
    for comp, tcol, qcol in (
        ("metal", "metal_key", "true_metal_key"),
        ("linker", "linker_set", "true_linker_set"),
        ("topo", "topology", "true_topology"),
        ("recipe", "mofid", "true_mofid"),
    ):
        if tcol not in train.columns or qcol not in pred.columns:
            continue
        p_train = train[tcol].astype(str).value_counts(normalize=True)
        mode = str(p_train.index[0])
        truth = pred[qcol].astype(str)
        p_q = truth.value_counts(normalize=True)
        out[comp] = {
            "train_mode": mode,
            "majority_ok_rate": float((truth == mode).mean()),
            "random_marginal_ok_rate": float(sum(p_q.get(k, 0.0) * v for k, v in p_train.items())),
        }
    return out


def recipe_stats(pred_csv: Path, train: pd.DataFrame | None) -> dict:
    df = pd.read_csv(pred_csv)
    n = max(len(df), 1)
    out = {
        "n_queries": int(len(df)),
        "unique_preds": int(df["pred_mofid"].nunique()) if "pred_mofid" in df else None,
        "unique_pred_rate": float(df["pred_mofid"].nunique() / n) if "pred_mofid" in df else None,
        "exact_recipe_rate": float(df["exact_recipe"].mean()) if "exact_recipe" in df else None,
        "metal_ok_rate": float(df["metal_ok"].mean()) if "metal_ok" in df else None,
        "linker_ok_rate": float(df["linker_ok"].mean()) if "linker_ok" in df else None,
        "topo_ok_rate": float(df["topo_ok"].mean()) if "topo_ok" in df else None,
        "copy_neighbour_rate": None,
    }
    if {"pred_mofid", "neigh_mofid"}.issubset(df.columns):
        out["copy_neighbour_rate"] = float(
            (df["pred_mofid"].astype(str) == df["neigh_mofid"].astype(str)).mean()
        )
    if train is not None and "pred_mofid" in df.columns and "mofid" in train.columns:
        out["novel_recipe_rate"] = float((~df["pred_mofid"].astype(str).isin(set(train["mofid"].astype(str)))).mean())
    out["baselines"] = majority_baselines(df, train)
    return out


def load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.is_file() else None


def control_block(bridge: Path) -> dict:
    """Shuffled-y* control for this bridge (shuffle_y_control.py): is Ab31's error change y*-steering or relaxation?"""
    c = load_json(bridge / "shuffle_y_control" / "shuffle_y_control.json")
    if not c:
        return {"present": False}
    conds = c.get("conditions") or {}
    true1 = conds.get("true_s1") or {}
    shuf = [v for v in conds.values() if v.get("kind") == "shuffle"]
    sh_m = [v["mean_delta_true"] for v in shuf if v.get("mean_delta_true") is not None]
    sh_slope = [(v.get("steering_toward_cond") or {}).get("slope") for v in shuf]
    sh_slope = [x for x in sh_slope if x is not None]
    cmpd = (c.get("comparison") or {}).get("shuffle_minus_true_delta") or {}
    return {
        "present": True,
        "verdict": c.get("verdict"),
        "n_denovo_rows": c.get("n_denovo_rows"),
        "true_mean_delta": true1.get("mean_delta_true"),
        "true_ci95": true1.get("ci95_delta_true"),
        "shuffled_mean_delta": (sum(sh_m) / len(sh_m)) if sh_m else None,
        "shuffle_minus_true": cmpd.get("mean"),
        "shuffle_minus_true_ci95": cmpd.get("ci95"),
        "slope_true": (true1.get("steering_toward_cond") or {}).get("slope"),
        "slope_shuffled": (sum(sh_slope) / len(sh_slope)) if sh_slope else None,
    }


def bridge_block(bridge: Path) -> dict:
    e2e = load_json(bridge / "e2e_summary.json") or {}
    ev = load_json(bridge / "eval_summary.json") or {}
    ev_sum = ev.get("summary", {})
    geom = ev_sum.get("geometry", {})
    prop = ev_sum.get("property", {})
    refine = load_json(bridge / "ab31_refine" / "results.json") or {}
    rs = refine.get("summary") or {}
    ee = e2e.get("e2e_eval") or {}
    sur = ee.get("surrogate") or {}
    pre, ref = ee.get("pre") or {}, ee.get("ref") or {}

    def pm(block, key="property"):
        p = block.get(key)
        return p if isinstance(p, dict) else {}

    return {
        "assembly": {
            "n_queries": e2e.get("total_queries"),
            "n_assembled_ok": e2e.get("n_assembled_ok"),
            "assembly_success_rate": e2e.get("assembly_success_rate"),
            "novel_recipe_rate": e2e.get("novel_recipe_rate"),
            "template_exact_rate": e2e.get("template_exact_rate"),
            "pormake_denovo_count": e2e.get("pormake_denovo_count"),
            "pormake_denovo_rate": e2e.get("pormake_denovo_rate"),
            "novel_recipe_denovo_rate": e2e.get("novel_recipe_denovo_rate"),
            "template_fallback_rate": e2e.get("template_fallback_rate"),
            "template_copy_rate": e2e.get("template_copy_rate", (ee.get("novelty") or {}).get("template_copy_rate")),
            "denovo_fail_reasons": e2e.get("denovo_fail_reasons"),
            "pormake_importable": (e2e.get("pormake_status") or {}).get("importable"),
            "pormake_blocker": (e2e.get("pormake_status") or {}).get("blocker"),
        },
        "refine": {
            "results_json_present": bool(refine),
            "n_ok": rs.get("n_ok"),
            "n_fail": rs.get("n_fail"),
            "ckpt": rs.get("ckpt"),
            "clash_relief": rs.get("clash_relief"),
            "n_relief_applied": rs.get("n_relief_applied"),
        },
        "geometry": {
            "n_refined_scored": geom.get("n_refined_scored"),
            "frac_ok": geom.get("frac_ok"),
            "mean_ref_min_dist": geom.get("mean_ref_min_dist"),
            "mean_chunk_rms": geom.get("mean_chunk_rms"),
            "pre_valid_cif_rate": pre.get("valid_cif_rate"),
            "ref_valid_cif_rate_raw": ref.get("valid_cif_rate_raw"),
            "ref_valid_cif_rate_after_relief": ref.get("valid_cif_rate_after_relief"),
            "ref_valid_cif_rate": ref.get("valid_cif_rate"),
            "ref_mean_min_dist_raw": ref.get("mean_min_dist_raw"),
            "ref_mean_min_dist": ref.get("mean_min_dist"),
        },
        "property": {
            "surrogate_kind": sur.get("kind"),
            "surrogate_oof_mae": sur.get("surrogate_oof_mae"),
            "surrogate_oof_pearson": sur.get("surrogate_oof_pearson"),
            "surrogate_val_mae": (sur.get("val_ensemble") or sur.get("val") or {}).get("mae"),
            "oof_leakage": sur.get("oof_leakage"),
            "template_label_error": ee.get("template_label_error"),
            "pre_oof": pm(pre),
            "ref_fold_matched": pm(ref),
            "ref_ensemble": pm(ref, "property_ensemble"),
            "refine_effect": ee.get("refine_effect"),
            "refine_effect_ensemble_ref": ee.get("refine_effect_ensemble_ref"),
            "baselines": ee.get("baselines"),
            "baseline_predict_train_mean_mae": ee.get("baseline_predict_train_mean_mae"),
        },
        "shuffled_y_control": control_block(bridge),
        "precheck": (e2e.get("candidate_selection") or {}).get("precheck"),
        "query_y_distribution": {k: prop.get(k) for k in ("query_y_mean", "query_y_std", "query_y_p50")},
        "eval_summary_present": bool(ev),
        "e2e_eval_present": bool(ee),
    }


def verdict(base: dict, fin: dict) -> dict:
    def delta(key: str, a: dict, b: dict):
        x, y = a.get(key), b.get(key)
        return None if x is None or y is None else float(y) - float(x)

    dc = delta("copy_neighbour_rate", base["recipe"], fin["recipe"])
    dl = delta("linker_ok_rate", base["recipe"], fin["recipe"])
    du = delta("unique_pred_rate", base["recipe"], fin["recipe"])
    fb = fin["recipe"].get("baselines") or {}
    beats = {
        c: (fin["recipe"].get(f"{c}_ok_rate") or 0.0) > (fb.get(c) or {}).get("majority_ok_rate", 1.0)
        for c in ("metal", "linker", "topo")
        if c in fb
    }
    fp = fin["property"]
    pre_mae = (fp.get("pre_oof") or {}).get("mae")
    mean_mae = fp.get("baseline_predict_train_mean_mae")
    rnd_mae = ((fp.get("baselines") or {}).get("random_train_cif_label") or {}).get("mae")
    return {
        "delta_copy_neighbour_rate": dc,
        "delta_linker_ok_rate": dl,
        "delta_unique_pred_rate": du,
        "copy_reduced": dc is not None and dc < -0.05,
        "linker_improved": dl is not None and dl > 0.0,
        "recipe_beats_majority": beats,
        "3d_surrogate_mae_beats_train_mean": None if pre_mae is None or mean_mae is None else pre_mae < mean_mae,
        "3d_surrogate_mae_beats_random_cif": None if pre_mae is None or rnd_mae is None else pre_mae < rnd_mae,
        "refine_moves_toward_y_star": None
        if not (fp.get("refine_effect") or {}).get("n_paired")
        else fp["refine_effect"]["mean_delta_mae"] < 0,
        # NOTE: the line above is the *net* change of |surrogate - y*| after Ab31; it is not evidence of steering.
        "ab31_role": "de novo geometric relaxation (NOT y* steering)",
        "shuffled_y_control_verdict": (fin.get("shuffled_y_control") or {}).get("verdict")
        if (fin.get("shuffled_y_control") or {}).get("present")
        else "not run for this bridge",
        "ab31_effect_attributable_to_y_star": None
        if not (fin.get("shuffled_y_control") or {}).get("present")
        else (fin["shuffled_y_control"].get("verdict") == "y*_steering_supported"),
    }


def _f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, (int,)):
        return str(x)
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def _control_md(c: dict) -> list[str]:
    if not c.get("present"):
        return [
            "**Shuffled-y\\* control:** not available for this bridge "
            "(`pragya/run_shuffle_control.sh --bridge DIR`). Until it is run, treat Ab31 as geometric relaxation only; "
            "no y\\*-steering claim is supported."
        ]
    ci = c.get("true_ci95") or [None, None]
    dci = c.get("shuffle_minus_true_ci95") or [None, None]
    return [
        f"**Shuffled-y\\* control (n={c.get('n_denovo_rows')} de novo structures): verdict `{c.get('verdict')}`.** "
        f"Ab31 changes the surrogate error |ŷ−y\\*| by {_f(c.get('true_mean_delta'))} "
        f"[{_f(ci[0])}, {_f(ci[1])}] with the true y\\* and by {_f(c.get('shuffled_mean_delta'))} with shuffled y\\*; "
        f"paired shuffled−true = {_f(c.get('shuffle_minus_true'))} [{_f(dci[0])}, {_f(dci[1])}] "
        f"(a CI containing 0 means true y\\* is not measurably better). Slope of the Ab31 move toward the "
        f"conditioning target: {_f(c.get('slope_true'), 3)} (true) vs {_f(c.get('slope_shuffled'), 3)} (shuffled). "
        "Scores are OOF-surrogate predictions (same model family as the reranker), not DFT/GCMC."
    ]


def write_md(path: Path, rep: dict) -> None:
    b, f, v = rep["baseline"], rep["final"], rep["verdict"]
    fb = f["recipe"].get("baselines") or {}
    L = [
        "# FINAL REPORT — ARC co2_wc e2e",
        "",
        "Baseline = Goal1 translator (`pred_translator_co2_wc.csv`). "
        "Final = Goal1 CFM start_mode=noise (`pred_cfm_noise_co2_wc.csv`) → assemble → Ab31 `co2_wc_mean_fd` refine.",
        "",
        "## How to read the two stages",
        "",
        "- **Ab30 = the property-conditioned inverse-design stage.** `Goal1LatentCFM` (classifier-free guided, "
        "`start_mode=noise`) maps the target y* to latent samples, `Goal2AR` decodes them to recipes "
        "`metal;;linkers;;topology`, and `recipe_prop_head` (trained on ARC train labels only) ranks the novel "
        "candidates by predicted closeness to y*. Everything that depends on the requested property happens here.",
        "- **Ab31 = de novo geometric relaxation, not y\\* steering.** It relaxes the PORMake-assembled de novo "
        "structure (and clash relief removes overlaps). The shuffled-y\\* control (`relaxation_not_steering` when "
        "that verdict holds) shows its error change does not depend on which y\\* it is given, so it must not be "
        "described as property-steered 3D generation.",
        "",
        *_control_md(f.get("shuffled_y_control") or {}),
        "",
        "## A. Recipe-level inverse design (Ab30: y* → metal;;linkers;;topo)",
        "",
        "| metric | baseline | final | majority-class | random-from-train-marginal |",
        "|---|---|---|---|---|",
    ]
    comp_of = {"metal_ok_rate": "metal", "linker_ok_rate": "linker", "topo_ok_rate": "topo", "exact_recipe_rate": "recipe"}
    for k in (
        "n_queries", "unique_preds", "unique_pred_rate", "exact_recipe_rate",
        "metal_ok_rate", "linker_ok_rate", "topo_ok_rate", "copy_neighbour_rate", "novel_recipe_rate",
    ):
        c = comp_of.get(k)
        mj = _f((fb.get(c) or {}).get("majority_ok_rate")) if c else ""
        rm = _f((fb.get(c) or {}).get("random_marginal_ok_rate")) if c else ""
        L.append(f"| {k} | {_f(b['recipe'].get(k))} | {_f(f['recipe'].get(k))} | {mj} | {rm} |")
    if fb:
        L.append("")
        L.append("Majority class = always predict the train mode (" + ", ".join(
            f"{c}: `{fb[c]['train_mode']}`" for c in fb) + ").")

    L += [
        "",
        "## B. 3D structures: assembly + Ab31 de novo geometric relaxation",
        "",
        "Seen recipes reuse the exact ARC train CIF; novel recipes are first screened by a deterministic PORMake "
        "buildability pre-check (library fragments / topology / CN / node RMSD, no build) and then built de novo "
        "from decomposed ARC building blocks (nearest-recipe template only if that fails). In the multi-sample "
        "pipeline Ab31 + clash relief are applied to the **de novo PORMake structures only** as a geometric "
        "relaxation; template fallbacks are passed through unrefined. Property accuracy comes from the recipe "
        "stage (Ab30 head ordering + surrogate rerank), not from Ab31.",
        "",
        "| metric | baseline | final |",
        "|---|---|---|",
    ]
    for sec in ("assembly", "refine", "geometry"):
        for k in f[sec]:
            if k in ("denovo_fail_reasons",):
                continue
            L.append(f"| {sec}.{k} | {_f(b[sec].get(k))} | {_f(f[sec].get(k))} |")
    bck, fck = b["refine"].get("ckpt"), f["refine"].get("ckpt")
    if bck and fck and bck != fck:
        L.append(
            f"\n**Caveat (baseline refine checkpoint):** the baseline bridge's Ab31 refine used `{bck}`, "
            f"the final bridge used `{fck}`. Refine-stage columns (refine.*, geometry.*, refined-CIF property rows) "
            "are therefore not like-for-like between baseline and final; Section A (recipe level) is unaffected."
        )
    if f["assembly"].get("denovo_fail_reasons"):
        L.append(f"\nDe novo failure reasons (unique recipes, final): `{json.dumps(f['assembly']['denovo_fail_reasons'])}`")
    if f["assembly"].get("pormake_blocker"):
        L.append(f"\n**PORMake blocker:** {f['assembly']['pormake_blocker']}")

    fp = f["property"]
    bl = fp.get("baselines") or {}
    L += [
        "",
        "## C. Property vs y* (final bridge; OOF surrogate)",
        "",
        f"Surrogate: `{fp.get('surrogate_kind')}` — OOF MAE {_f(fp.get('surrogate_oof_mae'))}, "
        f"OOF r {_f(fp.get('surrogate_oof_pearson'))}, val MAE {_f(fp.get('surrogate_val_mae'))}. "
        "Template CIFs are scored by the fold model that never saw them.",
        "",
        "| scorer / baseline | n | MAE | RMSE | Pearson r |",
        "|---|---|---|---|---|",
    ]

    def row(name, m):
        m = m or {}
        L.append(f"| {name} | {_f(m.get('n'))} | {_f(m.get('mae'))} | {_f(m.get('rmse'))} | {_f(m.get('pearson_r'))} |")

    row("template label (exact ARC y of template CIF)", fp.get("template_label_error"))
    row("pre CIF, strict OOF surrogate", fp.get("pre_oof"))
    row("refined CIF, fold-matched surrogate (leak-free)", fp.get("ref_fold_matched"))
    row("refined CIF, 5-fold ensemble", fp.get("ref_ensemble"))
    row("baseline: predict train mean", bl.get("predict_train_mean") or {"mae": fp.get("baseline_predict_train_mean_mae")})
    row("baseline: random train CIF (exact label)", bl.get("random_train_cif_label"))
    row("baseline: random train CIF (OOF surrogate)", bl.get("random_train_cif_surrogate_oof"))
    re_ = fp.get("refine_effect") or {}
    if re_.get("n_paired"):
        L += [
            "",
            f"Refine effect (fold-matched, n={re_['n_paired']}): mean Δ|err| = {_f(re_.get('mean_delta_mae'))} "
            f"(negative = closer to y* in surrogate space), improved {_f(re_.get('frac_improved'), 3)}, "
            f"worsened {_f(re_.get('frac_worsened'), 3)}, tied {_f(re_.get('frac_tied'), 3)}. "
            "This is the net effect of geometric relaxation; it is not evidence of y* steering (see the "
            "shuffled-y* control above).",
        ]
    lk = fp.get("oof_leakage") or {}
    if lk:
        L.append(
            f"\nOOF leakage check: {lk.get('n_scored_by_heldout_fold')} template rows scored by their held-out fold, "
            f"{lk.get('n_template_outside_surrogate_train')} outside the surrogate train set, n_leaky = {lk.get('n_leaky')}, "
            f"max |Δ| vs stored OOF = {_f(lk.get('max_abs_diff_vs_stored_oof'), 6)}."
        )
    L += ["", "## Verdict", ""]
    for k, val in v.items():
        L.append(f"- **{k}**: {val}")
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-bridge", type=Path, required=True)
    ap.add_argument("--final-bridge", type=Path, required=True)
    ap.add_argument("--baseline-pred", type=Path, required=True)
    ap.add_argument("--final-pred", type=Path, required=True)
    ap.add_argument("--labels-train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    train = None
    if args.labels_train.is_file():
        train = pd.read_csv(args.labels_train)
        if "ok" in train.columns:
            train = train[train["ok"] == 1]
    base = {"recipe": recipe_stats(args.baseline_pred, train), **bridge_block(args.baseline_bridge)}
    fin = {"recipe": recipe_stats(args.final_pred, train), **bridge_block(args.final_bridge)}
    rep = {
        "baseline_pred": str(args.baseline_pred),
        "final_pred": str(args.final_pred),
        "labels_train": str(args.labels_train),
        "baseline": base,
        "final": fin,
        "verdict": verdict(base, fin),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "FINAL_REPORT.json").write_text(json.dumps(rep, indent=2))
    write_md(args.out_dir / "FINAL_REPORT.md", rep)
    print(json.dumps(rep["verdict"], indent=2))
    print(f"wrote {args.out_dir / 'FINAL_REPORT.json'} and FINAL_REPORT.md")


if __name__ == "__main__":
    main()
