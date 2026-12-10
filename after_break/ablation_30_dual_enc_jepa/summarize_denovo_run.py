#!/usr/bin/env python3
"""One-page summary of a multi-sample de novo run (generate -> assemble -> Ab31 on de novo -> e2e eval).

Reads <bridge>/e2e_summary.json (+ e2e_eval.json / e2e_eval.csv) and optional generation stats, and optionally
a reference bridge (e.g. the v2 single-sample run) for a side-by-side.

  python summarize_denovo_run.py --bridge-dir results/assemble_bridge_co2_wc_msq500 \
      --gen-stats results/pred_cfm_noise_co2_wc_msq500_gen_stats.json \
      --ref-bridge results/assemble_bridge_co2_wc_final_v2 --out-dir results/msq500_summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_final_report import _control_md, control_block  # noqa: E402


def _j(p: Path) -> dict:
    return json.loads(p.read_text()) if p.is_file() else {}


def block(bridge: Path) -> dict:
    es = _j(bridge / "e2e_summary.json")
    ev = _j(bridge / "e2e_eval.json") or es.get("e2e_eval", {})
    csv = bridge / "e2e_eval.csv"
    df = pd.read_csv(csv) if csv.is_file() else pd.DataFrame()
    sel = es.get("candidate_selection") or {}
    ref, pre = ev.get("ref", {}), ev.get("pre", {})
    out = {
        "n_queries": ev.get("n_queries") or es.get("total_queries"),
        "frac_queries_ge1_novel_candidate": sel.get("frac_queries_ge1_novel_candidate"),
        "frac_queries_ge1_denovo_built": sel.get("frac_queries_ge1_denovo_built"),
        "pormake_denovo_rate": (ev.get("novelty") or {}).get("pormake_denovo_rate", es.get("pormake_denovo_rate")),
        "novel_recipe_rate_selected": (ev.get("novelty") or {}).get("novel_recipe_rate"),
        "template_fallback_rate": es.get("template_fallback_rate"),
        "template_copy_rate": (ev.get("novelty") or {}).get("template_copy_rate", es.get("template_copy_rate")),
        "mean_denovo_built_per_query": sel.get("mean_denovo_built_per_query"),
        "mean_novel_candidates_per_query": sel.get("mean_novel_candidates_per_query"),
        "mean_denovo_attempted_per_query": sel.get("mean_denovo_attempted_per_query"),
        "frac_QUERIES_with_denovo_built_given_novel (query-level)": sel.get("frac_built_given_novel"),
        "frac_queries_ge1_buildable_novel (after pre-check)": sel.get("frac_queries_ge1_buildable_novel"),
        "mean_buildable_novel_candidates_per_query": sel.get("mean_buildable_novel_candidates_per_query"),
        "frac_QUERIES_with_denovo_built_given_buildable (query-level, NOT recipe-level)": sel.get("frac_built_given_buildable"),
        "precheck: recipes checked / passed": (
            f"{(sel.get('precheck') or {}).get('n_recipes_checked')} / {(sel.get('precheck') or {}).get('n_pass')}"
            if (sel.get("precheck") or {}).get("applied")
            else ((sel.get("precheck") or {}).get("error") or None)
        ),
        "precheck: rejected by reason": (sel.get("precheck") or {}).get("fail_reasons"),
        "max_attempts / max_per_query / denovo_max_rmsd": (
            f"{sel.get('max_attempts')} / {sel.get('max_per_query')} / {sel.get('denovo_max_rmsd')}" if sel else None
        ),
        "denovo_failures (all rounds)": sel.get("denovo_failures"),
        "rerank_mean_abs_err_first_built(rerank models)": sel.get("rerank_mean_abs_err_first_built"),
        "rerank_mean_abs_err_selected(rerank models)": sel.get("rerank_mean_abs_err_selected"),
        "valid_cif_rate_pre": pre.get("valid_cif_rate"),
        "valid_cif_rate_ref_raw_all": ref.get("valid_cif_rate_raw"),
        "valid_cif_rate_ref_after_relief_all": ref.get("valid_cif_rate"),
        "n_refined_by_ab31": ref.get("n_refined_by_ab31"),
        "valid_cif_rate_ab31_rows_raw": ref.get("valid_cif_rate_refined_rows_raw"),
        "valid_cif_rate_ab31_rows_after_relief": ref.get("valid_cif_rate_refined_rows"),
        "refined_cif_source": ref.get("refined_cif_source"),
        "refined_cif_source_counts": ref.get("refined_cif_source_counts"),
        "pre_mae_all": (pre.get("property") or {}).get("mae") if isinstance(pre.get("property"), dict) else None,
        "pre_pearson_all": (pre.get("property") or {}).get("pearson_r") if isinstance(pre.get("property"), dict) else None,
        "train_mean_baseline_mae": ev.get("baseline_predict_train_mean_mae"),
        "refine_effect_refined_rows_only": ev.get("refine_effect_refined_rows_only"),
        "relief_effect": ev.get("relief_effect"),
        "surrogate_eval_models": (ev.get("surrogate") or {}).get("eval_models"),
    }
    if not df.empty and "pormake_denovo" in df.columns:
        d = df[df["pormake_denovo"].astype(bool)]
        for nm, col in (("pre", "pre_abs_err"), ("ref", "ref_abs_err")):
            v = _abs_err(d, col)
            out[f"denovo_rows_{nm}_mae"] = float(v.mean()) if v.notna().any() else None
        out["denovo_rows_n"] = int(len(d))
        y = pd.to_numeric(d["y_star"], errors="coerce")
        yh = pd.to_numeric(d["pre_y_hat"], errors="coerce")
        m = y.notna() & yh.notna()
        out["denovo_rows_pre_pearson"] = float(np.corrcoef(y[m], yh[m])[0, 1]) if m.sum() > 2 else None
    return out


def _abs_err(d: pd.DataFrame, col: str) -> pd.Series:
    """|err| column of e2e_eval.csv, recomputed from y_hat / y_star when the column is absent."""
    if col in d.columns:
        return pd.to_numeric(d[col], errors="coerce")
    yh = pd.to_numeric(d.get(col.replace("_abs_err", "_y_hat")), errors="coerce")
    return (yh - pd.to_numeric(d["y_star"], errors="coerce")).abs()


def _canon_str(r: str) -> str:
    """metal;;linkers;;topo with the linker parts sorted (order-insensitive recipe key)."""
    p = r.split(";;")
    return r if len(p) != 3 else ";;".join([p[0], "|".join(sorted(x for x in p[1].split("|") if x)), p[2]])


def _pct(x, d=1):
    return "—" if x is None else f"{100 * float(x):.{d}f}%"


def _ratio(a, b):
    return "—" if a is None or not b else f"{int(a)}/{int(b)} = {100 * a / b:.1f}%"


def headline(bridge: Path) -> list[tuple[str, str, str]]:
    """Separated headline metrics (metric, value, definition): query-level vs recipe-level vs validity vs baselines.
    Counts come from the CSV/JSON of the run, never from a rate multiplied back."""
    es = _j(bridge / "e2e_summary.json")
    ev = _j(bridge / "e2e_eval.json") or es.get("e2e_eval", {})
    sel = es.get("candidate_selection") or {}
    ref, pre, nov = ev.get("ref", {}), ev.get("pre", {}), ev.get("novelty", {})
    base = ev.get("baselines", {})
    csv = bridge / "e2e_eval.csv"
    df = pd.read_csv(csv) if csv.is_file() else pd.DataFrame()
    nq = ev.get("n_queries") or es.get("total_queries")
    rows: list[tuple[str, str, str]] = []

    n_dn = n_distinct_raw = n_distinct_can = None
    if not df.empty and "pormake_denovo" in df.columns:
        d = df[df["pormake_denovo"].astype(bool)]
        n_dn = int(len(d))
        raw = d["pred_mofid"].astype(str)
        n_distinct_raw = int(raw.nunique())
        n_distinct_can = int(raw.map(_canon_str).nunique())
    elif nov.get("pormake_denovo_rate") is not None and nq:
        n_dn = int(round(nov["pormake_denovo_rate"] * nq))
    rows.append(("Query-level de novo rate", _ratio(n_dn, nq),
                 "queries whose SELECTED structure is a PORMake de novo build (several queries can share one recipe)"))
    if nov.get("template_copy_rate") is not None and nq:
        rows.append(("Query-level template-copy rate", _pct(nov["template_copy_rate"]),
                     "queries answered with a verbatim ARC train CIF (exact recipe or nearest-recipe fallback)"))
    rows.append(("Distinct de novo recipes", f"raw {n_distinct_raw}, canonical {n_distinct_can}" if n_distinct_raw is not None else "—",
                 "distinct recipes behind the de novo rows (<= rows; canonical = linker order ignored)"))
    pc = sel.get("precheck") or {}
    if pc.get("applied"):
        rows.append(("Pre-check pass (recipe-level)", _ratio(pc.get("n_pass"), pc.get("n_recipes_checked")),
                     "distinct novel candidate recipes PORMake can deterministically build (before any build)"))
    df_ = sel.get("denovo_failures") or {}
    if df_.get("n_attempted"):
        ok_n = int(df_["n_attempted"]) - int(df_.get("n_failed", 0))
        rows.append(("Recipe-level build success", _ratio(ok_n, df_["n_attempted"]),
                     f"distinct recipes attempted by the real builder that built (failures: {json.dumps(df_.get('fail_reasons'))}); "
                     "NOT the query-level fraction"))
    if sel.get("frac_built_given_buildable") is not None:
        rows.append(("Query-level: >=1 built given >=1 buildable", _pct(sel["frac_built_given_buildable"], 2),
                     "per-query fraction (a different denominator from recipe-level build success)"))
    if ref.get("valid_cif_rate_refined_rows_raw") is not None:
        rows.append(("Validity, Ab31 rows, PRE clash relief", _pct(ref["valid_cif_rate_refined_rows_raw"]),
                     "min_dist >= floor and bonded fraction > 0.5 on the raw Ab31 output"))
        rows.append(("Validity, Ab31 rows, POST clash relief", _pct(ref.get("valid_cif_rate_refined_rows")),
                     f"100% is BY CONSTRUCTION (relief pushes atoms to the {ev.get('min_dist_floor', 0.6)} A floor); "
                     "not a chemical / stability check"))
    if pre.get("valid_cif_rate") is not None:
        rows.append(("Overall valid-CIF rate (all queries)", _pct(pre.get("valid_cif_rate")),
                     f"{pre.get('n_cif')} of {nq} queries have a CIF; the rest got no structure"))
    for key, lab in (("predict_train_mean", "Baseline: predict train mean"),
                     ("random_train_cif_label", "Baseline: random train CIF (label)"),
                     ("random_train_cif_surrogate_oof", "Baseline: random train CIF (surrogate OOF)")):
        b = base.get(key)
        if b and b.get("mae") is not None:
            rows.append((lab, f"MAE {b['mae']:.3f}", "exact value from the run (3 decimals); lower is better"))
    if not df.empty and "pormake_denovo" in df.columns:
        d = df[df["pormake_denovo"].astype(bool)]
        pm = _abs_err(d, "pre_abs_err").mean()
        rm = _abs_err(d, "ref_abs_err").mean()
        rows.append(("De novo rows: surrogate MAE pre / post Ab31", f"{pm:.3f} / {rm:.3f} (n={len(d)})",
                     "OOF-surrogate error vs y* (not DFT/GCMC); pre->post is relaxation/regression-to-mean unless the "
                     "shuffled-y* control says otherwise"))
    nv = _j(bridge / "full_arc_novelty.json")
    if nv:
        for k, lab in (("novel_vs_train_40k", "Novel vs 40k train (exact)"), ("novel_vs_full_arc", "Novel vs full ARC (exact)"),
                       ("novel_vs_full_arc_strict", "Novel vs full ARC (strict, linker order ignored)")):
            c = nv.get(k) or {}
            rows.append((lab, f"{c.get('n')}/{nv.get('distinct_denovo_recipes')} = {_pct(c.get('frac_of_distinct'))} of distinct recipes "
                              f"({_pct(c.get('frac_of_denovo_rows'))} of de novo rows)",
                         "recipe-level novelty; see full_arc_novelty.md"))
    rc = _j(bridge / "recipe_stage_control.json")
    if rc:
        a = (rc.get("all_queries") or {}).get("arms", {})
        txt = "; ".join(f"{k} MAE {a[k]['mae']:.3f}" for k in ("A", "A0", "B", "C_query", "C_global", "D") if k in a)
        rows.append(("Recipe-stage control (eval folds)", txt, "A=selected, A0=head only, B=no head, C=random, D=random+rerank; see recipe_stage_control.md"))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--gen-stats", type=Path, default=None)
    ap.add_argument("--ref-bridge", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()

    new = block(args.bridge_dir)
    ref = block(args.ref_bridge) if args.ref_bridge else None
    gen = _j(args.gen_stats) if args.gen_stats else {}
    ctrl = control_block(args.bridge_dir)
    hl = headline(args.bridge_dir)
    rep = {"bridge": str(args.bridge_dir), "generation": gen, "headline": [{"metric": a, "value": b, "definition": c} for a, b, c in hl],
           "new": new, "reference": ref, "shuffled_y_control": ctrl}

    def f(x):
        if x is None:
            return "—"
        if isinstance(x, (dict, list)):
            return json.dumps(x)
        if isinstance(x, (int, np.integer)):
            return str(x)
        try:
            return f"{float(x):.4f}"
        except Exception:
            return str(x)

    L = [
        f"# De novo run summary: `{args.bridge_dir.name}`",
        "",
        "**Stages.** *Ab30* (`Goal1LatentCFM` + `recipe_prop_head` + `Goal2AR`) is the property-conditioned "
        "inverse-design stage: it turns the target y* into ranked novel recipes. *Ab31* is **de novo geometric "
        "relaxation** of the PORMake-built structures (+ clash relief), **not y\\* steering**: the shuffled-y\\* "
        "control (`relaxation_not_steering`) shows its error change is independent of the y\\* it is given.",
        "",
        *_control_md(ctrl),
        "",
    ]
    if gen:
        L += [
            f"Generation: n_samples={gen.get('n_samples')}, cfg_scale={gen.get('cfg_scale')}, T={gen.get('temperature')}, "
            f"prefer_novel={gen.get('prefer_novel')}, recipe head={gen.get('recipe_prop_head')}; "
            f"queries with >=1 valid recipe {f(gen.get('frac_queries_ge1_valid_recipe'))}, "
            f">=1 novel recipe {f(gen.get('frac_queries_ge1_novel_recipe'))} "
            f"(strict, linker-order-insensitive: {f(gen.get('frac_queries_ge1_novel_strict'))}), "
            f"selected novel {f(gen.get('frac_selected_novel'))}",
            f"  unique cands/query {f(gen.get('mean_unique_cands'))}, novel cands/query {f(gen.get('mean_novel_cands'))}, "
            f"valid-sample fraction {f(gen.get('mean_valid_sample_frac'))}, mean |z| {f(gen.get('mean_z_norm'))} "
            f"(noise-prior ref {f(gen.get('z_norm_ref_noise_prior'))})",
            f"  generation: device={gen.get('device')}, shards={gen.get('num_shards')}, seed={gen.get('seed')}",
            f"  head |y_hat - y*| of top-1 novel {f(gen.get('head_top1_novel_abs_err'))} vs mean over novel "
            f"{f(gen.get('head_mean_novel_abs_err'))}",
            "",
        ]
    L += ["## Headline metrics (separate denominators)", "", "| metric | value | definition |", "|---|---|---|"]
    L += [f"| {a} | {b} | {c} |" for a, b, c in hl]
    L += ["", "## Full metric dump", "", "| metric | this run | reference |", "|---|---|---|"]
    for k, v in new.items():
        L.append(f"| {k} | {f(v)} | {f((ref or {}).get(k)) if ref else ''} |")
    L += [
        "",
        "Notes: with --rerank-surrogate the de novo structure is chosen with fold models --rerank-models and the "
        "property error above is scored with the other folds (--eval-models), so it is not the selecting model's own "
        "error; both are the same OOF-surrogate family, not DFT/GCMC. Ab31 (geometric relaxation) ran only on de novo "
        "rows; template_unrefined rows are the assembled template. Candidates are screened by a deterministic "
        "PORMake buildability pre-check BEFORE the --max-attempts trim, so attempts go to buildable recipes; "
        "'novel candidates' counts recipes before the screen, 'buildable' after it. Property accuracy comes from the "
        "Ab30 recipe stage (head ordering + surrogate rerank, which is selection-biased by construction), not from Ab31.",
    ]
    out = args.out_dir or args.bridge_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "denovo_run_summary.json").write_text(json.dumps(rep, indent=2))
    (out / "denovo_run_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
