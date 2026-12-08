#!/usr/bin/env python3
"""Recipe-stage control restricted to the STRICTLY novel de novo rows of a bridge (read-only, CPU, seconds).

"Strictly novel" = the row's canonical recipe (linker order ignored) is NOT in any ARC recipe we can see
(train+val+test labels, every mofid_arc_*.csv, recipes parsed from the ARC zip names), i.e.
``in_full_arc_strict == False`` in ``full_arc_novelty_recipes.csv`` (written by check_full_arc_novelty.py).

Inputs (all already computed, nothing is rebuilt or re-scored; no model / checkpoint is read):
  <bridge>/full_arc_novelty_recipes.csv      canonical recipe -> in_full_arc_strict
  <bridge>/e2e_eval.csv                      query_id -> pred_mofid, pormake_denovo, y_star, pre_y_hat
  <bridge>/recipe_stage_control_queries.csv  per-query arm predictions (surrogate folds 3,4 on the pre-Ab31 CIF)
  train labels csv                           train-mean baseline value

Arms (same definitions as recipe_stage_control.py): A = selected de novo build; C_query = random built candidate of the
query's own pool; C_global = random built novel recipe from the global pool; train_mean = constant train mean.
C_* are averaged over seeds AS METRICS (per-seed columns ``C_query_s0..`` when present). Older control CSVs only hold
the seed-mean prediction; the script then falls back to it and flags ``approximate_seed_mean`` (|error| of a mean
prediction is a little lower than the mean of per-seed |errors|, so re-run recipe_stage_control.py for exact numbers).

Writes <bridge>/strict_novel_control.{md,json}. Also reports the complement (rows whose recipe already exists in ARC)
and all de novo rows for context. Scores are OOF-SURROGATE predictions, not DFT/GCMC.

  python eval_strict_novel_subset.py --bridge-dir results/assemble_bridge_co2_wc_ms3all_n64
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hiflow_mof.stage2_assembly.check_full_arc_novelty import canon, split_recipe  # noqa: E402
from hiflow_mof.stage2_assembly.recipe_stage_control import MIN_EFFECT, analyse  # noqa: E402

DEFAULT_TRAIN = Path("data/mofid_arc_co2_wc_train.csv")
COMPS = [("A", "C_global"), ("A", "C_query"), ("A", "train_mean"), ("C_query", "train_mean"), ("C_global", "train_mean")]


def _clean(o):
    """NaN/inf -> None so the JSON is strictly valid."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def seed_matrix(q: pd.DataFrame, name: str) -> tuple[np.ndarray, bool]:
    cols = sorted((c for c in q.columns if re.fullmatch(rf"{name}_s\d+", c)), key=lambda c: int(c.rsplit("_s", 1)[1]))
    if cols:
        return q[cols].to_numpy(dtype=float).T, True
    return q[[f"{name}_mean"]].to_numpy(dtype=float).T, False


def md_block(title: str, res: dict, note: str = "") -> list[str]:
    L = [f"## {title} (n={res['n_queries']} rows)", ""]
    if note:
        L += [note, ""]
    L += ["| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |", "|---|---|---|---|"]
    for k, a in res["arms"].items():
        def f(m):
            v, c = a[m], a[m + "_ci95"]
            return "n/a (constant prediction)" if not np.isfinite(v) else f"{v:.3f} [{c[0]:.3f}, {c[1]:.3f}]"
        L.append(f"| {k} | {f('mae')} | {f('rmse')} | {f('r')} |")
    L += ["", "| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |", "|---|---|---|---|---|"]
    for k, d in res["paired_differences"].items():
        def g(m):
            x = d[m]
            return "n/a" if not np.isfinite(x["diff_a_minus_b"]) else f"{x['diff_a_minus_b']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
        L.append(f"| {k} | {g('mae')} | {g('rmse')} | {g('r')} | {d['verdict_mae']} |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--labels-train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--expect-rows", type=int, default=0, help="warn if the strict-novel subset has a different row count")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    br = args.bridge_dir
    out_dir = args.out_dir or br
    for f in ("full_arc_novelty_recipes.csv", "e2e_eval.csv", "recipe_stage_control_queries.csv"):
        if not (br / f).is_file():
            raise SystemExit(f"FATAL: {br / f} missing (run pragya/run_reviewer_checks.sh first)")

    nov = pd.read_csv(br / "full_arc_novelty_recipes.csv")
    in_arc = {str(r): bool(v) for r, v in zip(nov["recipe_canonical"], nov["in_full_arc_strict"])}
    e = pd.read_csv(br / "e2e_eval.csv")
    e["query_id"] = e["query_id"].astype(str)
    e = e[e["pormake_denovo"].astype(bool)].copy()
    e["canonical"] = [
        ";;".join(canon(r)) if (r := split_recipe(m)) else "" for m in e["pred_mofid"].astype(str)
    ]
    unk = ~e["canonical"].isin(in_arc)
    if unk.any():
        raise SystemExit(f"FATAL: {int(unk.sum())} de novo rows have a recipe missing from full_arc_novelty_recipes.csv (stale file?)")
    e["strict_novel"] = ~e["canonical"].map(in_arc).astype(bool)

    q = pd.read_csv(br / "recipe_stage_control_queries.csv")
    q["query_id"] = q["query_id"].astype(str)
    m = q.merge(e[["query_id", "canonical", "strict_novel", "pre_y_hat", "y_star"]], on="query_id", how="inner", suffixes=("", "_e2e"))
    if len(m) != len(q):
        print(f"WARN: {len(q) - len(m)} control rows have no de novo e2e row", file=sys.stderr)
    xcheck_a = float(np.nanmax(np.abs(m["A"].to_numpy() - m["pre_y_hat"].to_numpy())))
    xcheck_y = float(np.nanmax(np.abs(m["y_star"].to_numpy() - m["y_star_e2e"].to_numpy())))

    if not args.labels_train.is_file():
        raise SystemExit(f"FATAL: train labels not found: {args.labels_train} (--labels-train)")
    ytr = pd.to_numeric(pd.read_csv(args.labels_train, usecols=["y"])["y"], errors="coerce").dropna().to_numpy()
    train_mean = float(ytr.mean())

    Yq, exact_q = seed_matrix(m, "C_query")
    Yg, exact_g = seed_matrix(m, "C_global")
    exact = bool(exact_q and exact_g)
    y = m["y_star"].to_numpy(dtype=float)
    arms_all = {
        "A": m["A"].to_numpy(dtype=float)[None, :],
        "C_query": Yq,
        "C_global": Yg,
        "train_mean": np.full((1, len(m)), train_mean),
    }
    sn = m["strict_novel"].to_numpy(dtype=bool)

    def run(mask: np.ndarray, seed: int) -> dict:
        r = analyse({k: v[:, mask] for k, v in arms_all.items()}, y[mask], args.boot, seed, COMPS)
        r["n_distinct_canonical_recipes"] = int(m.loc[mask, "canonical"].nunique())
        return r

    strict = run(sn, args.seed)
    comp = run(~sn, args.seed + 1) if (~sn).sum() >= 20 else None
    allr = run(np.ones(len(m), bool), args.seed + 2)
    if args.expect_rows and int(sn.sum()) != args.expect_rows:
        print(f"WARN: strict-novel rows = {int(sn.sum())}, expected {args.expect_rows}", file=sys.stderr)

    d = strict["paired_differences"]
    res = {
        "bridge": str(br),
        "definition": "strictly novel = canonical recipe (linker order ignored) not in train+val+test+all mofid_arc_*.csv+ARC-zip-name recipes (in_full_arc_strict == False)",
        "n_strict_novel_rows": int(sn.sum()),
        "n_strict_novel_distinct_canonical_recipes": strict["n_distinct_canonical_recipes"],
        "n_denovo_rows_total": int(len(m)),
        "train_mean_y": train_mean,
        "eval_folds": [3, 4],
        "exact_seed_averaging": exact,
        "approximate_seed_mean": (not exact),
        "min_effect_mae": MIN_EFFECT,
        "checks": {"A_vs_e2e_eval_pre_y_hat_max_abs_diff": xcheck_a, "y_star_max_abs_diff": xcheck_y},
        "strict_novel": strict,
        "not_strict_novel_context": comp,
        "all_denovo_context": allr,
        "headline": {
            "A_minus_C_global": d["A_minus_C_global"]["verdict_mae"],
            "A_minus_C_query": d["A_minus_C_query"]["verdict_mae"],
            "A_minus_train_mean": d["A_minus_train_mean"]["verdict_mae"],
            "C_query_minus_train_mean": d["C_query_minus_train_mean"]["verdict_mae"],
        },
        "caveats": [
            "OOF-surrogate predictions on PORMake CIFs (not DFT/GCMC, not validated on PORMake structures)",
            "A is selected with surrogate folds [0,1,2]; evaluation folds [3,4] are disjoint but the same model family",
            "pool = recipes PORMake built (nearly all buildable candidates); recipe_prop_head ordering is not isolated here",
            "novelty is relative to ARC-MOF only (DB0 naming parsed; other families unparsed)",
        ]
        + ([] if exact else ["APPROXIMATE: C_* use the seed-mean prediction (per-seed columns absent); re-run recipe_stage_control.py"]),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "strict_novel_control.json").write_text(json.dumps(_clean(res), indent=2))

    md = [
        f"# Strictly novel subset: `{br.name}`",
        "",
        f"**{int(sn.sum())} de novo rows / {strict['n_distinct_canonical_recipes']} distinct canonical recipes** not found anywhere in ARC "
        f"(of {len(m)} de novo rows). Surrogate folds [3,4], pre-Ab31 PORMake CIFs, vs y*. "
        f"Train-mean baseline value = {train_mean:.3f} mmol/g.",
        f"Cross-checks: A vs e2e_eval `pre_y_hat` max |diff| = {xcheck_a:.1e}; y* max |diff| = {xcheck_y:.1e}.",
        "" if exact else "> **APPROXIMATE**: per-seed columns absent, C_* use the seed-mean prediction (slightly optimistic). Re-run `recipe_stage_control.py` for exact numbers.",
        "",
        *md_block("Strictly novel rows", strict),
        *(md_block("Context: rows whose recipe already exists in ARC", comp) if comp else []),
        *md_block("Context: all de novo rows", allr),
        "Caveats: " + "; ".join(res["caveats"]) + ".",
    ]
    (out_dir / "strict_novel_control.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out_dir}/strict_novel_control.md|.json")


if __name__ == "__main__":
    main()
