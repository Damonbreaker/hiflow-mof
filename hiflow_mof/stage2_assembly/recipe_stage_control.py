#!/usr/bin/env python3
"""Recipe-stage control: does the Ab30 recipe stage steer co2_wc above RANDOM buildable novel recipes?

All arms pick a PORMake-built, novel recipe for each query and are scored the same way: the surrogate fold models
held out from reranking (--eval-models, default 3,4; reranking used 0,1,2) on the *pre-Ab31* (PORMake +
clash-relief) CIF, against y*. Ab31 is excluded on purpose - this isolates the recipe stage.

  A        selected de novo build of the run (head-ordered candidates + surrogate rerank over its built list)
           = e2e_eval.csv ``pre_y_hat`` (recomputed here as a cross-check)
  A0       head-ordered only: the built candidate with the best (lowest) cand_rank, no surrogate rerank
  B        no recipe_prop_head: first built candidate in sample-vote order (votes desc, seeded random tie-break)
  C_query  random built candidate of the query's own candidate pool (mean over --seeds seeds)
  C_global random built novel recipe from the GLOBAL pool of all built recipes, ignoring the query (--seeds seeds)
  D        random k built candidates of the query's pool (k = the run's n_denovo_built), best by the rerank models
           (surrogate rerank WITHOUT head ordering; --seeds seeds) -> A vs D isolates the head from the rerank

Pool of a query = its is_novel candidates that passed the PORMake pre-check AND have a built, valid CIF (scored).
Metrics vs y*: MAE, RMSE, Pearson r; 95% CIs from a query bootstrap shared by all arms (paired differences).
Only queries where A has a score are used, so every arm covers the same queries; the "pool>=2" subset is the only
place where head ordering CAN matter (with a single buildable candidate all arms coincide).

Caveats the output repeats: scores are OOF-surrogate predictions (not DFT/GCMC; not validated on PORMake
structures); the pool is whatever PORMake actually built during the run (best-first, so its tail is thinner than the
generated tail); A is selection-biased by its own rerank (different folds than the evaluation).

  python recipe_stage_control.py --bridge-dir results/assemble_bridge_co2_wc_ms3all_n64 \
      --candidates results/pred_cfm_noise_co2_wc_ms3all_n64_candidates.csv --eval-prop <surrogate.joblib>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MIN_EFFECT = 0.01  # MAE units (mmol/g): smaller differences are called negligible even if the CI excludes 0
sys.path.insert(0, str(HERE))


def _idx_list(s: str) -> list[int]:
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def resolve_cif(out: str) -> str:
    """denovo_results_all.jsonl stores the raw build path; the run scores/uses the clash-relieved file when it exists."""
    rel = out.replace("__denovo.cif", "__denovo_relieved.cif")
    return rel if rel != out and Path(rel).is_file() else out


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    ok = den > 1e-9  # constant predictions (e.g. a train-mean baseline) have no defined r
    return np.where(ok, (a * b).sum(1) / np.where(ok, den, 1.0), np.nan)


def metrics_boot(Y: np.ndarray, y: np.ndarray, idx: np.ndarray, chunk: int = 250) -> dict[str, np.ndarray]:
    """Y: (S, n) arm predictions (S random seeds, 1 if deterministic); idx: (B, n) bootstrap indices.
    Returns per-bootstrap MAE / RMSE / r averaged over the S seeds."""
    B = idx.shape[0]
    out = {k: np.zeros(B) for k in ("mae", "rmse", "r")}
    for s0 in range(0, B, chunk):
        ii = idx[s0 : s0 + chunk]
        yy = y[ii]
        acc = {k: 0.0 for k in out}
        for s in range(Y.shape[0]):
            yh = Y[s][ii]
            e = yh - yy
            acc["mae"] = acc["mae"] + np.abs(e).mean(1)
            acc["rmse"] = acc["rmse"] + np.sqrt((e * e).mean(1))
            acc["r"] = acc["r"] + _corr_rows(yh, yy)
        for k in out:
            out[k][s0 : s0 + chunk] = acc[k] / Y.shape[0]
    return out


def ci(v: np.ndarray) -> list[float]:
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


def analyse(arms: dict[str, np.ndarray], y: np.ndarray, n_boot: int, seed: int, comparisons: list[tuple[str, str]]) -> dict:
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    ident = np.arange(n)[None, :]
    res: dict = {"n_queries": int(n), "arms": {}, "paired_differences": {}}
    boots, points = {}, {}
    for name, Y in arms.items():
        boots[name] = metrics_boot(Y, y, idx)
        points[name] = metrics_boot(Y, y, ident)
        per_seed = [metrics_boot(Y[s : s + 1], y, ident)["mae"][0] for s in range(Y.shape[0])] if Y.shape[0] > 1 else None
        res["arms"][name] = {
            **{k: float(points[name][k][0]) for k in ("mae", "rmse", "r")},
            **{f"{k}_ci95": ci(boots[name][k]) for k in ("mae", "rmse", "r")},
            "n_seeds": int(Y.shape[0]),
            **({"mae_per_seed": [float(x) for x in per_seed]} if per_seed else {}),
        }
    for a, b in comparisons:
        if a not in arms or b not in arms:
            continue
        d = {}
        for k in ("mae", "rmse", "r"):
            diff_b = boots[a][k] - boots[b][k]
            d[k] = {"diff_a_minus_b": float(points[a][k][0] - points[b][k][0]), "ci95": ci(diff_b)}
        lo, hi = d["mae"]["ci95"]
        pt = d["mae"]["diff_a_minus_b"]
        if hi < 0 or lo > 0:
            who = a if hi < 0 else b
            d["verdict_mae"] = (
                f"{who} better (lower MAE; CI excludes 0)"
                if abs(pt) >= MIN_EFFECT
                else f"negligible: CI excludes 0 but |dMAE|={abs(pt):.3f} < {MIN_EFFECT} (practically no difference)"
            )
        else:
            d["verdict_mae"] = "no detectable difference (CI includes 0)"
        res["paired_differences"][f"{a}_minus_{b}"] = d
    return res


def md_table(title: str, res: dict) -> list[str]:
    L = [f"### {title} (n={res['n_queries']} queries)", "", "| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |", "|---|---|---|---|"]
    for k, a in res["arms"].items():
        f = lambda m: f"{a[m]:.3f} [{a[m + '_ci95'][0]:.3f}, {a[m + '_ci95'][1]:.3f}]"  # noqa: E731
        L.append(f"| {k} | {f('mae')} | {f('rmse')} | {f('r')} |")
    L += ["", "| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |", "|---|---|---|---|---|"]
    for k, d in res["paired_differences"].items():
        g = lambda m: f"{d[m]['diff_a_minus_b']:+.3f} [{d[m]['ci95'][0]:+.3f}, {d[m]['ci95'][1]:+.3f}]"  # noqa: E731
        L.append(f"| {k} | {g('mae')} | {g('rmse')} | {g('r')} | {d['verdict_mae']} |")
    return L + [""]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--candidates", type=Path, required=True, help="pred_*_candidates.csv of the run")
    ap.add_argument("--eval-prop", type=Path, required=True, help="OOF surrogate .joblib")
    ap.add_argument("--eval-models", default="3,4")
    ap.add_argument("--rerank-models", default="0,1,2")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-dist-floor", type=float, default=0.6)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--limit-queries", type=int, default=0, help="debug: first N de novo queries")
    args = ap.parse_args()
    br = args.bridge_dir
    out_dir = args.out_dir or br
    out_dir.mkdir(parents=True, exist_ok=True)
    ev_m, rr_m = _idx_list(args.eval_models), _idx_list(args.rerank_models)
    if set(ev_m) & set(rr_m):
        raise SystemExit(f"FATAL: eval folds {ev_m} overlap rerank folds {rr_m} (would leak the selector into the evaluation)")

    import joblib

    from eval_e2e_cifs import Surrogate, score_paths

    sur = Surrogate(joblib.load(args.eval_prop))
    if any(i < 0 or i >= len(sur.models) for i in ev_m + rr_m):
        raise SystemExit(f"FATAL: fold index out of range for {len(sur.models)} models")
    fv = sur.feat_version

    # ---- A rows (the run's selected de novo builds) ----
    e = pd.read_csv(br / "e2e_eval.csv")
    e["query_id"] = e["query_id"].astype(str)
    A = e[e["pormake_denovo"].astype(bool)].copy()
    if args.limit_queries:
        A = A.head(args.limit_queries)
    n_dn_rows = len(A)
    log = pd.read_csv(br / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    nb = dict(zip(log["query_id"], pd.to_numeric(log.get("n_denovo_built", 1), errors="coerce").fillna(1).astype(int)))

    # ---- built recipes + paths ----
    dn_all = br / "pormake_denovo" / "denovo_results_all.jsonl"
    if not dn_all.is_file():
        raise SystemExit(f"FATAL: {dn_all} missing")
    built = {}
    for line in dn_all.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("ok") and r.get("out"):
                built[str(r["recipe"])] = resolve_cif(str(r["out"]))
    pc_path = br / "pormake_denovo" / "precheck_results.jsonl"
    pc_ok: set[str] | None = None
    if pc_path.is_file():
        pc_ok = {json.loads(l)["recipe"] for l in pc_path.read_text().splitlines() if l.strip() and json.loads(l).get("ok")}
    pc_note = "pre-check file used" if pc_ok is not None else "no precheck_results.jsonl: buildable == built"
    paths = {r: p for r, p in built.items() if Path(p).is_file() and (pc_ok is None or r in pc_ok)}
    print(f"built recipes {len(built)}, with CIF on disk & pre-check ok {len(paths)}; scoring ...", flush=True)
    sc = score_paths(list(paths.values()), args.min_dist_floor, fv, args.workers)
    yh_eval, yh_rr = {}, {}
    ok_rec = [r for r, p in paths.items() if sc.get(p, {}).get("valid") and sc[p].get("feat") is not None]
    if not ok_rec:
        raise SystemExit("FATAL: no valid built CIF could be scored")
    X = np.stack([np.asarray(sc[paths[r]]["feat"], dtype=np.float32) for r in ok_rec])
    pe = np.mean([sur.models[i].predict(X) for i in ev_m], axis=0)
    pr = np.mean([sur.models[i].predict(X) for i in rr_m], axis=0)
    for r, a, b in zip(ok_rec, pe, pr):
        yh_eval[r], yh_rr[r] = float(a), float(b)
    print(f"scored {len(ok_rec)} valid built recipes (eval folds {ev_m}, rerank folds {rr_m})", flush=True)

    # ---- candidate pools ----
    cd = pd.read_csv(args.candidates)
    cd["query_id"] = cd["query_id"].astype(str)
    cd = cd[cd["is_novel"].astype(int) == 1]
    cd = cd[cd["pred_mofid"].astype(str).isin(yh_eval)]
    pool_by_q = {q: g.sort_values("cand_rank")[["pred_mofid", "cand_rank", "votes"]].drop_duplicates("pred_mofid") for q, g in cd.groupby("query_id")}

    rows, y_l, qids = [], [], []
    for _, r in A.iterrows():
        q = str(r["query_id"])
        pool = pool_by_q.get(q)
        a_val = float(r["pre_y_hat"]) if pd.notna(r.get("pre_y_hat")) else float("nan")
        if pool is None or not len(pool) or not np.isfinite(a_val) or not np.isfinite(float(r["y_star"])):
            continue
        rows.append((q, str(r["pred_mofid"]), a_val, float(r["y_star"]), pool))
    if not rows:
        raise SystemExit("FATAL: no queries with a scored pool")
    n = len(rows)
    print(f"{n}/{n_dn_rows} de novo queries have A + a scored candidate pool", flush=True)

    y = np.array([r[3] for r in rows])
    S = max(int(args.seeds), 1)
    global_recs = np.array(sorted(yh_eval))
    g_eval = np.array([yh_eval[r] for r in global_recs])
    arm = {k: np.full((S if k in ("C_query", "C_global", "D") else 1, n), np.nan) for k in ("A", "A0", "B", "C_query", "C_global", "D")}
    pool_size = np.zeros(n, int)
    xcheck = []
    for i, (q, rec, a_val, ystar, pool) in enumerate(rows):
        recs = pool["pred_mofid"].astype(str).tolist()
        ev = np.array([yh_eval[x] for x in recs])
        rr = np.array([yh_rr[x] for x in recs])
        pool_size[i] = len(recs)
        arm["A"][0, i] = a_val
        if rec in yh_eval:
            xcheck.append(abs(yh_eval[rec] - a_val))
        arm["A0"][0, i] = ev[int(np.argmin(pool["cand_rank"].to_numpy()))]
        rng_q = np.random.default_rng([args.seed, i, 0])
        votes = pool["votes"].to_numpy(dtype=float)
        key = rng_q.random(len(recs))
        arm["B"][0, i] = ev[int(np.lexsort((key, -votes))[0])]
        k = max(min(int(nb.get(q, 1)), len(recs)), 1)
        for s in range(S):
            rng = np.random.default_rng([args.seed, i, s + 1])
            arm["C_query"][s, i] = ev[int(rng.integers(len(recs)))]
            arm["C_global"][s, i] = g_eval[int(rng.integers(len(g_eval)))]
            pick = rng.choice(len(recs), size=k, replace=False)
            arm["D"][s, i] = ev[pick[int(np.argmin(np.abs(rr[pick] - ystar)))]]

    comps = [
        ("A", "C_global"), ("A0", "C_global"), ("A", "C_query"), ("A0", "C_query"), ("A0", "B"),
        ("A", "B"), ("A", "D"), ("A", "A0"), ("D", "C_query"),
    ]
    full = analyse(arm, y, args.boot, args.seed, comps)
    m2 = pool_size >= 2
    sub = (
        analyse({k: v[:, m2] for k, v in arm.items()}, y[m2], args.boot, args.seed + 1, comps) if m2.sum() >= 20 else None
    )
    xc = np.array(xcheck) if xcheck else np.array([np.nan])
    d = full["paired_differences"]

    def v(k: str, sub_res: dict | None = None) -> str | None:
        r = (sub_res or full)["paired_differences"].get(k)
        return r["verdict_mae"] if r else None

    verdict = {
        "recipe_stage_vs_global_random_buildable_novel": {
            "A_selected": v("A_minus_C_global"),
            "A0_head_only": v("A0_minus_C_global"),
        },
        "head_ordering_within_query_all": {"A0_vs_C_query": v("A0_minus_C_query"), "A0_vs_B": v("A0_minus_B")},
        "head_ordering_within_query_pool_ge2": (
            {"A0_vs_C_query": v("A0_minus_C_query", sub), "A0_vs_B": v("A0_minus_B", sub), "A_vs_D": v("A_minus_D", sub)}
            if sub
            else "too few queries with >=2 buildable candidates"
        ),
        "head_beyond_rerank_all": v("A_minus_D"),
    }
    res = {
        "bridge": str(br),
        "eval_models": ev_m,
        "rerank_models": rr_m,
        "n_denovo_rows": int(n_dn_rows),
        "n_queries_used": int(n),
        "pool": {
            "n_built_recipes_scored": len(ok_rec),
            "mean_pool_size": float(pool_size.mean()),
            "frac_queries_pool_ge2": float(m2.mean()),
            "n_queries_pool_ge2": int(m2.sum()),
            "note": pc_note,
        },
        "A_recompute_check": {
            "max_abs_diff_vs_e2e_eval_pre_y_hat": float(np.nanmax(xc)),
            "n_checked": int(len(xcheck)),
            "ok": bool(np.nanmax(xc) < 1e-3),
        },
        "all_queries": full,
        "pool_ge2_queries": sub,
        "verdict": verdict,
        "arm_definitions": {
            "A": "selected de novo build (head-ordered + surrogate rerank), e2e_eval pre_y_hat",
            "A0": "head-ordered, no rerank: best cand_rank among built pool",
            "B": "no head ordering: most sample votes first, seeded random tie-break",
            "C_query": f"random built candidate from the query's pool (mean of {S} seeds)",
            "C_global": f"random built novel recipe from the global pool, ignoring the query (mean of {S} seeds)",
            "D": f"random k built candidates (k = run's n_denovo_built), best by rerank folds (mean of {S} seeds)",
        },
        "caveats": [
            "scores are out-of-fold SURROGATE predictions (RDF/pore MLP trained on ARC crystals), not DFT/GCMC, and not validated on PORMake structures",
            "pool = recipes PORMake actually built in the run (best-first): the tail of the generated candidates is thinner than in the generator's own pool",
            "A is selected with the rerank folds against y*; the evaluation folds are disjoint, but both belong to the same surrogate family (shared blind spots)",
            "with one buildable candidate per query all arms coincide: only the pool>=2 subset can show head ordering",
        ],
    }
    (out_dir / "recipe_stage_control.json").write_text(json.dumps(res, indent=2))
    pd.DataFrame(
        {
            "query_id": [r[0] for r in rows], "y_star": y, "pool_size": pool_size, "A": arm["A"][0], "A0": arm["A0"][0],
            "B": arm["B"][0], "C_query_mean": arm["C_query"].mean(0), "C_global_mean": arm["C_global"].mean(0),
            "D_mean": arm["D"].mean(0),
            # per-seed predictions (needed for exact seed-averaged metrics on subsets, e.g. eval_strict_novel_subset.py)
            **{f"{k}_s{j}": arm[k][j] for k in ("C_query", "C_global", "D") for j in range(S)},
        }
    ).to_csv(out_dir / "recipe_stage_control_queries.csv", index=False)
    md = [
        f"# Recipe-stage control: `{br.name}`",
        "",
        f"Eval folds {ev_m} (held out from reranking folds {rr_m}); pre-Ab31 PORMake CIFs; vs y*. "
        f"{n}/{n_dn_rows} de novo queries used; mean pool {pool_size.mean():.2f} built candidates; "
        f"{int(m2.sum())} queries ({100 * m2.mean():.1f}%) have >=2.",
        f"A recompute check vs e2e_eval pre_y_hat: max |diff| = {np.nanmax(xc):.2e} over {len(xcheck)} rows "
        f"({'ok' if res['A_recompute_check']['ok'] else 'MISMATCH'}).",
        "",
        *md_table("All de novo queries", full),
        *(md_table("Queries with >=2 buildable candidates (head ordering can matter)", sub) if sub else []),
        "## Verdict (paired bootstrap, 95% CI on MAE difference)",
        "",
        "```json",
        json.dumps(verdict, indent=2),
        "```",
        "",
        "Arms: " + "; ".join(f"**{k}** = {v_}" for k, v_ in res["arm_definitions"].items()),
        "",
        "Caveats: " + "; ".join(res["caveats"]) + ".",
    ]
    (out_dir / "recipe_stage_control.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out_dir}/recipe_stage_control.json|.md|_queries.csv")


if __name__ == "__main__":
    main()
