#!/usr/bin/env python3
"""Shuffled-y* control for Ab31 refinement of de novo PORMake structures.

Question: when Ab31 refinement improves the surrogate-predicted error |y_hat - y*| on de novo structures
(v2: mean_delta_mae = -0.041, 59% improved, n=169), is that TRUE y* steering, or just geometric relaxation
(or the surrogate behaving better on relaxed / less-clashy geometries)?

Method (same structures, same checkpoint, same flags as the pipeline; no retraining):
  true_s1     refine with the true y*                         RNG seed A
  shuffle_k   refine with y* randomly permuted among rows     RNG seed A  (noise-matched to true_s1)
  true_s2     refine with the true y* again                   RNG seed B  (refinement-noise floor)

All conditions start from the identical assembled CIF and share the RNG seed except true_s2, so the only
difference between true_s1 and shuffle_k is the conditioning value. Every refined CIF is scored by the same
surrogate as the pre CIF (fold models in --eval-models, default all), against BOTH the true y* and the
conditioning value:

  delta_true  = |y_hat_ref - y*|      - |y_hat_pre - y*|        (what the v2 report calls mean_delta_mae)
  delta_cond  = |y_hat_ref - y_cond|  - |y_hat_pre - y_cond|
  steering    slope/corr of (y_hat_ref - y_hat_pre) on (y_cond - y_hat_pre): > 0 means the predicted property
              moves toward whatever value was requested.

Interpretation (written to the JSON/MD):
  * true y* helps MORE than shuffled y* (paired bootstrap CI of delta_true(shuffle) - delta_true(true) > 0)
    and steering slope(true) > slope(shuffle)            -> evidence of y* steering
  * shuffled y* improves about as much as true y*         -> the improvement is relaxation / surrogate effect

  python shuffle_y_control.py --bridge-dir results/assemble_bridge_co2_wc_final_v2 \
      --ab31-ckpt hydra/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt \
      --eval-prop hydra/singlerun/ablation_30_co2_wc_staged/arc_co2_wc_surrogate.joblib \
      --out-dir results/shuffle_y_control_co2_wc
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A31 = HERE.parent / "ablation_31_chunk_cfm"
sys.path.insert(0, str(HERE))

from eval_e2e_cifs import Surrogate, score_paths  # noqa: E402


def derange(n: int, rng: np.random.Generator, y: np.ndarray, max_same_frac: float = 0.01) -> np.ndarray:
    """Random permutation of y with (almost) no row keeping its own value."""
    best = None
    for _ in range(200):
        p = rng.permutation(n)
        same = float(np.mean(np.isclose(y[p], y)))
        if best is None or same < best[0]:
            best = (same, p)
        if same <= max_same_frac:
            break
    return best[1]


def boot_ci(x: np.ndarray, B: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def steering(d: np.ndarray, t: np.ndarray) -> dict:
    ok = np.isfinite(d) & np.isfinite(t)
    d, t = d[ok], t[ok]
    if len(d) < 3 or np.std(t) == 0:
        return {"n": int(len(d)), "slope": None, "pearson_r": None}
    slope = float(np.cov(d, t, bias=True)[0, 1] / np.var(t))
    r = float(np.corrcoef(d, t)[0, 1]) if np.std(d) > 0 else None
    return {"n": int(len(d)), "slope": slope, "pearson_r": r}


def refine_cmd(args, qpath: Path, odir: Path, seed: int) -> list[str]:
    c = [
        sys.executable, str(A31 / "refine.py"),
        "--ckpt", str(args.ab31_ckpt),
        "--queries", str(qpath), "--pool", str(qpath),
        "--prop", "y", "--retrieve-by", "self",
        "--lattice-mode", "inherit", "--start-mode", "neighbour",
        "--n-steps", str(args.n_steps), "--noise-scale", str(args.noise_scale),
        "--out", str(odir), "--device", args.device, "--seed", str(seed),
    ]
    if not args.no_clash_relief:
        c += ["--clash-relief", "--clash-trigger", str(args.clash_trigger),
              "--clash-target", str(args.clash_target), "--clash-steps", str(args.clash_steps)]
    return c


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--ab31-ckpt", type=Path, required=True)
    ap.add_argument("--eval-prop", type=Path, required=True, help="OOF surrogate joblib")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-shuffles", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ncpus", type=int, default=int(os.environ.get("NCPUS", "0") or 0) or (os.cpu_count() or 4))
    ap.add_argument("--workers", type=int, default=8, help="processes for CIF featurisation")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-models", default="", help="surrogate fold indices for scoring (default all)")
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--noise-scale", type=float, default=0.3)
    ap.add_argument("--no-clash-relief", action="store_true")
    ap.add_argument("--clash-trigger", type=float, default=0.75)
    ap.add_argument("--clash-target", type=float, default=0.85)
    ap.add_argument("--clash-steps", type=int, default=50)
    ap.add_argument("--min-dist-floor", type=float, default=0.6)
    ap.add_argument("--skip-refine", action="store_true", help="reuse existing <out-dir>/<cond>/ refine outputs")
    args = ap.parse_args()

    # ---- de novo rows (the structures Ab31 refined in the pipeline) ----
    bd = args.bridge_dir
    qp = bd / "ab31_queries_denovo.csv"
    if qp.is_file():
        q = pd.read_csv(qp)
    else:
        log = pd.read_csv(bd / "assembly_log.csv")
        ids = set(log.loc[log["match"].astype(str) == "denovo", "query_id"].astype(str))
        allq = pd.read_csv(bd / "ab31_queries.csv")
        q = allq[allq["query_id"].astype(str).isin(ids)]
    q = q.reset_index(drop=True)
    if args.limit:
        q = q.head(args.limit).copy()
    n = len(q)
    if n < 10:
        raise SystemExit(f"FATAL: only {n} de novo rows in {bd}; nothing to control")
    q["query_id"] = q["query_id"].astype(str)
    y_true = pd.to_numeric(q["y"], errors="coerce").to_numpy(dtype=float)
    print(f"de novo rows: {n}  y* mean={np.nanmean(y_true):.3f} std={np.nanstd(y_true):.3f}", flush=True)

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    seed_a, seed_b = args.seed + 1, args.seed + 2
    conds: list[dict] = [{"name": "true_s1", "y_cond": y_true, "seed": seed_a, "kind": "true"}]
    for k in range(args.n_shuffles):
        p = derange(n, np.random.default_rng(args.seed + 100 + k), y_true)
        conds.append({"name": f"shuffle_{k}", "y_cond": y_true[p], "seed": seed_a, "kind": "shuffle"})
    conds.append({"name": "true_s2", "y_cond": y_true, "seed": seed_b, "kind": "true_noise"})

    # ---- run refine for every condition (parallel, threads split) ----
    thr = str(max(args.ncpus // len(conds), 1))
    env = {**os.environ, "OMP_NUM_THREADS": thr, "MKL_NUM_THREADS": thr, "OPENBLAS_NUM_THREADS": thr}
    procs = []
    for c in conds:
        qd = q.copy()
        qd["y"] = c["y_cond"]
        qd["prop_y"] = c["y_cond"]
        qpath = out / f"queries_{c['name']}.csv"
        qd.to_csv(qpath, index=False)
        c["dir"] = out / c["name"]
        if args.skip_refine and (c["dir"] / "results.json").is_file():
            continue
        cmd = refine_cmd(args, qpath, c["dir"], c["seed"])
        print(f"+ [{c['name']}, {thr} threads]", " ".join(cmd), flush=True)
        procs.append((c["name"], subprocess.Popen(cmd, cwd=str(ROOT), env=env)))
    bad = [(nm, p.wait()) for nm, p in procs]
    bad = [b for b in bad if b[1] != 0]
    if bad:
        raise SystemExit(f"FATAL: refine failed for {bad}")

    # ---- paths per condition ----
    for c in conds:
        blob = json.loads((c["dir"] / "results.json").read_text())
        rows = {str(r["query_id"]): r for r in blob["rows"] if "error" not in r and r.get("refined_cif")}
        c["ref_path"] = [str(c["dir"] / rows[i]["refined_cif"]) if i in rows else "" for i in q["query_id"]]
        c["pre_path"] = [str(c["dir"] / rows[i]["neighbour_cif"]) if i in rows else "" for i in q["query_id"]]
        c["summary"] = blob["summary"]
        c["mean_chunk_rms"] = float(np.nanmean([rows[i].get("mean_chunk_rms", np.nan) for i in rows])) if rows else None

    import joblib

    sur = Surrogate(joblib.load(args.eval_prop))
    if args.eval_models.strip():
        sur.use = [int(x) for x in args.eval_models.split(",") if x.strip() != ""]
    print(f"surrogate {sur.kind} models={len(sur.models)} use={sur.use}", flush=True)
    fv = sur.feat_version
    paths = list(dict.fromkeys(p for c in conds for p in c["ref_path"] + c["pre_path"] if p))
    scored = score_paths(paths, args.min_dist_floor, fv, args.workers)

    def yhat(plist: list[str]) -> tuple[np.ndarray, np.ndarray]:
        yh = np.full(len(plist), np.nan)
        valid = np.zeros(len(plist), dtype=bool)
        items = [(i, scored.get(p)) for i, p in enumerate(plist) if p]
        good = [(i, r) for i, r in items if r is not None and r.get("feat") is not None]
        for i, r in items:
            valid[i] = bool(r is not None and r.get("valid"))
        if good:
            X = np.stack([np.asarray(r["feat"], dtype=np.float32) for _, r in good])
            pr = sur.predict(X, None)
            for (i, r), v in zip(good, pr):
                if r.get("valid"):
                    yh[i] = float(v)
        return yh, valid

    res: dict[str, dict] = {}
    per_row = pd.DataFrame({"query_id": q["query_id"], "y_star": y_true})
    for c in conds:
        yp, vp = yhat(c["pre_path"])
        yr, vr = yhat(c["ref_path"])
        yc = np.asarray(c["y_cond"], dtype=float)
        d_true = np.abs(yr - y_true) - np.abs(yp - y_true)
        d_cond = np.abs(yr - yc) - np.abs(yp - yc)
        m, lo, hi = boot_ci(d_true, seed=args.seed)
        res[c["name"]] = {
            "kind": c["kind"],
            "refine_seed": c["seed"],
            "n_paired": int(np.isfinite(d_true).sum()),
            "mean_delta_true": m,
            "ci95_delta_true": [lo, hi],
            "frac_improved_true": float(np.mean(d_true[np.isfinite(d_true)] < -1e-6)),
            "mean_delta_cond": float(np.nanmean(d_cond)),
            "frac_improved_cond": float(np.mean(d_cond[np.isfinite(d_cond)] < -1e-6)),
            "mean_abs_move_yhat": float(np.nanmean(np.abs(yr - yp))),
            "steering_toward_cond": steering(yr - yp, yc - yp),
            "steering_toward_true": steering(yr - yp, y_true - yp),
            "ref_valid_rate": float(np.mean(vr)),
            "mean_chunk_rms": c["mean_chunk_rms"],
            "mean_abs_err_pre_true": float(np.nanmean(np.abs(yp - y_true))),
            "mean_abs_err_ref_true": float(np.nanmean(np.abs(yr - y_true))),
        }
        per_row[f"{c['name']}_y_cond"] = yc
        per_row[f"{c['name']}_pre_y_hat"] = yp
        per_row[f"{c['name']}_ref_y_hat"] = yr
        per_row[f"{c['name']}_delta_true"] = d_true
        c["d_true"] = d_true

    # ---- comparisons ----
    d_t1 = conds[0]["d_true"]
    d_sh = np.nanmean(np.stack([c["d_true"] for c in conds if c["kind"] == "shuffle"]), axis=0) if args.n_shuffles else None
    d_t2 = next(c["d_true"] for c in conds if c["kind"] == "true_noise")
    cmp: dict = {}
    if d_sh is not None:
        diff = d_sh - d_t1  # > 0  => true y* gives lower error than shuffled y*
        m, lo, hi = boot_ci(diff, seed=args.seed + 1)
        cmp["shuffle_minus_true_delta"] = {
            "mean": m, "ci95": [lo, hi],
            "note": "per-row delta_true(shuffled, mean over shuffles) - delta_true(true y*); >0 and CI above 0 = true y* is better",
        }
    nz = np.abs(d_t1 - d_t2)
    cmp["refinement_noise_floor"] = {
        "mean_abs_row_diff_true_s1_vs_s2": float(np.nanmean(nz)),
        "mean_delta_true_s1": res["true_s1"]["mean_delta_true"],
        "mean_delta_true_s2": res["true_s2"]["mean_delta_true"],
        "note": "same y*, different RNG seed: how much mean_delta_true moves from refinement noise alone",
    }
    ref_v2 = None
    ecsv = bd / "e2e_eval.csv"
    if ecsv.is_file():
        e = pd.read_csv(ecsv)
        if "pormake_denovo" in e.columns:
            e = e[e["pormake_denovo"].astype(bool)]
            dd = (e["ref_abs_err"] - e["pre_abs_err"]).to_numpy(dtype=float)
            m, lo, hi = boot_ci(dd, seed=args.seed + 2)
            ref_v2 = {"n": int(np.isfinite(dd).sum()), "mean_delta_true": m, "ci95": [lo, hi],
                      "note": "recorded pipeline run (bridge e2e_eval.csv, pormake_denovo rows)"}
    cmp["pipeline_reference"] = ref_v2

    # ---- verdict ----
    verdict = "inconclusive"
    notes = []
    true_better = False
    if d_sh is not None:
        lo_diff = cmp["shuffle_minus_true_delta"]["ci95"][0]
        s_true = (res["true_s1"]["steering_toward_cond"] or {}).get("slope")
        s_shuf = np.nanmean([(res[c["name"]]["steering_toward_cond"] or {}).get("slope") or np.nan
                             for c in conds if c["kind"] == "shuffle"])
        true_better = bool(lo_diff > 0)
        improves_true = res["true_s1"]["mean_delta_true"] < 0
        shuf_improves = float(np.nanmean(d_sh)) < 0
        notes.append(f"steering slope toward requested y: true={s_true}, shuffled={s_shuf}")
        if improves_true and true_better and (s_true is not None and s_true > 0):
            verdict = "y*_steering_supported"
            notes.append("true y* improves error significantly more than shuffled y* (paired bootstrap CI > 0)")
        elif improves_true and shuf_improves and not true_better:
            verdict = "relaxation_not_steering"
            notes.append(
                "shuffled y* gives a comparable error reduction: the v2 de novo improvement is NOT attributable "
                "to y* conditioning (geometric relaxation and/or surrogate behaving better on relaxed geometry)"
            )
        elif not improves_true:
            verdict = "no_improvement_to_explain"
            notes.append("true-y* refinement did not reduce the error on this run")
    out_json = {
        "n_denovo_rows": n,
        "conditions": res,
        "comparison": cmp,
        "verdict": verdict,
        "verdict_notes": notes,
        "surrogate": {"ckpt": str(args.eval_prop), "eval_models": sur.use or list(range(len(sur.models)))},
        "refine": {"ckpt": str(args.ab31_ckpt), "n_steps": args.n_steps, "noise_scale": args.noise_scale,
                   "clash_relief": not args.no_clash_relief},
        "caveats": [
            "surrogate-predicted error, not DFT/GCMC; scorer is the same OOF-ensemble used by eval_e2e_cifs.py",
            "n is small (de novo rows only); use the CI, not the point estimate",
            "noise-matched design: true_s1 and shuffle_k share the refine RNG seed",
        ],
    }
    (out / "shuffle_y_control.json").write_text(json.dumps(out_json, indent=2))
    per_row.to_csv(out / "per_row.csv", index=False)

    L = ["# Shuffled-y* control (Ab31 on de novo PORMake structures)", "",
         f"n de novo rows = {n}. verdict: **{verdict}**", ""]
    L += ["| condition | mean Δ|err to y*| [95% CI] | improved | mean Δ|err to y_cond| | steering slope→cond | slope→y* | valid |",
          "|---|---|---|---|---|---|---|---|"]
    def _f(x, nd=4):
        return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"
    for name, r in res.items():
        L.append(
            f"| {name} | {_f(r['mean_delta_true'])} [{_f(r['ci95_delta_true'][0])}, {_f(r['ci95_delta_true'][1])}] | "
            f"{_f(r['frac_improved_true'], 3)} | {_f(r['mean_delta_cond'])} | "
            f"{_f((r['steering_toward_cond'] or {}).get('slope'))} | {_f((r['steering_toward_true'] or {}).get('slope'))} | "
            f"{_f(r['ref_valid_rate'], 3)} |"
        )
    if "shuffle_minus_true_delta" in cmp:
        c0 = cmp["shuffle_minus_true_delta"]
        L += ["", f"shuffled − true Δ (paired): {_f(c0['mean'])} [{_f(c0['ci95'][0])}, {_f(c0['ci95'][1])}] "
              "(positive with CI above 0 ⇒ true y* is better than shuffled)"]
    nf = cmp["refinement_noise_floor"]
    L += ["", f"refinement-noise floor: Δ(true, seed A)={_f(nf['mean_delta_true_s1'])}, Δ(true, seed B)={_f(nf['mean_delta_true_s2'])}, "
          f"mean |row diff|={_f(nf['mean_abs_row_diff_true_s1_vs_s2'])}"]
    if ref_v2:
        L += ["", f"pipeline reference (recorded run, n={ref_v2['n']}): {_f(ref_v2['mean_delta_true'])} "
              f"[{_f(ref_v2['ci95'][0])}, {_f(ref_v2['ci95'][1])}]"]
    L += [""] + [f"- {t}" for t in notes] + ["", "Caveats: " + "; ".join(out_json["caveats"])]
    (out / "shuffle_y_control.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {out}/shuffle_y_control.json .md per_row.csv", flush=True)


if __name__ == "__main__":
    main()
