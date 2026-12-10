#!/usr/bin/env python3
"""Full-bridge Ab32 eval on ms3all_n64 de novo PORMake CIFs (CPU, no retraining, no clash relief).

Stages (``--stage``):
  prepare   write ``ab32_queries_denovo.csv`` (all de novo rows with a PORMake CIF + y*)
  refine    shard ``refine_sequential.py`` across ``--workers`` CPU processes into ``ab32_refine/``
  summarize valid-CIF rates (min_dist floors) + OOF surrogate MAE/r on all + strictly-novel rows;
            write ``ab32_full_bridge_summary.{md,json}``
  all       prepare -> refine -> summarize

Never writes to Ab30/Ab31 checkpoints or ``ab31_refine/``. Ab32 ckpt is read-only.

  python eval_ab32_full_bridge.py --bridge-dir .../assemble_bridge_co2_wc_ms3all_n64 \\
      --ckpt hydra/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt \\
      --eval-prop hydra/.../arc_co2_wc_surrogate.joblib --workers 8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A30 = HERE.parent / "ablation_30_dual_enc_jepa"
sys.path.insert(0, str(A30))
from check_full_arc_novelty import canon  # noqa: E402
from eval_e2e_cifs import Surrogate, prop_metrics, score_paths  # noqa: E402

DEFAULT_TRAIN = A30.parent / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv"
FLOORS = (0.6, 0.85)


def _die(msg: str) -> None:
    raise SystemExit(f"FATAL: {msg}")


def collect_denovo(bridge: Path) -> pd.DataFrame:
    """All de novo PORMake rows that Ab31 refined (the 4,331 set on ms3all_n64)."""
    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    rj = json.loads((bridge / "ab31_refine" / "results.json").read_text())
    ref_ok = {
        str(r["query_id"])
        for r in rj.get("rows", [])
        if "error" not in r and r.get("refined_cif")
    }
    qpath = bridge / "ab31_queries.csv"
    ymap: dict[str, float] = {}
    if qpath.is_file():
        q = pd.read_csv(qpath)
        q["query_id"] = q["query_id"].astype(str)
        ycol = "y" if "y" in q.columns else "prop_y"
        ymap = dict(zip(q["query_id"], pd.to_numeric(q[ycol], errors="coerce")))
    if "y" in log.columns:
        for qid, y in zip(log["query_id"], pd.to_numeric(log["y"], errors="coerce")):
            ymap.setdefault(qid, float(y) if np.isfinite(y) else float("nan"))

    e2e_path = bridge / "e2e_eval.csv"
    denovo_ids: set[str] | None = None
    if e2e_path.is_file():
        e = pd.read_csv(e2e_path)
        e["query_id"] = e["query_id"].astype(str)
        if "pormake_denovo" in e.columns:
            denovo_ids = set(e.loc[e["pormake_denovo"].astype(bool), "query_id"].astype(str))

    rows = []
    for _, r in log.iterrows():
        qid = str(r["query_id"])
        if qid not in ref_ok:
            continue
        if denovo_ids is not None and qid not in denovo_ids:
            continue
        if denovo_ids is None:
            match = str(r.get("assemble_match", r.get("match", "")) or "")
            if match not in ("denovo", "pormake_denovo"):
                # fall back: anything Ab31 refined is treated as the de novo set
                pass
        cif = str(r.get("cif_path", "") or "")
        if not cif or not Path(cif).is_file():
            continue
        y = float(ymap.get(qid, float("nan")))
        if not np.isfinite(y):
            continue
        rows.append(
            {
                "query_id": qid,
                "cif_path": cif,
                "y": y,
                "pred_mofid": str(r.get("pred_mofid", "") or ""),
            }
        )
    if not rows:
        _die(f"no de novo CIFs found under {bridge}")
    df = pd.DataFrame(rows).drop_duplicates("query_id").sort_values("query_id").reset_index(drop=True)
    return df


def stage_prepare(bridge: Path, out_csv: Path) -> pd.DataFrame:
    df = collect_denovo(bridge)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[prepare] {len(df)} de novo queries -> {out_csv}", flush=True)
    return df


def _shard_paths(refine_dir: Path, n_shards: int) -> list[tuple[Path, Path]]:
    return [
        (refine_dir.parent / f"ab32_refine_shard{i}_queries.csv", refine_dir.parent / f"ab32_refine_shard{i}")
        for i in range(n_shards)
    ]


def stage_refine(
    bridge: Path,
    queries: pd.DataFrame,
    *,
    ckpt: Path,
    refine_dir: Path,
    workers: int,
    n_steps: int,
    n_passes: int,
    noise_scale: float,
    device: str,
    py: str,
    resume: bool,
) -> None:
    n_shards = max(int(workers), 1)
    refine_dir.mkdir(parents=True, exist_ok=True)
    pairs = _shard_paths(refine_dir, n_shards)
    # fold any finished shard outputs into ab32_refine/ before deciding what's left
    if resume:
        any_shard = any((od / "results.json").is_file() for _, od in pairs)
        if any_shard or (refine_dir / "results.json").is_file():
            merge_shards(refine_dir, n_shards, ckpt=ckpt, n_steps=n_steps, n_passes=n_passes, noise_scale=noise_scale)
    done: set[str] = set()
    if resume and (refine_dir / "results.json").is_file():
        blob = json.loads((refine_dir / "results.json").read_text())
        done = {str(r["query_id"]) for r in blob.get("rows", []) if "error" not in r and r.get("refined_cif")}
    todo = queries[~queries["query_id"].isin(done)].copy() if done else queries
    print(f"[refine] {len(todo)} remaining / {len(queries)} total across {n_shards} shards (done={len(done)})", flush=True)
    if todo.empty:
        print("[refine] nothing to do", flush=True)
        return

    procs: list[tuple[int, subprocess.Popen, object]] = []
    for i, (qcsv, od) in enumerate(pairs):
        part = todo.iloc[i::n_shards]
        if part.empty:
            continue
        part.to_csv(qcsv, index=False)
        od.mkdir(parents=True, exist_ok=True)
        cmd = [
            py,
            "-u",
            str(HERE / "refine_sequential.py"),
            "--ckpt",
            str(ckpt),
            "--queries",
            str(qcsv),
            "--out",
            str(od),
            "--n-steps",
            str(n_steps),
            "--n-passes",
            str(n_passes),
            "--noise-scale",
            str(noise_scale),
            "--device",
            device,
        ]
        logf = open(od / "refine.log", "w")
        print(f"+ [shard {i}/{n_shards} n={len(part)}] {' '.join(cmd)}", flush=True)
        procs.append(
            (
                i,
                subprocess.Popen(
                    cmd,
                    stdout=logf,
                    stderr=subprocess.STDOUT,
                    env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                ),
                logf,
            )
        )
    rcs = []
    for i, p, logf in procs:
        rc = p.wait()
        logf.close()
        rcs.append(rc)
        print(f"[refine] shard {i} rc={rc}", flush=True)
    if any(rc != 0 for rc in rcs):
        _die(f"refine shard failed rc={rcs}")
    merge_shards(refine_dir, n_shards, ckpt=ckpt, n_steps=n_steps, n_passes=n_passes, noise_scale=noise_scale)


def merge_shards(
    refine_dir: Path,
    n_shards: int,
    *,
    ckpt: Path,
    n_steps: int,
    n_passes: int,
    noise_scale: float,
) -> None:
    rows_all: list[dict] = []
    # keep any previously merged rows (resume)
    if (refine_dir / "results.json").is_file():
        prev = json.loads((refine_dir / "results.json").read_text())
        rows_all.extend(prev.get("rows", []))
    seen = {str(r.get("query_id")) for r in rows_all}
    for i, (_qcsv, od) in enumerate(_shard_paths(refine_dir, n_shards)):
        rj = od / "results.json"
        if not rj.is_file():
            continue
        blob = json.loads(rj.read_text())
        for r in blob.get("rows", []):
            qid = str(r.get("query_id", ""))
            if qid in seen:
                continue
            if "error" not in r and r.get("refined_cif"):
                src = od / r["refined_cif"]
                dst = refine_dir / r["refined_cif"]
                if src.is_file() and not dst.is_file():
                    shutil.copy2(src, dst)
            rows_all.append(r)
            seen.add(qid)
    ok = [r for r in rows_all if "error" not in r and r.get("refined_cif")]
    summary = {
        "n_queries": len(rows_all),
        "n_ok": len(ok),
        "n_fail": len(rows_all) - len(ok),
        "ckpt": str(ckpt),
        "n_steps": n_steps,
        "n_passes": n_passes,
        "noise_scale": noise_scale,
        "clash_relief": False,
        "lattice_mode": "inherit",
        "refine_shards": n_shards,
    }
    refine_dir.mkdir(parents=True, exist_ok=True)
    (refine_dir / "results.json").write_text(json.dumps({"summary": summary, "rows": rows_all}, indent=2))
    pd.DataFrame(rows_all).to_csv(refine_dir / "results.csv", index=False)
    print(f"[merge] {summary['n_ok']}/{summary['n_queries']} ok -> {refine_dir}", flush=True)


def _rate_at(min_dists: np.ndarray, floor: float) -> dict:
    m = np.isfinite(min_dists)
    n = int(m.sum())
    if n == 0:
        return {"n": 0, "rate": None, "mean_min_dist": None}
    ok = (min_dists[m] >= floor).sum()
    return {
        "n": n,
        "n_ok": int(ok),
        "rate": float(ok / n),
        "mean_min_dist": float(np.mean(min_dists[m])),
        "median_min_dist": float(np.median(min_dists[m])),
    }


def _predict_paths(sur: Surrogate, scored: dict[str, dict], paths: list[str]) -> dict[str, float]:
    """De-novo / ensemble path: mean of ``sur.use`` fold models (default all)."""
    feats, keys = [], []
    for p in paths:
        r = scored.get(p)
        if r and r.get("feat") is not None and np.isfinite(r.get("min_dist", float("nan"))):
            feats.append(np.asarray(r["feat"], dtype=np.float32))
            keys.append(p)
    out: dict[str, float] = {}
    if not feats:
        return out
    X = np.stack(feats)
    yh = sur.predict(X, fold=None)
    for p, v in zip(keys, yh):
        out[p] = float(v)
    return out


def stage_summarize(
    bridge: Path,
    *,
    queries: pd.DataFrame,
    refine_dir: Path,
    eval_prop: Path,
    eval_models: list[int],
    workers: int,
    expect_n: int,
    expect_strict: int,
) -> dict:
    if not (refine_dir / "results.json").is_file():
        _die(f"missing {refine_dir / 'results.json'} (run refine first)")
    if not eval_prop.is_file():
        _die(f"missing surrogate {eval_prop}")
    import joblib

    sur = Surrogate(joblib.load(eval_prop))
    if eval_models:
        if any(i < 0 or i >= len(sur.models) for i in eval_models):
            _die(f"--eval-models {eval_models} out of range for {len(sur.models)} models")
        sur.use = list(eval_models)
    print(f"[summarize] surrogate kind={sur.kind} use={sur.use} feat={sur.feat_version}", flush=True)

    rj = json.loads((refine_dir / "results.json").read_text())
    ab32_name = {
        str(r["query_id"]): r["refined_cif"]
        for r in rj.get("rows", [])
        if "error" not in r and r.get("refined_cif")
    }
    ab31_blob = json.loads((bridge / "ab31_refine" / "results.json").read_text())
    ab31_name = {
        str(r["query_id"]): r["refined_cif"]
        for r in ab31_blob.get("rows", [])
        if "error" not in r and r.get("refined_cif")
    }

    qids = queries["query_id"].astype(str).tolist()
    pre_paths, ab31_paths, ab32_paths = [], [], []
    for qid, pre in zip(qids, queries["cif_path"].astype(str)):
        pre_paths.append(pre if Path(pre).is_file() else "")
        a31 = bridge / "ab31_refine" / ab31_name[qid] if qid in ab31_name else None
        ab31_paths.append(str(a31) if a31 is not None and a31.is_file() else "")
        a32 = refine_dir / ab32_name[qid] if qid in ab32_name else None
        ab32_paths.append(str(a32) if a32 is not None and a32.is_file() else "")

    # floor only gates the "valid" flag inside score_paths; we recompute rates at both floors from min_dist
    scored_pre = score_paths(pre_paths, FLOORS[0], sur.feat_version, workers)
    scored_31 = score_paths(ab31_paths, FLOORS[0], sur.feat_version, workers)
    scored_32 = score_paths(ab32_paths, FLOORS[0], sur.feat_version, workers)

    def dists(scored, paths):
        return np.array(
            [scored[p]["min_dist"] if p and p in scored and scored[p].get("parsed") else float("nan") for p in paths],
            dtype=float,
        )

    d_pre, d_31, d_32 = dists(scored_pre, pre_paths), dists(scored_31, ab31_paths), dists(scored_32, ab32_paths)
    validity = {
        "n_rows": len(qids),
        "n_pre_cif": int(np.isfinite(d_pre).sum()),
        "n_ab31_cif": int(np.isfinite(d_31).sum()),
        "n_ab32_cif": int(np.isfinite(d_32).sum()),
        "note": "raw valid-CIF = parsed AND min_dist >= floor (no frac_bonded cut; no clash relief on Ab32)",
    }
    for fl in FLOORS:
        key = f"min_dist_ge_{fl:g}"
        validity[key] = {
            "pre": _rate_at(d_pre, fl),
            "ab31": _rate_at(d_31, fl),
            "ab32": _rate_at(d_32, fl),
        }

    pred_pre = _predict_paths(sur, scored_pre, pre_paths)
    pred_31 = _predict_paths(sur, scored_31, ab31_paths)
    pred_32 = _predict_paths(sur, scored_32, ab32_paths)
    y_star = queries["y"].to_numpy(dtype=float)

    def hats(pred_map, paths):
        return np.array([pred_map.get(p, float("nan")) if p else float("nan") for p in paths], dtype=float)

    y_pre, y_31, y_32 = hats(pred_pre, pre_paths), hats(pred_31, ab31_paths), hats(pred_32, ab32_paths)

    # strictly novel mask
    strict_mask = np.zeros(len(qids), dtype=bool)
    nov_path = bridge / "full_arc_novelty_recipes.csv"
    if nov_path.is_file():
        nov = pd.read_csv(nov_path)
        in_arc = {str(r): bool(v) for r, v in zip(nov["recipe_canonical"], nov["in_full_arc_strict"])}
        for i, mofid in enumerate(queries["pred_mofid"].astype(str)):
            c = canon(mofid)
            if c in in_arc:
                strict_mask[i] = not in_arc[c]
    else:
        print("WARN: full_arc_novelty_recipes.csv missing — strict-novel block skipped", flush=True)

    def block(name: str, mask: np.ndarray) -> dict:
        ys = y_star[mask]
        return {
            "n": int(mask.sum()),
            "pre": prop_metrics(ys, y_pre[mask]),
            "ab31": prop_metrics(ys, y_31[mask]),
            "ab32": prop_metrics(ys, y_32[mask]),
        }

    all_mask = np.ones(len(qids), dtype=bool)
    property_all = block("all_denovo", all_mask)
    property_strict = block("strict_novel", strict_mask) if strict_mask.any() else {"n": 0, "note": "no strict-novel rows"}

    # per-row CSV for audit
    out_rows = pd.DataFrame(
        {
            "query_id": qids,
            "pred_mofid": queries["pred_mofid"].astype(str),
            "y_star": y_star,
            "strict_novel": strict_mask,
            "pre_path": pre_paths,
            "ab31_path": ab31_paths,
            "ab32_path": ab32_paths,
            "pre_min_dist": d_pre,
            "ab31_min_dist": d_31,
            "ab32_min_dist": d_32,
            "pre_y_hat": y_pre,
            "ab31_y_hat": y_31,
            "ab32_y_hat": y_32,
        }
    )
    out_csv = bridge / "ab32_full_bridge_rows.csv"
    out_rows.to_csv(out_csv, index=False)

    summary = {
        "bridge": str(bridge),
        "n_denovo_expected": expect_n or None,
        "n_denovo_scored": len(qids),
        "n_ab32_ok": int(np.isfinite(d_32).sum()),
        "n_strict_novel_expected": expect_strict or None,
        "n_strict_novel": int(strict_mask.sum()),
        "ckpt": str(rj.get("summary", {}).get("ckpt", "")),
        "noise_scale": rj.get("summary", {}).get("noise_scale", 0.0),
        "clash_relief": False,
        "eval_models": list(sur.use) if sur.use is not None else list(range(len(sur.models))),
        "validity": validity,
        "property_all_denovo": property_all,
        "property_strict_novel": property_strict,
        "rows_csv": str(out_csv),
        "note": (
            "Property scores are OOF-surrogate predictions (held-out folds), not DFT/GCMC. "
            "Ab32 has no clash relief; Ab31 rates use the post-relief *_refined.cif when relief ran."
        ),
    }
    if expect_n and len(qids) != expect_n:
        summary["warn_n_denovo"] = f"expected {expect_n}, got {len(qids)}"
    if expect_strict and int(strict_mask.sum()) and int(strict_mask.sum()) != expect_strict:
        summary["warn_n_strict"] = f"expected {expect_strict}, got {int(strict_mask.sum())}"

    (bridge / "ab32_full_bridge_summary.json").write_text(json.dumps(summary, indent=2))
    md = _render_md(summary)
    (bridge / "ab32_full_bridge_summary.md").write_text(md)
    print(md)
    print(f"[summarize] wrote {bridge / 'ab32_full_bridge_summary.md'}", flush=True)
    return summary


def _fmt_prop(d: dict | None) -> str:
    if not d or not d.get("n"):
        return "n/a"
    r = d.get("pearson_r")
    rs = "n/a" if r is None else f"{r:.3f}"
    return f"n={d['n']}  MAE={d['mae']:.3f}  RMSE={d['rmse']:.3f}  r={rs}"


def _fmt_rate(d: dict | None) -> str:
    if not d or d.get("rate") is None:
        return "n/a"
    return f"{100.0 * d['rate']:.2f}% ({d['n_ok']}/{d['n']}; mean min_dist={d['mean_min_dist']:.3f} Å)"


def _render_md(s: dict) -> str:
    v = s["validity"]
    lines = [
        "# Ab32 full-bridge eval (ms3all_n64 de novo)",
        "",
        f"- Bridge: `{s['bridge']}`",
        f"- De novo rows scored: **{s['n_denovo_scored']}**"
        + (f" (expected {s['n_denovo_expected']})" if s.get("n_denovo_expected") else ""),
        f"- Ab32 refined OK: **{s['n_ab32_ok']}**",
        f"- Strictly novel rows: **{s['n_strict_novel']}**"
        + (f" (expected {s['n_strict_novel_expected']})" if s.get("n_strict_novel_expected") else ""),
        f"- Ab32 ckpt (read-only): `{s['ckpt']}`",
        f"- Inference: `--noise-scale {s['noise_scale']}`, **no clash relief**",
        f"- Surrogate eval folds: `{s['eval_models']}`",
        "",
        "## Raw valid-CIF rate (min_dist only)",
        "",
        "| floor | pre (PORMake) | ab31 (+relief) | ab32_seq_phys |",
        "|---|---|---|---|",
    ]
    for fl in FLOORS:
        b = v[f"min_dist_ge_{fl:g}"]
        lines.append(
            f"| ≥ {fl:g} Å | {_fmt_rate(b['pre'])} | {_fmt_rate(b['ab31'])} | {_fmt_rate(b['ab32'])} |"
        )
    lines += [
        "",
        "## OOF surrogate property tracking vs y*",
        "",
        "### All de novo rows",
        "",
        f"- pre:   {_fmt_prop(s['property_all_denovo'].get('pre'))}",
        f"- ab31:  {_fmt_prop(s['property_all_denovo'].get('ab31'))}",
        f"- ab32:  {_fmt_prop(s['property_all_denovo'].get('ab32'))}",
        "",
        "### Strictly novel rows (`in_full_arc_strict == False`)",
        "",
    ]
    ps = s.get("property_strict_novel") or {}
    if ps.get("n", 0):
        lines += [
            f"- pre:   {_fmt_prop(ps.get('pre'))}",
            f"- ab31:  {_fmt_prop(ps.get('ab31'))}",
            f"- ab32:  {_fmt_prop(ps.get('ab32'))}",
            "",
        ]
    else:
        lines += [f"- {ps.get('note', 'n/a')}", ""]
    lines += [
        f"_{s.get('note', '')}_",
        "",
        f"Row-level table: `{s.get('rows_csv', '')}`",
        "",
    ]
    for w in ("warn_n_denovo", "warn_n_strict"):
        if s.get(w):
            lines.append(f"**WARN:** {s[w]}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--eval-prop", type=Path, required=True)
    ap.add_argument("--stage", choices=["prepare", "refine", "summarize", "all"], default="all")
    ap.add_argument("--workers", type=int, default=8, help="CPU refine shards (= parallel refine_sequential processes)")
    ap.add_argument("--score-workers", type=int, default=0, help="ProcessPool workers for CIF scoring (default=--workers)")
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--n-passes", type=int, default=1)
    ap.add_argument("--noise-scale", type=float, default=0.0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--eval-models", default="3,4")
    ap.add_argument("--expect-n", type=int, default=4331)
    ap.add_argument("--expect-strict", type=int, default=1682)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--resume", action="store_true", default=True)
    ap.add_argument("--no-resume", action="store_false", dest="resume")
    ap.add_argument("--out-refine", type=Path, default=None, help="default: <bridge>/ab32_refine")
    args = ap.parse_args()

    bridge = args.bridge_dir.resolve()
    ckpt = args.ckpt.resolve()
    if "chunk_cfm.pt" in str(ckpt) or "ablation_31" in str(ckpt):
        _die(f"refusing Ab31 checkpoint path: {ckpt}")
    if not ckpt.is_file():
        _die(f"missing Ab32 ckpt {ckpt}")
    for f in ("assembly_log.csv", "ab31_refine/results.json"):
        if not (bridge / f).exists():
            _die(f"missing {bridge / f}")
    if args.device.startswith("cuda"):
        _die("this full-bridge eval is CPU-only (use --device cpu)")

    refine_dir = (args.out_refine or (bridge / "ab32_refine")).resolve()
    qcsv = bridge / "ab32_queries_denovo.csv"
    models = [int(x) for x in args.eval_models.split(",") if x.strip() != ""]
    sw = args.score_workers or args.workers

    t0 = time.time()
    if args.stage in ("prepare", "all"):
        queries = stage_prepare(bridge, qcsv)
    else:
        if not qcsv.is_file():
            queries = stage_prepare(bridge, qcsv)
        else:
            queries = pd.read_csv(qcsv)
            queries["query_id"] = queries["query_id"].astype(str)

    if args.stage in ("refine", "all"):
        stage_refine(
            bridge,
            queries,
            ckpt=ckpt,
            refine_dir=refine_dir,
            workers=args.workers,
            n_steps=args.n_steps,
            n_passes=args.n_passes,
            noise_scale=args.noise_scale,
            device=args.device,
            py=args.python,
            resume=args.resume,
        )

    if args.stage in ("summarize", "all"):
        stage_summarize(
            bridge,
            queries=queries,
            refine_dir=refine_dir,
            eval_prop=args.eval_prop.resolve(),
            eval_models=models,
            workers=sw,
            expect_n=args.expect_n,
            expect_strict=args.expect_strict,
        )
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
