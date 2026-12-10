#!/usr/bin/env python3
"""End-to-end 3D evaluation of Ab30 -> assemble -> Ab31 refine against the target property y*.

Structure sets per query:
  pre      assembled CIF (exact/fallback ARC train template, or de novo PORMake)   assembly_log.csv
  ref      Ab31-refined CIF after optional clash relief       ab31_refine/<stem>_refined.cif
  ref_raw  Ab31-refined CIF before clash relief (if relief ran) ab31_refine/<stem>_refined_raw.cif

Always computed (no predictor needed):
  valid_cif_rate   parses AND min_dist >= floor AND frac_bonded > 0.5 (same rule as eval_assemble_bridge.py)
  novelty          recipe novelty, template_copy_rate, pormake_denovo_rate
  template-label   template CIF is a verbatim ARC train structure, so |label - y*| is exact
  baselines        predict-train-mean, random-train-CIF label

With ``--eval-prop`` (``train_arc_surrogate.py`` 5-fold OOF MLP ensemble):
  pre (strict OOF)   template CIF scored by the fold model that never saw it; de novo by the ensemble
  ref (fold-matched) refined CIF scored by the SAME model as its pre CIF -> paired, leak-free
  ref (ensemble)     refined CIF scored by the 5-model mean (4/5 models saw the template it came from)
  refine_effect      paired |err| deltas: mean_delta_mae, frac_improved / worsened / tied

Writes <bridge>/e2e_eval.csv, <bridge>/e2e_eval.json, merges into <bridge>/e2e_summary.json["e2e_eval"].

  python eval_e2e_cifs.py --bridge-dir results/assemble_bridge_co2_wc_final \
      --arc-zip ARCMOF_20230516.zip --eval-prop hydra/.../arc_co2_wc_surrogate.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_cif_features import atoms_from_text, features_for_version, single_thread_worker  # noqa: E402

DEFAULT_TRAIN = HERE.parent / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv"
TIE_EPS = 1e-6


def _score_one(args: tuple) -> dict:
    """Worker: parse one CIF -> geometry stats (+ descriptor vector when wanted)."""
    path, floor, feat_version = args
    out: dict = {"path": path, "parsed": False, "valid": False}
    try:
        from ase.neighborlist import natural_cutoffs, neighbor_list

        atoms = atoms_from_text(Path(path).read_text())
        n = len(atoms)
        out["natoms"] = n
        if n < 2:
            return out
        i, j, _d = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=1.2))
        dmin = neighbor_list("d", atoms, 3.0)
        min_dist = float(dmin.min()) if len(dmin) else 3.0
        bonded = set(int(a) for a in i) | set(int(b) for b in j)
        frac_bonded = len(bonded) / n
        out.update(
            parsed=True,
            min_dist=min_dist,
            frac_bonded=frac_bonded,
            volume=float(atoms.get_volume()),
            valid=bool(min_dist == min_dist and min_dist >= floor and frac_bonded > 0.5),
        )
        if feat_version:
            out["feat"] = features_for_version(feat_version)(atoms)
    except Exception as e:
        out["error"] = f"{type(e).__name__}:{str(e)[:120]}"
    return out


def score_paths(paths: list[str], floor: float, feat_version: str, workers: int) -> dict[str, dict]:
    uniq = list(dict.fromkeys(p for p in paths if p))
    res: dict[str, dict] = {}
    if not uniq:
        return res
    jobs = [(p, floor, feat_version) for p in uniq]
    if workers <= 1:
        for r in map(_score_one, jobs):
            res[r["path"]] = r
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=single_thread_worker) as ex:
            for k, r in enumerate(ex.map(_score_one, jobs, chunksize=8), 1):
                res[r["path"]] = r
                if k % 500 == 0:
                    print(f"  scored {k}/{len(jobs)}", flush=True)
    return res


def prop_metrics(y_star: np.ndarray, y_hat: np.ndarray) -> dict:
    m = np.isfinite(y_star) & np.isfinite(y_hat)
    if m.sum() == 0:
        return {"n": 0, "mae": None, "rmse": None, "pearson_r": None}
    a, b = y_star[m], y_hat[m]
    err = b - a
    r = float(np.corrcoef(a, b)[0, 1]) if m.sum() > 2 and np.std(a) > 0 and np.std(b) > 0 else None
    return {
        "n": int(m.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "pearson_r": r,
    }


def paired_effect(pre_err: pd.Series, ref_err: pd.Series) -> dict:
    both = pre_err.notna() & ref_err.notna()
    if not both.any():
        return {"n_paired": 0}
    d = (ref_err[both] - pre_err[both]).to_numpy(dtype=float)
    return {
        "n_paired": int(both.sum()),
        "mean_delta_mae": float(d.mean()),
        "median_delta": float(np.median(d)),
        "frac_improved": float((d < -TIE_EPS).mean()),
        "frac_worsened": float((d > TIE_EPS).mean()),
        "frac_tied": float((np.abs(d) <= TIE_EPS).mean()),
        "note": "delta = |ref - y*| - |pre - y*| per query; negative mean_delta_mae = refinement moves toward y*",
    }


class Surrogate:
    """OOF ensemble (rdf_mlp_oof_ensemble) or legacy single model (descriptor_hgb_surrogate)."""

    def __init__(self, bundle: dict):
        self.b = bundle
        self.kind = bundle.get("kind")
        if "models" in bundle:
            self.models = list(bundle["models"])
            self.fold_of = dict(bundle.get("fold_of", {}))
            self.oof_pred = dict(bundle.get("oof_pred", {}))
            self.feat_version = bundle.get("feature_version", "v1")
        else:
            self.models = [bundle["model"]]
            self.fold_of, self.oof_pred = {}, {}
            self.feat_version = "v1"
        # fold-model subset used whenever no held-out fold applies (de novo rows, ensemble scoring).
        # assemble_and_refine.py --rerank-models picks de novo candidates with OTHER folds, so the
        # evaluation is not scored by the model that selected the structure.
        self.use: list[int] | None = None

    def predict(self, X: np.ndarray, fold: int | None) -> np.ndarray:
        if fold is None or not (0 <= fold < len(self.models)) or len(self.models) == 1:
            idx = self.use if self.use else range(len(self.models))
            return np.mean([self.models[i].predict(X) for i in idx], axis=0)
        return self.models[fold].predict(X)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--labels-train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--eval-prop", type=Path, default=None, help="surrogate .joblib from train_arc_surrogate.py")
    ap.add_argument("--min-dist-floor", type=float, default=0.6)
    ap.add_argument("--limit", type=int, default=0, help="score only first N queries (0=all)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--eval-models",
        default="",
        help="comma-separated surrogate fold-model indices used for de novo / ensemble scoring "
        "(default: all). Use the folds NOT in assemble_and_refine.py --rerank-models, e.g. 3,4",
    )
    ap.add_argument("--out-csv", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    bridge = args.bridge_dir
    log_path = bridge / "assembly_log.csv"
    if not log_path.is_file():
        raise SystemExit(f"FATAL: missing {log_path} (assemble step did not finish)")
    log = pd.read_csv(log_path)
    if args.limit:
        log = log.head(args.limit).copy()
    log["query_id"] = log["query_id"].astype(str)
    n_q = len(log)

    refine_dir = bridge / "ab31_refine"
    rj = refine_dir / "results.json"
    ref_name: dict[str, str] = {}
    ref_meta: dict[str, dict] = {}
    refine_summary: dict = {}
    if rj.is_file():
        blob = json.loads(rj.read_text())
        refine_summary = blob.get("summary", {})
        for r in blob.get("rows", []):
            if "error" not in r and r.get("refined_cif"):
                ref_name[str(r["query_id"])] = r["refined_cif"]
                ref_meta[str(r["query_id"])] = r
    else:
        print(f"WARN: {rj} missing - refined set will be empty", flush=True)

    sur = None
    if args.eval_prop is not None:
        if not args.eval_prop.is_file():
            raise SystemExit(f"FATAL: --eval-prop not found: {args.eval_prop}")
        import joblib

        sur = Surrogate(joblib.load(args.eval_prop))
        if args.eval_models.strip():
            use = [int(x) for x in args.eval_models.split(",") if x.strip() != ""]
            if any(i < 0 or i >= len(sur.models) for i in use):
                raise SystemExit(f"FATAL: --eval-models {use} out of range for {len(sur.models)} models")
            sur.use = use
        print(f"surrogate: {sur.kind} n_models={len(sur.models)} feat={sur.feat_version} "
              f"oof={sur.b.get('oof')} val={sur.b.get('val')}", flush=True)

    lab = pd.read_csv(args.labels_train) if args.labels_train.is_file() else pd.DataFrame()
    y_by_id: dict[str, float] = {}
    train_recipes: set[str] = set()
    y_train = np.array([])
    if not lab.empty:
        y_by_id = dict(zip(lab["material_id"].astype(str), pd.to_numeric(lab["y"], errors="coerce")))
        train_recipes = set(lab["metal_key"].astype(str) + ";;" + lab["linker_set"].astype(str) + ";;" + lab["topology"].astype(str))
        y_train = pd.to_numeric(lab["y"], errors="coerce").dropna().to_numpy(dtype=float)
    arc_stems: set[str] = set()
    if args.arc_zip is not None and args.arc_zip.is_file():
        with zipfile.ZipFile(args.arc_zip) as zf:
            arc_stems = {Path(n).stem for n in zf.namelist() if n.endswith(".cif")}

    pre_paths = [str(p) if isinstance(p, str) else "" for p in log.get("cif_path", pd.Series([""] * n_q))]
    ref_paths, raw_paths = [], []
    for q in log["query_id"]:
        nm = ref_name.get(q)
        p = refine_dir / nm if nm else None
        ok = p is not None and p.is_file()
        ref_paths.append(str(p) if ok else "")
        raw = p.with_name(p.name.replace("_refined.cif", "_refined_raw.cif")) if ok else None
        raw_paths.append(str(raw) if raw is not None and raw.is_file() else (str(p) if ok else ""))
    asm_ok = pd.to_numeric(log.get("assembly_ok", 1), errors="coerce").fillna(0).astype(int).to_numpy()
    pre_paths = [p if (ok and p and Path(p).is_file()) else "" for p, ok in zip(pre_paths, asm_ok)]

    fv = sur.feat_version if sur is not None else ""
    print(f"queries={n_q} pre_cifs={sum(1 for p in pre_paths if p)} refined_cifs={sum(1 for p in ref_paths if p)} "
          f"raw_refined={sum(1 for p, r in zip(raw_paths, ref_paths) if p and p != r)}", flush=True)
    first_by_recipe: dict[str, str] = {}
    for mofid, p in zip(log["pred_mofid"].astype(str), pre_paths):
        if p and mofid not in first_by_recipe:
            first_by_recipe[mofid] = p
    pre_unique = score_paths(list(first_by_recipe.values()), args.min_dist_floor, fv, args.workers)
    ref_scored = score_paths(ref_paths, args.min_dist_floor, fv, args.workers)
    raw_only = [p for p, r in zip(raw_paths, ref_paths) if p and p != r]
    # raw (pre-relief) CIFs also get descriptors so relief's effect on the property score is measurable
    raw_scored = score_paths(raw_only, args.min_dist_floor, fv, args.workers)
    raw_scored.update({p: ref_scored[p] for p in ref_scored})

    # which file is "ref"? clash_relieved: Ab31 output AFTER relief (*_refined.cif, raw kept as *_refined_raw.cif);
    # raw: Ab31 output where relief was not needed/not run; template_unrefined: assembled template passed through
    def _cif_source(qid: str, p: str, raw_p: str) -> str:
        if not p:
            return ""
        m = ref_meta.get(qid, {})
        s = str(m.get("refined_cif_source", "") or "")
        if s:
            return s
        return "clash_relieved" if (raw_p and raw_p != p) else "raw"
    cif_source = [_cif_source(q, p, r) for q, p, r in zip(log["query_id"], ref_paths, raw_paths)]

    # ---- per-query fold assignment + predictions ----
    rows = []
    y_star = pd.to_numeric(log["y"], errors="coerce").to_numpy(dtype=float)
    jobs: dict[tuple[str, int | None], list] = {}  # (path, fold) -> feature
    meta = []
    for k in range(n_q):
        q = log.iloc[k]
        mofid = str(q["pred_mofid"])
        aid = str(q.get("assemble_id", "") or "")
        if aid == "nan":
            aid = ""
        mode = str(q.get("assemble_mode", "") or "")
        match = str(q.get("match", "") or "")
        is_template = bool(asm_ok[k]) and mode == "template" and aid in y_by_id
        fold = sur.fold_of.get(aid) if (sur is not None and is_template) else None
        pp = first_by_recipe.get(mofid, "")
        meta.append((mofid, aid, mode, match, is_template, fold, pp))
        if sur is not None:
            for path, d in ((pp, pre_unique), (ref_paths[k], ref_scored)):
                r = d.get(path) if path else None
                if r is not None and r.get("valid") and r.get("feat") is not None:
                    jobs.setdefault((path, fold), r["feat"])
                    jobs.setdefault((path, None), r["feat"])
            rp = raw_paths[k]
            if rp and rp != ref_paths[k]:  # relief changed this file: also score the raw Ab31 output
                r = raw_scored.get(rp)
                if r is not None and r.get("feat") is not None:
                    jobs.setdefault((rp, fold), r["feat"])
    pred: dict[tuple[str, int | None], float] = {}
    if sur is not None and jobs:
        by_fold: dict[int | None, list] = {}
        for (path, fold), f in jobs.items():
            by_fold.setdefault(fold, []).append((path, f))
        for fold, items in by_fold.items():
            X = np.stack([np.asarray(f, dtype=np.float32) for _, f in items])
            yh = sur.predict(X, fold)
            for (path, _), v in zip(items, yh):
                pred[(path, fold)] = float(v)

    rng = np.random.default_rng(args.seed)
    rand_lbl = rng.choice(y_train, size=n_q) if len(y_train) else np.full(n_q, np.nan)
    oof_ids = list(sur.oof_pred) if sur is not None and sur.oof_pred else []
    rand_oof = (
        np.array([sur.oof_pred[oof_ids[i]] for i in rng.integers(len(oof_ids), size=n_q)]) if oof_ids else np.full(n_q, np.nan)
    )
    oof_diffs = []
    for k in range(n_q):
        mofid, aid, mode, match, is_template, fold, pp = meta[k]
        pre = pre_unique.get(pp) if pp else None
        ref = ref_scored.get(ref_paths[k]) if ref_paths[k] else None
        raw = raw_scored.get(raw_paths[k]) if raw_paths[k] else None
        y_lbl = float(y_by_id[aid]) if is_template else float("nan")
        pre_oof = pred.get((pp, fold), float("nan")) if pre and pre.get("valid") else float("nan")
        ref_oof = pred.get((ref_paths[k], fold), float("nan")) if ref and ref.get("valid") else float("nan")
        ref_ens = pred.get((ref_paths[k], None), float("nan")) if ref and ref.get("valid") else float("nan")
        raw_oof = (
            pred.get((raw_paths[k], fold), float("nan"))
            if raw_paths[k] and raw_paths[k] != ref_paths[k]
            else float("nan")
        )
        if fold is not None and aid in sur.oof_pred and pre_oof == pre_oof:
            oof_diffs.append(abs(pre_oof - sur.oof_pred[aid]))
        rows.append(
            {
                "query_id": log.iloc[k]["query_id"],
                "y_star": y_star[k],
                "pred_mofid": mofid,
                "assemble_mode": mode,
                "assemble_match": match,
                "assemble_id": aid,
                "recipe_novel": bool(mofid not in train_recipes) if train_recipes else None,
                "template_copy": bool(is_template),
                "pormake_denovo": bool(asm_ok[k]) and match == "denovo",
                "template_in_arc_zip": bool(aid in arc_stems) if arc_stems else None,
                "surrogate_fold": fold if fold is not None else -1,
                "pre_parsed": bool(pre and pre.get("parsed")),
                "pre_valid": bool(pre and pre.get("valid")),
                "pre_min_dist": pre.get("min_dist") if pre else None,
                "pre_frac_bonded": pre.get("frac_bonded") if pre else None,
                "ref_parsed": bool(ref and ref.get("parsed")),
                "ref_valid": bool(ref and ref.get("valid")),
                "ref_min_dist": ref.get("min_dist") if ref else None,
                "ref_frac_bonded": ref.get("frac_bonded") if ref else None,
                "ref_raw_valid": bool(raw and raw.get("valid")),
                "ref_raw_min_dist": raw.get("min_dist") if raw else None,
                "template_label_y": y_lbl,
                "template_label_abs_err": abs(y_lbl - y_star[k]) if y_lbl == y_lbl else float("nan"),
                "pre_y_hat": pre_oof,
                "ref_y_hat": ref_oof,
                "ref_y_hat_ens": ref_ens,
                "refined_cif_source": cif_source[k],
                "ref_raw_y_hat": raw_oof,
            }
        )
    df = pd.DataFrame(rows)
    df["pre_abs_err"] = (df["pre_y_hat"] - df["y_star"]).abs()
    df["ref_abs_err"] = (df["ref_y_hat"] - df["y_star"]).abs()
    df["ref_ens_abs_err"] = (df["ref_y_hat_ens"] - df["y_star"]).abs()
    df["ref_raw_abs_err"] = (df["ref_raw_y_hat"] - df["y_star"]).abs()
    refined_mask = df["refined_cif_source"].isin(["clash_relieved", "raw"])  # Ab31 actually ran on these rows

    def rate(col: str, denom: int) -> float:
        return float(df[col].astype(bool).sum() / max(denom, 1))

    def mean_of(col: str) -> float | None:
        v = pd.to_numeric(df[col], errors="coerce")
        return float(v.mean()) if v.notna().any() else None

    n_pre = int(df["pre_parsed"].sum())
    n_ref = int(df["ref_parsed"].sum())
    relief_ran = any(p and p != r for p, r in zip(raw_paths, ref_paths)) or bool(refine_summary.get("clash_relief"))
    summary: dict = {
        "n_queries": int(n_q),
        "min_dist_floor": args.min_dist_floor,
        "pre": {
            "n_cif": n_pre,
            "valid_cif_rate": rate("pre_valid", n_q),
            "valid_given_assembled": rate("pre_valid", n_pre) if n_pre else None,
            "mean_min_dist": mean_of("pre_min_dist"),
        },
        "ref": {
            "n_cif": n_ref,
            "valid_cif_rate": rate("ref_valid", n_q),
            "valid_given_refined": rate("ref_valid", n_ref) if n_ref else None,
            "valid_cif_rate_raw": rate("ref_raw_valid", n_q),
            "valid_cif_rate_after_relief": rate("ref_valid", n_q) if relief_ran else None,
            "mean_min_dist_raw": mean_of("ref_raw_min_dist"),
            "mean_min_dist": mean_of("ref_min_dist"),
            "clash_relief": bool(relief_ran),
            "refine_ckpt": refine_summary.get("ckpt"),
            # zero-ambiguity record of WHICH file valid_cif_rate / min_dist / property are computed on:
            #   clash_relieved -> *_refined.cif after soft-sphere relief (raw Ab31 output kept in *_refined_raw.cif,
            #                     reported separately as *_raw); raw -> Ab31 output, no relief run;
            "refined_cif_source": "clash_relieved" if relief_ran else "raw",
            "refined_cif_source_counts": {
                k: int(v) for k, v in df["refined_cif_source"].replace("", "none").value_counts().items()
            },
            "n_refined_by_ab31": int(refined_mask.sum()),
            "valid_cif_rate_refined_rows_raw": float(df.loc[refined_mask, "ref_raw_valid"].mean()) if refined_mask.any() else None,
            "valid_cif_rate_refined_rows": float(df.loc[refined_mask, "ref_valid"].mean()) if refined_mask.any() else None,
            "scored_file_note": (
                "ref.* (validity, min_dist, property) is computed on the file named by refined_cif_source; "
                "ref.*_raw / property_raw use the pre-relief Ab31 output; template_unrefined rows are the assembled "
                "template (Ab31 was not run on them)."
            ),
        },
        "novelty": {
            "novel_recipe_rate": float(df["recipe_novel"].astype(bool).mean()) if train_recipes else None,
            "template_copy_rate": rate("template_copy", n_q),
            "pormake_denovo_rate": rate("pormake_denovo", n_q),
            "novel_recipe_denovo_rate": float(
                (df["pormake_denovo"] & df["recipe_novel"].astype(bool)).sum() / max(int(df["recipe_novel"].astype(bool).sum()), 1)
            ) if train_recipes else None,
            "note": (
                "template rows reuse a verbatim ARC train CIF (exact recipe or nearest-recipe fallback); "
                "pormake_denovo rows are new 3D frameworks built from decomposed ARC building blocks"
            ),
        },
        "template_label_error": {
            "note": "exact ARC label of the template CIF vs y* (template rows only)",
            **prop_metrics(y_star, df["template_label_y"].to_numpy(dtype=float)),
        },
        "baselines": {
            "predict_train_mean": {
                "mae": float(np.nanmean(np.abs(y_star - y_train.mean()))) if len(y_train) else None,
                "rmse": float(np.sqrt(np.nanmean((y_star - y_train.mean()) ** 2))) if len(y_train) else None,
                "pearson_r": None,
            },
            "random_train_cif_label": prop_metrics(y_star, rand_lbl),
            "random_train_cif_surrogate_oof": prop_metrics(y_star, rand_oof),
        },
        "baseline_predict_train_mean_mae": float(np.nanmean(np.abs(y_star - y_train.mean()))) if len(y_train) else None,
    }
    if sur is not None:
        n_tpl = int(df["template_copy"].sum())
        n_fold = int((df["template_copy"] & (df["surrogate_fold"] >= 0)).sum())
        summary["surrogate"] = {
            "ckpt": str(args.eval_prop),
            "kind": sur.kind,
            "feature_version": sur.feat_version,
            "n_models": len(sur.models),
            "target": sur.b.get("target"),
            "surrogate_oof_mae": (sur.b.get("oof") or {}).get("mae"),
            "surrogate_oof_pearson": (sur.b.get("oof") or {}).get("pearson"),
            "val_ensemble": sur.b.get("val"),
            "oof_leakage": {
                "n_template_rows": n_tpl,
                "n_scored_by_heldout_fold": n_fold,
                "n_template_outside_surrogate_train": n_tpl - n_fold,
                "n_leaky": 0 if len(sur.models) > 1 else n_fold,
                "max_abs_diff_vs_stored_oof": float(max(oof_diffs)) if oof_diffs else None,
                "note": "template CIF scored only by the fold model whose training split excluded it "
                "(stored OOF prediction reproduced => same model, same CIF); templates outside the "
                "surrogate train subset were never seen by any fold model",
            },
        }
        summary["surrogate_oof_mae"] = summary["surrogate"]["surrogate_oof_mae"]
        summary["surrogate_oof_pearson"] = summary["surrogate"]["surrogate_oof_pearson"]
        summary["pre"]["property"] = prop_metrics(y_star, df["pre_y_hat"].to_numpy(dtype=float))
        summary["pre"]["property"]["scorer"] = "strict OOF fold model (template) / ensemble (de novo)"
        summary["ref"]["property"] = prop_metrics(y_star, df["ref_y_hat"].to_numpy(dtype=float))
        summary["ref"]["property"]["scorer"] = "same model as the paired pre CIF (leak-free)"
        summary["ref"]["property_ensemble"] = prop_metrics(y_star, df["ref_y_hat_ens"].to_numpy(dtype=float))
        summary["ref"]["property_ensemble"]["scorer"] = (
            "5-fold mean; for template-seeded rows 4/5 models trained on the template the refined CIF came from"
        )
        summary["refine_effect"] = paired_effect(df["pre_abs_err"], df["ref_abs_err"])
        summary["refine_effect"]["scorer"] = "fold-matched (primary, leak-free)"
        summary["refine_effect_ensemble_ref"] = paired_effect(df["pre_abs_err"], df["ref_ens_abs_err"])
        summary["refine_effect_ensemble_ref"]["scorer"] = "pre strict OOF vs ref ensemble"
        for name, m in (("template", df["template_copy"]), ("denovo", df["pormake_denovo"])):
            summary["refine_effect"][f"by_source_{name}"] = paired_effect(df.loc[m, "pre_abs_err"], df.loc[m, "ref_abs_err"])
        # rows where Ab31 actually ran (template_unrefined rows are exact ties by construction and are excluded)
        summary["refine_effect_refined_rows_only"] = paired_effect(
            df.loc[refined_mask, "pre_abs_err"], df.loc[refined_mask, "ref_abs_err"]
        )
        summary["refine_effect_refined_rows_only"]["scorer"] = "fold-matched, rows with refined_cif_source in {clash_relieved, raw}"
        summary["refine_effect_refined_rows_only_ensemble_ref"] = paired_effect(
            df.loc[refined_mask, "pre_abs_err"], df.loc[refined_mask, "ref_ens_abs_err"]
        )
        # does clash relief itself change the property score? (|y_hat(relieved) - y*| - |y_hat(raw) - y*|)
        rel = df["ref_raw_y_hat"].notna() & df["ref_y_hat"].notna()
        summary["relief_effect"] = paired_effect(df.loc[rel, "ref_raw_abs_err"], df.loc[rel, "ref_abs_err"])
        summary["relief_effect"]["mean_abs_dy_hat"] = (
            float((df.loc[rel, "ref_y_hat"] - df.loc[rel, "ref_raw_y_hat"]).abs().mean()) if rel.any() else None
        )
        summary["relief_effect"]["note"] = (
            "delta = |y_hat(relieved) - y*| - |y_hat(raw Ab31 output) - y*| on rows where relief changed the CIF; "
            "~0 means relief does not drive the reported property numbers"
        )
        summary["surrogate"]["eval_models"] = sur.use if sur.use else list(range(len(sur.models)))
    else:
        summary["surrogate"] = None
        summary["pre"]["property"] = summary["ref"]["property"] = "not computed (no --eval-prop)"

    out_csv = args.out_csv or (bridge / "e2e_eval.csv")
    out_json = args.out_json or (bridge / "e2e_eval.json")
    df.to_csv(out_csv, index=False)
    out_json.write_text(json.dumps(summary, indent=2))
    es = bridge / "e2e_summary.json"
    try:
        merged = json.loads(es.read_text()) if es.is_file() else {}
        merged["e2e_eval"] = summary
        es.write_text(json.dumps(merged, indent=2))
    except Exception as e:
        print(f"WARN: could not merge into {es}: {e}", flush=True)
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_csv} {out_json} (+ e2e_summary.json[e2e_eval])", flush=True)


if __name__ == "__main__":
    main()
