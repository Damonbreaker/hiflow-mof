#!/usr/bin/env python3
"""Sprint-2 CrystalFlow/CDVAE-style diagnostics from pulled Flagship + uma_scaled_60 artifacts."""
from __future__ import annotations

import json
import math
import re
import statistics as stats
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import icml_fig_style as S  # noqa: E402
from icml_fig_style import CORAL, INK, NAVY, NAVY_L, SLATE, SLATE_L, TEAL, TEAL_L, plt, save, style_axes  # noqa: E402
from run_icml_baselines import bootstrap_ci, bootstrap_r, canon_key, canon_str, split_recipe  # noqa: E402

ABL29 = ROOT / "ablation_29_arc_moformer_jepa" / "labels"
ABL30 = ROOT / "ablation_30_dual_enc_jepa" / "results"
BRIDGE = ABL30 / "assemble_bridge_co2_wc_ms3all_n64"
OUT = HERE / "sprint2_out"
FIG_OUT = ROOT / "paper" / "icml2027" / "image"
BASE_ICML = HERE / "icml_baselines"
STRICT_JSON = BRIDGE / "strict_novel_control.json"
ARC_ZIP = Path("/media/user/New/Jatin/phd/obj1/ARCMOF_20230516.zip")
COV_CACHE = OUT / "cov_crystalnn_magpie.json"
PARITY_SENTINEL = OUT / "owns_fig1_parity_and_controls"

Y_BINS = [(0.0, 0.5), (0.5, 1.2), (1.2, 2.2), (2.2, math.inf)]
Y_BIN_LABS = ["low", "medium", "high", "extreme"]
COV_THRESH = 0.4  # CDVAE-style combined fingerprint distance (default reporting threshold)
COV_DELTAS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)


def _load_candidates() -> pd.DataFrame:
    paths = sorted(ABL30.glob("pred_cfm_noise_co2_wc_ms3all_n64.shard*candidates.csv"))
    if not paths:
        paths = [ABL30 / "pred_cfm_noise_co2_wc_ms3all_n64_candidates.csv"]
    return pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)


def funnel_metrics(cand: pd.DataFrame) -> dict:
    gs = json.loads((ABL30 / "pred_cfm_noise_co2_wc_ms3all_n64_gen_stats.json").read_text())
    n_q, n_s = int(gs["n_queries"]), int(gs["n_samples"])
    total_draws = n_q * n_s
    train_draws = novel_draws = invalid_draws = unlisted_assumed_train = 0
    for _, g in cand.groupby("query_id"):
        ns = int(g["n_samples"].iloc[0])
        for _, r in g.iterrows():
            v = int(r["votes"])
            if int(r.get("is_valid", 1)) == 0:
                invalid_draws += v
            elif int(r["is_novel"]) == 0:
                train_draws += v
            else:
                novel_draws += v
        rem = ns - int(g["votes"].astype(int).sum())
        if rem > 0:
            train_draws += rem
            unlisted_assumed_train += rem
    unique = cand.drop_duplicates(["query_id", "pred_mofid"])
    n_unique = len(unique)
    n_train_unique = int((unique["is_novel"] == 0).sum())
    return {
        "total_draws": total_draws,
        "token_valid_draws": int(round(float(gs["mean_valid_sample_frac"]) * total_draws)),
        "draw_level_train_draws": int(train_draws),
        "draw_level_novel_draws": int(novel_draws),
        "draw_level_invalid_draws": int(invalid_draws),
        "draw_level_unlisted_per_query_assumed_train": int(unlisted_assumed_train),
        "draw_level_train_mem_rate": float(train_draws / total_draws),
        "draw_level_train_mem_note": (
            "Candidates CSV logs unique kept recipes with vote counts (Σ votes ≈ 31k, not 320k); "
            "for each query the remaining 64−Σvotes unlogged draws are assigned to train memorization."
        ),
        "unique_candidate_rows": n_unique,
        "unique_candidate_train_rate": n_train_unique / max(n_unique, 1),
        "unique_candidate_train_rate_audit": float(1.0 - float(gs["mean_novel_cands"]) / float(gs["mean_unique_cands"])),
        "gen_stats_mean_unique_per_query": float(gs["mean_unique_cands"]),
    }


def load_strict_panel() -> pd.DataFrame:
    e2e = pd.read_csv(BRIDGE / "e2e_eval.csv")
    nov = pd.read_csv(BRIDGE / "full_arc_novelty_recipes.csv")
    strict_rec = set(nov.loc[nov["in_full_arc_strict"] == False, "recipe_canonical"].astype(str))  # noqa: E712
    e2e["query_id"] = e2e["query_id"].astype(str)
    y_col, hat = "y_star", "pre_y_hat"
    rows = []
    for _, r in e2e.iterrows():
        sp = split_recipe(str(r.get("pred_mofid", "")))
        if not sp:
            continue
        ck = canon_str(*sp)
        if ck not in strict_rec:
            continue
        rows.append(
            {
                "query_id": r["query_id"],
                "y": float(r[y_col]),
                "y_hat": float(r[hat]),
                "recipe_canonical": ck,
                "abs_err": abs(float(r[hat]) - float(r[y_col])),
            }
        )
    return pd.DataFrame(rows)


def recipe_cluster_bootstrap(df: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    by_rec = df.groupby("recipe_canonical").agg(y=("y", "mean"), y_hat=("y_hat", "mean"))
    recipes = by_rec.index.to_numpy()
    medians_mae, medians_r = [], []
    for _ in range(n_boot):
        pick = rng.choice(recipes, size=len(recipes), replace=True)
        sub = by_rec.loc[pick]
        ys, yh = sub["y"].to_numpy(float), sub["y_hat"].to_numpy(float)
        medians_mae.append(float(np.mean(np.abs(yh - ys))))
        if len(ys) > 2 and np.std(ys) > 1e-9 and np.std(yh) > 1e-9:
            medians_r.append(float(np.corrcoef(ys, yh)[0, 1]))
    row_mae, row_lo, row_hi = bootstrap_ci(np.abs(df["y_hat"].to_numpy() - df["y"].to_numpy()))
    row_r, row_rlo, row_rhi = bootstrap_r(df["y"].to_numpy(), df["y_hat"].to_numpy())
    mae_arr = np.array(medians_mae)
    r_arr = np.array([x for x in medians_r if math.isfinite(x)])
    return {
        "n_rows": int(len(df)),
        "n_recipes": int(df["recipe_canonical"].nunique()),
        "row_level": {"mae": row_mae, "mae_ci95": [row_lo, row_hi], "r": row_r, "r_ci95": [row_rlo, row_rhi]},
        "recipe_cluster": {
            "mae_median": float(np.median(mae_arr)),
            "mae_ci95": [float(np.percentile(mae_arr, 2.5)), float(np.percentile(mae_arr, 97.5))],
            "r_median": float(np.median(r_arr)) if len(r_arr) else float("nan"),
            "r_ci95": [float(np.percentile(r_arr, 2.5)), float(np.percentile(r_arr, 97.5))] if len(r_arr) else None,
        },
    }


def y_quartile_stats(df: pd.DataFrame) -> dict:
    qs = np.quantile(df["y"], [0.25, 0.5, 0.75])
    out = {"quartile_edges": [float(x) for x in qs]}
    for qi, (lo, hi) in enumerate(
        [(df["y"].min(), qs[0]), (qs[0], qs[1]), (qs[1], qs[2]), (qs[2], df["y"].max())]
    ):
        sub = df[(df["y"] >= lo) & (df["y"] <= hi if qi == 3 else df["y"] < hi)]
        if sub.empty:
            continue
        mae = float(np.mean(np.abs(sub["y_hat"] - sub["y"])))
        r = float(np.corrcoef(sub["y"], sub["y_hat"])[0, 1]) if len(sub) > 2 else float("nan")
        out[f"Q{qi+1}"] = {"n": int(len(sub)), "mae": mae, "r": r, "y_range": [float(lo), float(hi)]}
    return out


def load_control_panels(strict_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per strict-novel row: HiFlow + control arms for parity panel (c)."""
    ctrl = pd.read_csv(BRIDGE / "recipe_stage_control_queries.csv")
    ctrl["query_id"] = ctrl["query_id"].astype(str)
    base = strict_df.merge(ctrl, on="query_id", how="left", suffixes=("", "_ctrl"))
    tm = float(json.loads(STRICT_JSON.read_text())["train_mean_y"]) if STRICT_JSON.is_file() else float("nan")

    def pack(y_hat_col: str) -> pd.DataFrame:
        sub = base.copy()
        sub["y_hat"] = pd.to_numeric(sub[y_hat_col], errors="coerce")
        sub["abs_err"] = (sub["y_hat"] - sub["y"]).abs()
        return sub.dropna(subset=["y_hat"])

    return {
        "HiFlow": base,
        "same_query_redraw": pack("C_query_mean"),
        "random_buildable": pack("C_global_mean"),
        "training_mean": base.assign(y_hat=tm, abs_err=(tm - base["y"]).abs()),
    }


def tail_success_rates(panels: dict[str, pd.DataFrame], e2e: pd.DataFrame, train_mean: float) -> dict:
    """SR5/SR10/SR15 on top-capacity test queries (by y*), CDVAE-style relative error gate."""
    y_by_q = e2e.groupby("query_id")["y_star"].first()
    # CDVAE tail: SR5 = top 5% (95th pct, strictest), SR10 = top 10%, SR15 = top 15%
    tail_specs = (("SR5", 0.95), ("SR10", 0.90), ("SR15", 0.85))
    yvals = y_by_q.to_numpy(float)

    def sr_for_tail(thr: float, arm_df: pd.DataFrame) -> dict:
        hi_q = set(y_by_q[y_by_q >= thr].index.astype(str))
        sub = arm_df[arm_df["query_id"].isin(hi_q)]
        if sub.empty:
            return {"n": 0, "sr": float("nan")}
        gate = np.maximum(0.15, 0.15 * sub["y"].to_numpy(float))
        ok = (sub["abs_err"].to_numpy(float) <= gate).mean()
        return {"n": int(len(sub)), "sr": float(ok)}

    out: dict = {"convention": "SRk = top k% of test queries by y* (quantile 1-k/100)"}
    for pname, q in tail_specs:
        thr = float(np.quantile(yvals, q))
        out[pname] = {"y_threshold": thr, "quantile": q}
        for name, adf in panels.items():
            out[pname][name] = sr_for_tail(thr, adf)
    out["train_mean_mae_all_queries"] = float(np.mean(np.abs(e2e["y_star"] - train_mean)))
    return out


def quartile_by_arm(panels: dict[str, pd.DataFrame]) -> dict:
    ref = panels["HiFlow"]
    edges = np.quantile(ref["y"].to_numpy(float), [0.25, 0.5, 0.75])
    out = {}
    for arm, adf in panels.items():
        ys = adf["y"].to_numpy(float)
        yh = adf["y_hat"].to_numpy(float)
        arm_q = {}
        for qi in range(4):
            lo = ys.min() if qi == 0 else edges[qi - 1]
            hi = ys.max() if qi == 3 else edges[qi]
            m = (ys >= lo) & (ys <= hi if qi == 3 else ys < hi)
            if not m.any():
                continue
            suby, subh = ys[m], yh[m]
            arm_q[f"Q{qi+1}"] = {
                "n": int(m.sum()),
                "mae": float(np.mean(np.abs(subh - suby))),
                "r": float(np.corrcoef(suby, subh)[0, 1]) if m.sum() > 2 else float("nan"),
            }
        out[arm] = arm_q
    return out


def _resolve_cif(path: str | Path) -> Path | None:
    p = Path(path)
    if p.is_file():
        return p
    s = str(path)
    if "assemble_bridge_co2_wc_ms3all_n64" in s:
        rel = s.split("assemble_bridge_co2_wc_ms3all_n64/", 1)[-1]
        local = BRIDGE / rel
        if local.is_file():
            return local
    if "uma_scaled_60" in s:
        rel = Path(s).name
        for stem in ("shcf_cifs", "hardflow_cifs"):
            cand = BASE_ICML / "uma_scaled_60" / stem / rel
            if cand.is_file():
                return cand
    return None


def sample_arc_cifs(n: int, seed: int = 0) -> list[Path]:
    import zipfile

    out_dir = HERE / "icml_baselines" / "_arc_cif_cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not ARC_ZIP.is_file():
        return []
    with zipfile.ZipFile(ARC_ZIP) as zf:
        names = [nm for nm in zf.namelist() if nm.lower().endswith(".cif")]
        rng = np.random.default_rng(seed)
        pick = rng.choice(names, size=min(n, len(names)), replace=False)
        paths = []
        for i, name in enumerate(pick):
            dst = out_dir / f"arc_{i:04d}.cif"
            if not dst.is_file():
                dst.write_bytes(zf.read(name))
            paths.append(dst)
        return paths


def _cov_feat_vector(cif: Path, ep, cnn) -> np.ndarray | None:
    from pymatgen.core import Structure

    try:
        s = Structure.from_file(str(cif))
    except Exception:
        return None
    comp = np.nan_to_num(np.array(ep.featurize(s.composition), dtype=float), nan=0.0)
    site_fps = []
    for i in range(min(len(s), 40)):
        try:
            site_fps.append(np.nan_to_num(np.array(cnn.featurize(s, i), dtype=float), nan=0.0))
        except Exception:
            continue
    struct = np.mean(site_fps, axis=0) if site_fps else np.zeros(61)
    v = np.concatenate([comp, struct])
    n = np.linalg.norm(v)
    return v / (n + 1e-12)


_WORKER_EP = _WORKER_CNN = None


def _cov_worker_init() -> None:
    global _WORKER_EP, _WORKER_CNN
    from matminer.featurizers.composition.composite import ElementProperty
    from matminer.featurizers.site import CrystalNNFingerprint

    _WORKER_EP = ElementProperty.from_preset("magpie")
    _WORKER_CNN = CrystalNNFingerprint.from_preset("ops", distance_cutoffs=None, x_diff_weight=0)


def _cov_worker_feat(path_str: str) -> tuple[str, np.ndarray | None]:
    return path_str, _cov_feat_vector(Path(path_str), _WORKER_EP, _WORKER_CNN)


def _cov_featurize_paths(cifs: list[Path], cache_key: str) -> list[np.ndarray]:
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed

    cache_path = OUT / f"cov_feats_{cache_key}.pkl"
    cached: dict[str, np.ndarray] = {}
    if cache_path.is_file():
        cached = pickle.loads(cache_path.read_bytes())
    todo = [str(p.resolve()) for p in cifs if str(p.resolve()) not in cached]
    if todo:
        n_workers = min(8, max(1, len(todo)))
        print(f"COV cache {cache_key}: featurizing {len(todo)} structures ({n_workers} workers)...", flush=True)
        done = 0
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_cov_worker_init) as ex:
            futs = {ex.submit(_cov_worker_feat, s): s for s in todo}
            for fut in as_completed(futs):
                key, fv = fut.result()
                if fv is not None:
                    cached[key] = fv
                done += 1
                if done % 50 == 0:
                    cache_path.write_bytes(pickle.dumps(cached))
                    print(f"  {cache_key}: {done}/{len(todo)}", flush=True)
        cache_path.write_bytes(pickle.dumps(cached))
    return [cached[str(p.resolve())] for p in cifs if str(p.resolve()) in cached]


def _cov_from_mats(gmat: np.ndarray, rmat: np.ndarray) -> dict:
    d_gr = np.linalg.norm(gmat[:, None, :] - rmat[None, :, :], axis=2)
    nn_g2r = np.min(d_gr, axis=1)
    nn_r2g = np.min(d_gr, axis=0)
    sweep = {}
    for delta in COV_DELTAS:
        sweep[str(delta)] = {
            "cov_r": float(np.mean(nn_r2g < delta)),
            "cov_p": float(np.mean(nn_g2r < delta)),
        }
    at_default = sweep.get(str(COV_THRESH), sweep[str(COV_DELTAS[-1])])
    return {
        "cov_r": at_default["cov_r"],
        "cov_p": at_default["cov_p"],
        "n_gen": int(len(gmat)),
        "n_ref": int(len(rmat)),
        "threshold": COV_THRESH,
        "nn_gen_to_ref_median": float(np.median(nn_g2r)),
        "nn_gen_to_ref_p90": float(np.percentile(nn_g2r, 90)),
        "nn_ref_to_gen_median": float(np.median(nn_r2g)),
        "nn_ref_to_gen_p90": float(np.percentile(nn_r2g, 90)),
        "threshold_sweep": sweep,
    }


def _cov_pair(gen_cifs: list[Path], ref_cifs: list[Path], *, gen_key: str, ref_key: str) -> dict:
    g = _cov_featurize_paths(gen_cifs, gen_key)
    r = _cov_featurize_paths(ref_cifs, ref_key)
    if not g or not r:
        return {
            "cov_r": float("nan"),
            "cov_p": float("nan"),
            "n_gen": len(g),
            "n_ref": len(r),
            "threshold": COV_THRESH,
            "threshold_sweep": {},
        }
    return _cov_from_mats(np.stack(g), np.stack(r))


def cov_metrics(gen_cifs: list[Path], test_cifs: list[Path], arc_cifs: list[Path]) -> dict:
    """CDVAE COV-R/P from cached fingerprints + distance threshold sweep."""
    try:
        import pymatgen  # noqa: F401
        import matminer  # noqa: F401
    except ImportError as e:
        return {"error": str(e), "skipped": True}
    res = {
        "vs_held_out_test": _cov_pair(gen_cifs, test_cifs, gen_key="gen524", ref_key="test5k"),
        "vs_arc_mof_n500": _cov_pair(gen_cifs, arc_cifs, gen_key="gen524", ref_key="arc500"),
        "threshold_deltas": list(COV_DELTAS),
        "default_threshold": COV_THRESH,
    }
    COV_CACHE.write_text(json.dumps(res, indent=2))
    return res


def pick_cifs_for_cov(strict_df: pd.DataFrame, e2e: pd.DataFrame) -> tuple[list[Path], list[Path], list[Path]]:
    pormake = BRIDGE / "pormake_cifs"
    rep: dict[str, Path] = {}
    for _, r in strict_df.drop_duplicates("recipe_canonical").iterrows():
        cif = pormake / f"{r['query_id']}.cif"
        if cif.is_file():
            rep[r["recipe_canonical"]] = cif
    gen = list(rep.values())
    test = []
    for qid in e2e["query_id"].astype(str).unique():
        p = pormake / f"{qid}.cif"
        if p.is_file():
            test.append(p)
    arc = sample_arc_cifs(500, seed=0)
    return gen, test, arc


def uma_paired_stats() -> dict:
    rows = []
    for sh in sorted((BASE_ICML / "uma_scaled_60").glob("shard_*.jsonl")):
        for line in sh.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    by_q = {}
    for r in rows:
        by_q.setdefault(r["query_id"], {})[r["arm"]] = r
    deltas = []
    for qid, arms in by_q.items():
        if "as_assembled" in arms and "shcf" in arms:
            deltas.append(
                float(arms["shcf"]["max_force_initial"]) - float(arms["as_assembled"]["max_force_initial"])
            )
    deltas = np.array(deltas, float)
    from scipy import stats as sps

    wins = int(np.sum(deltas < 0))
    n = len(deltas)
    stat, p = sps.wilcoxon(deltas) if n else (float("nan"), float("nan"))
    return {
        "n": n,
        "paired_median_delta_F0": float(np.median(deltas)),
        "iqr": [float(np.percentile(deltas, 25)), float(np.percentile(deltas, 75))],
        "wins": wins,
        "win_rate": wins / max(n, 1),
        "wilcoxon_p": float(p),
        "deltas": deltas.tolist(),
    }


def _pormake_build_wall_from_assembly() -> dict:
    """PORMake 3D build times: denovo_results_all.jsonl (one row per assembly_log de novo attempt)."""
    jsonl = BRIDGE / "pormake_denovo" / "denovo_results_all.jsonl"
    rows = [json.loads(ln) for ln in jsonl.read_text().splitlines() if ln.strip()] if jsonl.is_file() else []
    secs = [float(r.get("sec", 0.0)) for r in rows]
    secs_ok = [float(r.get("sec", 0.0)) for r in rows if r.get("ok")]
    log = pd.read_csv(BRIDGE / "assembly_log.csv")
    return {
        "wall_s_total_all_attempts": float(sum(secs)),
        "wall_s_total_ok_builds": float(sum(secs_ok)),
        "n_attempts_jsonl": int(len(rows)),
        "n_ok_builds_jsonl": int(sum(1 for r in rows if r.get("ok"))),
        "sec_median_per_attempt": float(np.median(secs)) if secs else float("nan"),
        "sec_median_ok": float(np.median(secs_ok)) if secs_ok else float("nan"),
        "assembly_log_queries": int(len(log)),
        "assembly_log_denovo_selected_queries": int((log["match"] == "denovo").sum()),
        "assembly_log_sum_n_denovo_built": int(log["n_denovo_built"].sum()),
    }


def latency_table() -> dict:
    import re

    nfe = json.loads((BASE_ICML / "ablation_nfe_sweep_stage1.json").read_text())
    ms20 = next(a["ms_per_query"] for a in nfe["arms"] if a["n_steps"] == 20)
    ms50 = next(a["ms_per_query"] for a in nfe["arms"] if a["n_steps"] == 50)
    ms25 = float(ms20 + (ms50 - ms20) * (25 - 20) / (50 - 20))
    metrics = json.loads((BRIDGE / "assembly_metrics.json").read_text())
    sel = metrics["candidate_selection"]
    precheck_sec = float(sel["precheck"]["sec"])
    n_denovo_unique = int(sel["n_denovo_built_recipes"])
    n_queries = int(metrics.get("total_queries", sel.get("n_queries", 5000)))
    pormake_build = _pormake_build_wall_from_assembly()
    shcf_wall = 0.0
    for log in BRIDGE.glob("ab32_refine_shard*/refine.log"):
        hits = re.findall(r"\((\d+)s\)", log.read_text(errors="ignore"))
        if hits:
            shcf_wall += int(hits[-1])
    shcf_per_denovo = shcf_wall / max(n_denovo_unique, 1)
    shcf_per_query_amortized = shcf_wall / max(n_queries, 1)
    uma_secs = []
    for sh in sorted((BASE_ICML / "uma_scaled_60").glob("shard_*.jsonl")):
        for line in sh.read_text().splitlines():
            o = json.loads(line)
            if o.get("arm") == "shcf":
                uma_secs.append(float(o.get("sec", 0)))
    hf = json.loads((BASE_ICML / "ablation_hardflow_ab32.json").read_text())
    shcf_hf = float(next(a for a in hf["arms"] if a["arm"] == "hardflow_tstart_0.50")["sec_per_structure"])
    baselines = json.loads((BASE_ICML / "run_5k/baselines_summary.json").read_text())
    stage2_s_per_query = precheck_sec / float(n_queries)
    return {
        "HiFlow_stage1_lrf_ard_ms_per_query_S25_interp": ms25,
        "HiFlow_stage2_precheck_wall_s_total": precheck_sec,
        "HiFlow_stage2_precheck_ms_per_query_amortized": stage2_s_per_query * 1000.0,
        "HiFlow_stage2b_pormake_3d_build": pormake_build,
        "HiFlow_stage3_shcf_wall_s_total_flagship_denovo": shcf_wall,
        "HiFlow_stage3_shcf_n_denovo_unique_recipes": n_denovo_unique,
        "HiFlow_stage3_shcf_s_per_denovo_structure": shcf_per_denovo,
        "HiFlow_stage3_shcf_s_per_query_amortized_5k": shcf_per_query_amortized,
        "HiFlow_stage3_shcf_hardflow_extra_s_n500": shcf_hf - float(next(a for a in hf["arms"] if a["arm"] == "nominal")["sec_per_structure"]),
        "uma_n60_panel_shcf_relax_sec_median": float(np.median(uma_secs)) if uma_secs else None,
        "baselines_sec_per_query": {m["method"]: m.get("sec_per_query") for m in baselines["methods"]},
        "notes": [
            "Stage 1 ms/query linearly interpolated from NFE sweep (S=20–50) at Flagship S=25; no per-query LRF log in bridge.",
            f"Stage 2 pre-check wall {precheck_sec}s over {n_queries:,} queries ({stage2_s_per_query*1000:.1f} ms/query).",
            f"PORMake 3D build wall sums denovo_results_all.jsonl (companion to assembly_log.csv): "
            f"{pormake_build['wall_s_total_ok_builds']:.1f}s over {n_denovo_unique} unique de novo recipes built.",
            f"Stage 3 SHCF wall {shcf_wall}s / {n_denovo_unique} unique de novo structures = {shcf_per_denovo:.2f} s/struct; "
            f"{shcf_wall}/{n_queries} = {shcf_per_query_amortized:.2f} s/query amortized.",
        ],
    }


# ---------- figures ----------
def fig_parity_new(strict_df: pd.DataFrame, train_y: pd.Series, panels: dict[str, pd.DataFrame], q_by_arm: dict) -> None:
    from scipy import stats as sps

    ys = strict_df["y"].to_numpy(float)
    yh = strict_df["y_hat"].to_numpy(float)
    mae = float(np.mean(np.abs(yh - ys)))
    r = float(np.corrcoef(ys, yh)[0, 1])
    rho = float(sps.spearmanr(ys, yh).statistic)

    fig = plt.figure(figsize=(S.TXT_W, 2.85))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.0], left=0.08, right=0.98, top=0.88, bottom=0.16, wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])
    hb = ax.hexbin(ys, yh, gridsize=32, cmap="Blues", mincnt=1, linewidths=0)
    lim = max(ys.max(), yh.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=CORAL, lw=1.2, zorder=4)
    ax.set_xlabel(r"Target $y^{\star}$ (mmol/g)")
    ax.set_ylabel(r"OOF $\hat{y}$ (mmol/g)")
    ax.set_title(f"MAE={mae:.3f}, $r$={r:.3f}, $\\rho$={rho:.3f}", fontsize=S.FS_NOTE)
    S.panel_title(ax, f"(a) Strict-novel parity ($n$={len(strict_df)})")
    style_axes(ax)

    bx = fig.add_subplot(gs[0, 1])
    train_vals = train_y.dropna().to_numpy(float)
    for lo, hi, lab, c in zip([b[0] for b in Y_BINS], [b[1] for b in Y_BINS], Y_BIN_LABS, [SLATE_L, TEAL_L, NAVY_L, NAVY]):
        mask = (ys >= lo) & (ys < hi)
        if not mask.any():
            continue
        bx.hist(yh[mask], bins=22, density=True, alpha=0.55, color=c, label=lab)
    bx.hist(train_vals, bins=30, density=True, histtype="step", color=SLATE, lw=1.2, label="train prior")
    bx.set_xlabel(r"$\hat{y}$ (mmol/g)")
    S.panel_title(bx, "(b) Target-conditioned $\\hat{y}$")
    bx.legend(fontsize=S.FS_NOTE - 0.5, frameon=False)
    style_axes(bx, "y")

    cx = fig.add_subplot(gs[0, 2])
    labels = ["Q1", "Q2", "Q3", "Q4"]
    x = np.arange(4)
    arm_style = {
        "HiFlow": (NAVY, 0.0),
        "same_query_redraw": (TEAL, 0.22),
        "random_buildable": (CORAL, 0.44),
        "training_mean": (SLATE, 0.66),
    }
    w = 0.18
    cx2 = cx.twinx()
    for arm, (col, off) in arm_style.items():
        aq = q_by_arm.get(arm, {})
        mae = [aq.get(f"Q{i+1}", {}).get("mae", float("nan")) for i in range(4)]
        rr = [aq.get(f"Q{i+1}", {}).get("r", float("nan")) for i in range(4)]
        cx.bar(x + off - 0.33, mae, w, color=col, alpha=0.85, label=arm.replace("_", " "))
        cx2.plot(x + off - 0.33, rr, color=col, marker="o", lw=0.9, linestyle="--", alpha=0.9)
    cx.set_xticks(x, labels)
    cx.set_ylabel("MAE")
    cx2.set_ylabel("$r$")
    cx2.set_ylim(-0.15, 0.85)
    S.panel_title(cx, "(c) Quartile MAE / $r$ by arm")
    cx.legend(fontsize=S.FS_NOTE - 1.0, loc="upper left", frameon=False)
    style_axes(cx, "y")
    save(fig, FIG_OUT / "fig1_parity_and_controls")


def fig_uma_delta(uma: dict) -> None:
    hf = json.loads((BASE_ICML / "ablation_hardflow_ab32.json").read_text())
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.TXT_W, 2.45), gridspec_kw=dict(left=0.08, right=0.96, top=0.86, bottom=0.18, wspace=0.28))
    d = np.array(uma["deltas"], float)
    ax.hist(d, bins=18, color=NAVY_L, edgecolor="white")
    ax.axvline(0, color=INK, lw=0.8)
    ax.axvline(uma["paired_median_delta_F0"], color=NAVY, lw=1.4, ls="--")
    ax.set_xlabel(r"$\Delta F_0 = F_0^{\mathrm{SHCF}} - F_0^{\mathrm{PORMake}}$ (eV/Å)")
    ax.set_ylabel("Count")
    S.panel_title(ax, f"(a) Paired $\\Delta F_0$ ($n$={uma['n']})")
    ax.text(0.03, 0.97, f"median={uma['paired_median_delta_F0']:.2f}\n{uma['wins']}/{uma['n']} wins\n$p$={uma['wilcoxon_p']:.2e}",
            transform=ax.transAxes, va="top", fontsize=S.FS_NOTE, color=NAVY)
    style_axes(ax, "y")

    arms = [a for a in hf["arms"] if a["arm"].startswith("hardflow") or a["arm"] == "nominal"]
    labs = [a["arm"].replace("hardflow_tstart_", "$t_s$=") for a in arms]
    v85 = [a["valid_0.85A_pct"] for a in arms]
    bx.bar(range(len(arms)), v85, color=TEAL)
    bx.set_xticks(range(len(arms)), [l.replace("nominal", "nom.") for l in labs], rotation=20, ha="right", fontsize=S.FS_NOTE)
    bx.set_ylabel(r"$\geq 0.85$ Å validity (%)")
    S.panel_title(bx, "(b) HardFlow $t_{\\mathrm{start}}$ sensitivity")
    style_axes(bx, "y")
    save(fig, FIG_OUT / "fig3_uma_3way_comparison")


def fig_showcase_highcap(uma: dict, strict_df: pd.DataFrame, e2e: pd.DataFrame) -> None:
    import viz_crystal as vc

    e2e = e2e.copy()
    e2e["query_id"] = e2e["query_id"].astype(str)
    shards = {}
    for line in (BASE_ICML / "uma_scaled_60/shard_00.jsonl").read_text().splitlines():
        o = json.loads(line)
        shards.setdefault(o["query_id"], {})[o["arm"]] = o
    for sh in sorted((BASE_ICML / "uma_scaled_60").glob("shard_*.jsonl")):
        for line in sh.read_text().splitlines():
            o = json.loads(line)
            shards.setdefault(o["query_id"], {}).update({o["arm"]: o})

    picks = []
    for qid, arms in shards.items():
        if "as_assembled" not in arms or "shcf" not in arms:
            continue
        row = e2e[e2e["query_id"] == qid]
        if row.empty:
            continue
        ystar = float(row["y_star"].iloc[0])
        if ystar < 2.2:
            continue
        f0a = float(arms["as_assembled"]["max_force_initial"])
        f0s = float(arms["shcf"]["max_force_initial"])
        if f0s >= f0a:
            continue
        picks.append((f0a - f0s, qid, ystar, float(row["pre_y_hat"].iloc[0]), f0a, f0s, arms))
    picks = sorted(picks, reverse=True)[:4]
    if len(picks) < 4:
        picks = picks[: len(picks)]

    W, ncol = S.TXT_W, 2
    nrows = max(len(picks), 1)
    fig = plt.figure(figsize=(W, 2.1 * nrows), facecolor="white")
    for i, (_, qid, ystar, yhat, f0a, f0s, arms) in enumerate(picks):
        for j, (arm, title) in enumerate((("as_assembled", "PORMake"), ("shcf", "SHCF"))):
            ax = fig.add_subplot(nrows, ncol, i * ncol + j + 1, projection="3d")
            if arm == "as_assembled":
                src = _resolve_cif(arms[arm]["src"]) or (BRIDGE / "pormake_cifs" / f"{qid}.cif")
            else:
                src = _resolve_cif(arms[arm]["src"]) or (BASE_ICML / "uma_scaled_60/shcf_cifs" / f"{qid}__shcf.cif")
            at = vc.load_atoms(src)
            vc.draw_structure_intracell(ax, at, bond_mult=1.25)
            sp = split_recipe(str(e2e[e2e.query_id == qid]["pred_mofid"].iloc[0]))
            topo = sp[2] if sp else "?"
            dmin = arms[arm].get("min_dist_initial", float("nan"))
            ax.set_title(title, fontsize=S.FS_NOTE, fontweight="bold")
            fig.text((j + 0.5) / ncol, 1 - (i + 0.92) / nrows,
                     f"{qid[:28]}… | topo {topo} | $y^\\star$={ystar:.2f} | $\\hat y$={yhat:.2f} | "
                     f"$F_0$ {f0a:.1f}$\\rightarrow${f0s:.1f} | $d_\\min$={dmin:.3f} Å",
                     ha="center", fontsize=6.5, color=INK)
    save(fig, FIG_OUT / "fig4_ablation_structures", pad_inches=0.05)


def write_summary_md(blob: dict) -> None:
    path = ROOT.parent / "audit" / "sprint2_metrics_summary.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = blob["funnel"]
    b = blob["bootstrap"]
    lines = [
        "# Sprint 2 diagnostics summary\n",
        f"- Draw-level train memorization (320k draws): **{100*f['draw_level_train_mem_rate']:.2f}%** "
        f"({f['draw_level_train_draws']:,} / {f['total_draws']:,}); unique-candidate pool: "
        f"{100*f['unique_candidate_train_rate']:.2f}% train recipes.\n",
        f"- Strict-novel row MAE {b['row_level']['mae']:.3f} [{b['row_level']['mae_ci95'][0]:.3f}, {b['row_level']['mae_ci95'][1]:.3f}]; "
        f"recipe-cluster bootstrap MAE {b['recipe_cluster']['mae_median']:.3f} "
        f"[{b['recipe_cluster']['mae_ci95'][0]:.3f}, {b['recipe_cluster']['mae_ci95'][1]:.3f}].\n",
        f"- UMA n={blob['uma_n60']['n']} paired ΔF₀ median **{blob['uma_n60']['paired_median_delta_F0']:.3f}** eV/Å; "
        f"{blob['uma_n60']['wins']}/{blob['uma_n60']['n']} wins (p={blob['uma_n60']['wilcoxon_p']:.2e}).\n",
    ]
    ts = blob["tail_sr"]
    lines.append(
        f"- Tail SR (CDVAE top 5/10/15%): HiFlow "
        f"{100*ts['SR5']['HiFlow']['sr']:.1f}% / {100*ts['SR10']['HiFlow']['sr']:.1f}% / {100*ts['SR15']['HiFlow']['sr']:.1f}%.\n"
    )
    cov = blob["coverage"].get("vs_arc_mof_n500", {})
    if cov.get("threshold_sweep"):
        s05 = cov["threshold_sweep"].get("0.05", {})
        lines.append(
            f"- COV vs ARC-500 at δ=0.05: COV-R {100*s05.get('cov_r', float('nan')):.1f}%, "
            f"median NN gen→ref {cov.get('nn_gen_to_ref_median', float('nan')):.4f}.\n"
        )
    lines.extend(
        [
            "\n```json\n",
            json.dumps(blob, indent=2)[:120000],
            "\n```\n",
        ]
    )
    path.write_text("".join(lines))


def main() -> int:
    S.setup()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)

    cand = _load_candidates()
    funnel = funnel_metrics(cand)
    strict_df = load_strict_panel()
    e2e = pd.read_csv(BRIDGE / "e2e_eval.csv")
    train = pd.read_csv(ABL29 / "mofid_arc_co2_wc_train.csv")
    train_y = train["y"] if "y" in train.columns else train["co2_wc"]

    boot = recipe_cluster_bootstrap(strict_df)
    yq = y_quartile_stats(strict_df)
    panels = load_control_panels(strict_df)
    q_by_arm = quartile_by_arm(panels)
    sr = tail_success_rates(panels, e2e, float(train_y.mean()))
    uma = uma_paired_stats()
    latency = latency_table()

    fig_parity_new(strict_df, train_y, panels, q_by_arm)
    fig_uma_delta(uma)
    fig_showcase_highcap(uma, strict_df, e2e)
    PARITY_SENTINEL.write_text("fig1_parity_and_controls.pdf owned by generate_sprint2_diagnostics.py\n")

    gen_cifs, test_cifs, arc_cifs = pick_cifs_for_cov(strict_df, e2e)
    cov = cov_metrics(gen_cifs, test_cifs, arc_cifs)

    blob = {
        "funnel": funnel,
        "bootstrap": boot,
        "y_quartiles": yq,
        "quartile_by_arm": q_by_arm,
        "tail_sr": sr,
        "coverage": cov,
        "uma_n60": uma,
        "latency": latency,
    }
    (OUT / "sprint2_metrics.json").write_text(json.dumps(blob, indent=2))
    write_summary_md(blob)
    print("Wrote", OUT, "and figures to", FIG_OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())