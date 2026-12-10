#!/usr/bin/env python3
"""Ab30 predicted recipes → assemble CIF → optional Ab31 refine (--retrieve-by self).

Assembly backends:

  1. ``--assemble-mode pormake`` — de novo PORMake build for every recipe via ``pormake_denovo.py``
     (ARC codes → building blocks decomposed from ARC train CIFs, RCSR topology from pm.Database).
  2. ``--assemble-mode template`` — Ab28/29 PORMAKE slot: match ``metal;;linker;;topo``
     to train ARC recipes, load CIF from ``--arc-zip`` (ARCMOF) or overlapping ``--pool-cif``.
  3. ``auto`` (default) — recipes seen in train → exact train CIF; novel recipes → de novo PORMake,
     nearest-recipe template only if the de novo build fails.

``pormake_denovo.py`` runs in ``--pormake-python`` (its jax/pymatgen deps stay out of the torch env).

Writes:
  <out>/pormake_cifs/{safe_id}.cif
  <out>/ab31_queries.csv      # Ab31 refine --retrieve-by self (cif TEXT + y)
  <out>/assembly_log.csv
  <out>/e2e_summary.json
  <out>/assembly_metrics.json # alias of e2e_summary for older callers

  python assemble_and_refine.py \\
    --pred-csv results/pred_translator_co2_wc.csv \\
    --pool-mofid ../ablation_29.../labels/mofid_arc_co2_wc_train.csv \\
    --arc-zip /path/to/ARCMOF_20230516.zip \\
    --dedup-recipes --out-dir results/assemble_bridge --max-samples 50
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A31 = HERE.parent / "ablation_31_chunk_cfm"
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT))

from property_cloud import recipe_distance  # noqa: E402

DEFAULT_ARC_ZIP = Path("/media/user/New/Jatin/phd/obj1/ARCMOF_20230516.zip")


def _safe_stem(qid: str) -> str:
    s = str(qid).replace("/", "_").replace(" ", "_") or "row"
    if len(s) > 180:
        h = hashlib.md5(s.encode()).hexdigest()[:10]
        s = s[:160] + "_" + h
    return s


def _recipe_safe_id(mofid: str) -> str:
    """Stable short filename for a unique pred_mofid."""
    raw = str(mofid).replace("|", "_").replace(";;", "__").replace("/", "_")
    if len(raw) > 120:
        h = hashlib.md5(str(mofid).encode()).hexdigest()[:12]
        return f"r_{h}"
    return f"r_{raw}"


class ArcZipCifs:
    """Lazy stem→CIF lookup inside ARCMOF zip (Ab29 ``in_zip`` source)."""

    def __init__(self, zip_path: Path):
        self.zip_path = Path(zip_path)
        self._zf: zipfile.ZipFile | None = None
        self._by_stem: dict[str, str] | None = None

    def _ensure(self) -> None:
        if self._by_stem is not None:
            return
        self._zf = zipfile.ZipFile(self.zip_path)
        self._by_stem = {}
        for n in self._zf.namelist():
            if n.endswith(".cif"):
                self._by_stem[Path(n).stem] = n

    def get(self, material_id: str) -> str | None:
        self._ensure()
        assert self._zf is not None and self._by_stem is not None
        mid = str(material_id)
        name = self._by_stem.get(mid)
        if name is None and mid.endswith("_repeat"):
            name = self._by_stem.get(mid[: -len("_repeat")])
        if name is None:
            return None
        return self._zf.read(name).decode("utf-8", errors="replace")

    def close(self) -> None:
        if self._zf is not None:
            self._zf.close()
            self._zf = None


PORMAKE_BLOCKER = (
    "ARC codes (m2, o10, ...) are Boyd-Woo DB0 indices, not PORMake BB names (pm.Database ships N*/E*), "
    "so pm.Database().get_bb(code) can never resolve; de novo needs pormake_denovo.py's decomposed-BB library."
)


def pormake_status(py: str) -> dict:
    """Probe pormake in the (possibly separate) interpreter that will run pormake_denovo.py."""
    try:
        out = subprocess.run(
            [py, str(HERE / "pormake_denovo.py"), "--status"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        line = [l for l in out.stdout.splitlines() if l.strip().startswith("{")]
        if line:
            return {"python": py, **json.loads(line[-1])}
        return {"python": py, "importable": False, "error": (out.stderr or out.stdout)[-300:]}
    except Exception as e:
        return {"python": py, "importable": False, "error": f"{type(e).__name__}:{e}"}


def run_denovo(
    recipes: list[str],
    *,
    out_dir: Path,
    cif_dir: Path,
    py: str,
    pool_mofid: Path,
    arc_zip: Path,
    workers: int,
    max_donors: int,
    max_rmsd: float,
    min_dist_accept: float,
) -> dict[str, dict]:
    """recipe -> pormake_denovo.py result row (ok, error, out, natoms, min_dist, ...)."""
    dn_dir = out_dir / "pormake_denovo"
    dn_dir.mkdir(parents=True, exist_ok=True)
    jobs = dn_dir / "jobs.jsonl"
    with open(jobs, "w") as f:
        for rec in recipes:
            f.write(json.dumps({"recipe": rec, "out": str((cif_dir / f"{_recipe_safe_id(rec)}__denovo.cif").resolve())}) + "\n")
    cmd = [
        py, str(HERE / "pormake_denovo.py"),
        "--jobs", str(jobs), "--out-dir", str(dn_dir),
        "--pool-mofid", str(pool_mofid), "--arc-zip", str(arc_zip),
        "--workers", str(workers), "--max-donors", str(max_donors),
        "--max-rmsd", str(max_rmsd), "--min-dist-accept", str(min_dist_accept),
    ]
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(HERE))
    res_path = dn_dir / "denovo_results.jsonl"
    if rc != 0 or not res_path.is_file():
        print(f"  WARN pormake_denovo rc={rc}; all novel recipes fall back to template", flush=True)
        return {r: {"recipe": r, "ok": False, "error": f"denovo_rc{rc}"} for r in recipes}
    out = {}
    for line in res_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["recipe"]] = r
    return out


def run_precheck(
    recipes: list[str],
    *,
    out_dir: Path,
    py: str,
    pool_mofid: Path,
    arc_zip: Path,
    workers: int,
    max_donors: int,
    max_rmsd: float,
) -> dict[str, dict]:
    """Deterministic PORMake buildability pre-check (no build): recipe -> {ok, error, rmsd_max, ...}.

    Runs pormake_denovo.py --precheck, i.e. library lookup (metal fragment, linker consensus fragments), topology
    existence, CN match, node RMSD <= ``max_rmsd`` and every-code-used - everything that decides the ~half of
    attempts that used to fail deterministically - without the expensive geometric build. Shares the
    bb_frag_cache.pkl with the real build rounds. Returns {} on tool failure (caller then does NOT filter).
    """
    dn_dir = out_dir / "pormake_denovo"
    dn_dir.mkdir(parents=True, exist_ok=True)
    jobs = dn_dir / "precheck_jobs.jsonl"
    with open(jobs, "w") as f:
        for rec in recipes:
            f.write(json.dumps({"recipe": rec, "out": str(dn_dir / "_precheck_unused.cif")}) + "\n")
    res_path = dn_dir / "precheck_results.jsonl"
    if res_path.is_file():
        res_path.unlink()
    cmd = [
        py, str(HERE / "pormake_denovo.py"), "--precheck",
        "--jobs", str(jobs), "--out-dir", str(dn_dir),
        "--pool-mofid", str(pool_mofid), "--arc-zip", str(arc_zip),
        "--workers", str(workers), "--max-donors", str(max_donors),
        "--max-rmsd", str(max_rmsd),
    ]
    print("+", " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(HERE))
    if rc != 0 or not res_path.is_file():
        print(f"  WARN buildability pre-check failed rc={rc}; NOT filtering candidates", flush=True)
        return {}
    out = {}
    for line in res_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["recipe"]] = r
    return out


def build_recipe_index(
    pool_mofid: pd.DataFrame,
    pool_cif: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """ARC recipe labels (+ optional CIF text when --pool-cif IDs overlap)."""
    m = pool_mofid.copy()
    if "ok" in m.columns:
        m = m[m["ok"] == 1]
    m = m.dropna(subset=["metal_key", "linker_set", "topology"]).drop_duplicates("material_id")
    if "cif" not in m.columns:
        m["cif"] = ""

    if pool_cif is not None and not pool_cif.empty and "cif" in pool_cif.columns:
        c = pool_cif.copy()
        if "material_id" not in c.columns:
            raise SystemExit("--pool-cif needs material_id")
        c = c.drop_duplicates("material_id")
        merged = m.merge(
            c[["material_id", "cif"]],
            on="material_id",
            how="left",
            suffixes=("", "_cif"),
        )
        if "cif_cif" in merged.columns:
            merged["cif"] = merged["cif_cif"].where(
                merged["cif_cif"].notna() & (merged["cif_cif"].astype(str) != ""),
                merged["cif"],
            )
            merged = merged.drop(columns=["cif_cif"])
        n_hit = int(merged["cif"].astype(str).str.contains("data_", na=False).sum())
        print(f"  pool-cif ID overlap with CIF text: {n_hit}/{len(merged)}", flush=True)
        m = merged

    return m.reset_index(drop=True)


def _cif_for_row(row, arc_zip: ArcZipCifs | None) -> str | None:
    cur = str(row.get("cif", "") or "")
    if "data_" in cur[:2000]:
        return cur
    if arc_zip is not None:
        return arc_zip.get(str(row["material_id"]))
    return None


def assemble_template(
    metal: str,
    linker: str,
    topo: str,
    index: pd.DataFrame,
    exact_map: dict[tuple[str, str, str], int],
    y: float | None = None,
    arc_zip: ArcZipCifs | None = None,
) -> tuple[str | None, dict]:
    """Exact then soft recipe match → CIF text (Ab28 PORMAKE slot)."""
    info = {"assemble_mode": "template", "match": "none", "assemble_id": "", "assemble_dist": None}
    key = (str(metal), str(linker), str(topo))
    if key in exact_map:
        row = index.loc[exact_map[key]]
        info.update(match="exact", assemble_id=str(row["material_id"]), assemble_dist=0.0)
        return _cif_for_row(row, arc_zip), info

    best_i, best_d = None, float("inf")
    for i, r in index.iterrows():
        dy = 0.0 if y is None else float(r.get("y", y)) - float(y)
        d = recipe_distance(
            topo,
            metal,
            linker,
            str(r["topology"]),
            str(r["metal_key"]),
            str(r["linker_set"]),
            dy=dy,
        )
        if d < best_d:
            best_d, best_i = d, i
            if d == 0.0:
                break
    if best_i is None:
        return None, info
    row = index.loc[best_i]
    info.update(
        match="soft",
        assemble_id=str(row["material_id"]),
        assemble_dist=float(best_d),
    )
    return _cif_for_row(row, arc_zip), info


def normalize_pred_df(pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.copy()
    if "pred_mofid" not in pred.columns and {
        "pred_metal_key",
        "pred_linker_set",
        "pred_topology",
    }.issubset(pred.columns):
        pred["pred_mofid"] = (
            pred["pred_metal_key"].astype(str)
            + ";;"
            + pred["pred_linker_set"].astype(str)
            + ";;"
            + pred["pred_topology"].astype(str)
        )
    if "pred_mofid" in pred.columns and (
        "pred_metal_key" not in pred.columns
        or "pred_linker_set" not in pred.columns
        or "pred_topology" not in pred.columns
    ):
        parts = pred["pred_mofid"].astype(str).str.split(";;", n=2, expand=True)
        pred["pred_metal_key"] = parts[0]
        pred["pred_linker_set"] = parts[1] if parts.shape[1] > 1 else ""
        pred["pred_topology"] = parts[2] if parts.shape[1] > 2 else ""
    if "query_id" not in pred.columns:
        if "material_id" in pred.columns:
            pred["query_id"] = pred["material_id"].astype(str)
        else:
            pred["query_id"] = [f"row{i}" for i in range(len(pred))]
    pred["query_id"] = pred["query_id"].astype(str).replace({"nan": "", "None": ""})
    empty = pred["query_id"].str.len() == 0
    pred.loc[empty, "query_id"] = [f"row{i}" for i in pred.index[empty]]
    return pred


def compute_e2e_summary(pred: pd.DataFrame, assembled: pd.DataFrame, *, mode: str) -> dict:
    n = max(len(pred), 1)
    n_uniq = int(pred["pred_mofid"].nunique()) if "pred_mofid" in pred.columns else 0
    # recipe-level assembly: unique pred_mofid that assembled at least once
    if not assembled.empty and "pred_mofid" in assembled.columns:
        ok_recipes = assembled.loc[assembled["assembly_ok"] == 1, "pred_mofid"].astype(str)
        n_ok_unique = int(ok_recipes.nunique())
        n_ok_rows = int(assembled["assembly_ok"].sum())
    else:
        n_ok_unique = n_ok_rows = 0

    def _rate(col: str) -> float | None:
        if col not in pred.columns:
            return None
        return float(pd.to_numeric(pred[col], errors="coerce").fillna(0).mean())

    exact = _rate("exact_recipe")
    # derive component rates from true_* if present
    metal_ok = _rate("metal_ok")
    linker_ok = _rate("linker_ok")
    topo_ok = _rate("topo_ok")
    if metal_ok is None and {"true_metal_key", "pred_metal_key"}.issubset(pred.columns):
        metal_ok = float((pred["true_metal_key"].astype(str) == pred["pred_metal_key"].astype(str)).mean())
    if linker_ok is None and {"true_linker_set", "pred_linker_set"}.issubset(pred.columns):
        linker_ok = float((pred["true_linker_set"].astype(str) == pred["pred_linker_set"].astype(str)).mean())
    if topo_ok is None and {"true_topology", "pred_topology"}.issubset(pred.columns):
        topo_ok = float((pred["true_topology"].astype(str) == pred["pred_topology"].astype(str)).mean())
    if exact is None and {"true_mofid", "pred_mofid"}.issubset(pred.columns):
        exact = float((pred["true_mofid"].astype(str) == pred["pred_mofid"].astype(str)).mean())

    neigh_col = next((c for c in ("neigh_mofid", "neighbour_mofid") if c in pred.columns), None)
    copy_rate = None
    if neigh_col and "pred_mofid" in pred.columns:
        copy_rate = float((pred["pred_mofid"].astype(str) == pred[neigh_col].astype(str)).mean())

    return {
        "total_queries": int(len(pred)),
        "unique_pred_recipes": n_uniq,
        "unique_pred_rate": n_uniq / n,
        "exact_recipe_rate": exact,
        "metal_ok_rate": metal_ok,
        "linker_ok_rate": linker_ok,
        "topo_ok_rate": topo_ok,
        "copy_neighbour_rate": copy_rate,
        "pormake_assembly_success_rate": n_ok_rows / n,
        "unique_recipe_assembly_success_rate": n_ok_unique / max(n_uniq, 1),
        "n_assembled_ok": n_ok_rows,
        "n_unique_assembled_ok": n_ok_unique,
        "assemble_mode": mode,
        # aliases for older callers
        "exact_recipe": exact,
        "assembly_success_rate": n_ok_rows / n,
        "n": int(len(pred)),
        "unique_preds": n_uniq,
    }


def assembly_source_counters(assembled: pd.DataFrame, denovo_map: dict, pm_status: dict) -> dict:
    """Row-level (per query) and recipe-level sources: de novo PORMake vs exact / fallback template."""
    n = max(len(assembled), 1)
    ok = assembled["assembly_ok"] == 1
    match = assembled["match"].astype(str)
    novel = assembled.get("novel_recipe", pd.Series(0, index=assembled.index)).astype(int) == 1
    denovo = ok & (match == "denovo")
    exact = ok & (match == "exact")
    fallback = ok & (match == "soft")
    n_novel = int(novel.sum())
    uniq = assembled.drop_duplicates("pred_mofid")
    u_ok = uniq["assembly_ok"] == 1
    u_novel = uniq.get("novel_recipe", pd.Series(0, index=uniq.index)).astype(int) == 1
    u_denovo = u_ok & (uniq["match"].astype(str) == "denovo")
    fails: dict[str, int] = {}
    for r in denovo_map.values():
        if not r.get("ok"):
            k = str(r.get("error", "")).split(":")[0]
            fails[k] = fails.get(k, 0) + 1
    return {
        "novel_recipe_rate": n_novel / n,
        "n_novel_rows": n_novel,
        "pormake_denovo_count": int(denovo.sum()),
        "pormake_denovo_rate": float(denovo.sum()) / n,
        "template_exact_rate": float(exact.sum()) / n,
        "template_fallback_rate": float(fallback.sum()) / n,
        "template_copy_rate": float((exact | fallback).sum()) / n,
        "novel_recipe_denovo_rate": float((denovo & novel).sum()) / max(n_novel, 1),
        "unique_novel_recipes": int(u_novel.sum()),
        "unique_denovo_recipes": int(u_denovo.sum()),
        "unique_novel_recipe_denovo_rate": float((u_denovo & u_novel).sum()) / max(int(u_novel.sum()), 1),
        "denovo_attempted_recipes": len(denovo_map),
        "denovo_fail_reasons": dict(sorted(fails.items(), key=lambda kv: -kv[1])),
        "pormake_status": pm_status,
        "pormake_note": (
            "Ab30 = recipe-level inverse design (metal;;linkers;;topo). 3D: seen recipes use the exact ARC "
            "train CIF (template); novel recipes are built de novo by PORMake from decomposed ARC building "
            "blocks on the RCSR net, nearest-recipe template only when that fails. Ab31 then refines "
            "whichever 3D seed was produced."
        ),
    }


def _relieve_feat_worker(job: tuple) -> dict:
    """Worker: optional clash relief of one de novo CIF, then surrogate descriptor vector."""
    path, relieve, trigger, target, steps, feat_version = job
    out: dict = {"path": path, "ok": False}
    try:
        text = Path(path).read_text()
        out_path = path
        if relieve:
            sys.path.insert(0, str(A31))
            from clash_relief import relieve_cif_text

            text2, info = relieve_cif_text(text, trigger=trigger, target=target, steps=steps)
            if info.get("relief_applied"):
                out_path = path.replace("__denovo.cif", "__denovo_relieved.cif")
                Path(out_path).write_text(text2)
            out["relief"] = info
            text = text2
        if feat_version:
            from arc_cif_features import atoms_from_text, features_for_version

            out["feat"] = features_for_version(feat_version)(atoms_from_text(text))
        out.update(ok=True, out=out_path)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}:{str(e)[:120]}"
    return out


def select_candidates(
    pred: pd.DataFrame,
    *,
    train_keys: set,
    mode: str,
    args,
    arc_zip_path: Path | None,
    cif_dir: Path,
) -> tuple[pd.DataFrame, dict, dict, dict]:
    """Multi-candidate predictions (several rows per query_id) -> ONE recipe per query, de novo first.

    Per query the candidates are visited in cand_rank order. Novel candidates (not in the train recipe set) are
    built de novo by PORMake in rounds (round r tries each unsatisfied query's r-th novel candidate; recipes are
    deduplicated across queries and rounds) until one builds (or ``--rerank-n`` build when reranking) or
    ``--max-per-query`` candidates were tried. With ``--rerank-surrogate`` the built structures are scored with
    a *subset* of the OOF surrogate folds (``--rerank-models``) and the one closest to y* is kept (best-of-N
    de novo inverse design). Queries with no de novo build fall back to their first candidate (template).

    Returns (one-row-per-query pred, denovo_map, pormake_status, stats).
    """
    pred = pred.copy()
    if "cand_rank" not in pred.columns:
        pred["cand_rank"] = pred.groupby("query_id").cumcount()
    if "is_valid" not in pred.columns:
        pred["is_valid"] = 1
    pred = pred.sort_values(["query_id", "cand_rank"], kind="stable")
    qorder = list(dict.fromkeys(pred["query_id"].astype(str)))

    def _key(r) -> tuple[str, str, str]:
        return (str(r.get("pred_metal_key", "")), str(r.get("pred_linker_set", "")), str(r.get("pred_topology", "")))

    per_q: dict[str, dict] = {}
    for qid, g in pred.groupby("query_id", sort=False):
        recs = [r.to_dict() for _, r in g.iterrows()]
        valid = [r for r in recs if int(r.get("is_valid", 1) or 0) == 1] or recs[:1]
        for r in valid:
            r["_novel"] = int(_key(r) not in train_keys)
        per_q[str(qid)] = {
            "cands": valid,
            # modes: auto = novel recipes only; pormake = every candidate; template = none
            "try": [r for r in valid if (mode == "pormake" or r["_novel"])] if mode in ("auto", "pormake") else [],
            "n_try_all": 0,  # novel candidates before the buildability pre-check (set below)
            "built": [],
            "attempted": [],
        }

    for q in per_q.values():
        q["n_try_all"] = len(q["try"])
    precheck_stats: dict = {}

    sur = None
    sur_fv = ""
    use_models: list[int] | None = None
    if args.rerank_surrogate:
        import joblib

        sys.path.insert(0, str(HERE))
        from eval_e2e_cifs import Surrogate

        sur = Surrogate(joblib.load(args.rerank_surrogate))
        sur_fv = sur.feat_version
        use_models = [int(x) for x in str(args.rerank_models).split(",") if x.strip() != ""]
        if any(i < 0 or i >= len(sur.models) for i in use_models):
            raise SystemExit(f"--rerank-models {use_models} out of range for {len(sur.models)} surrogate models")
        print(f"  rerank surrogate {args.rerank_surrogate} models={use_models} (eval should use the others)", flush=True)

    pm_status: dict = {"attempted": False}
    denovo_map: dict[str, dict] = {}
    denovo_fail: dict = {}
    rounds_run = 0
    if mode in ("pormake", "auto"):
        pm_status = {"attempted": True, **pormake_status(args.pormake_python)}
        print(f"  pormake status: {pm_status}", flush=True)
        if not pm_status.get("importable"):
            pm_status["blocker"] = "pormake not importable in --pormake-python; " + PORMAKE_BLOCKER
        elif not arc_zip_path:
            pm_status["blocker"] = "no --arc-zip: de novo BB library is decomposed from ARC train CIFs"
        else:
            if not getattr(args, "no_precheck", False):
                # BEFORE any trimming to --max-attempts: drop candidates PORMake can deterministically not build,
                # keeping the head's best-first order, so every attempt below goes to a buildable recipe.
                import time as _time
                from collections import Counter as _Counter

                t_pc = _time.time()
                all_rec = list(dict.fromkeys(str(r["pred_mofid"]) for q in per_q.values() for r in q["try"]))
                pre = run_precheck(
                    all_rec,
                    out_dir=args.out_dir,
                    py=args.pormake_python,
                    pool_mofid=args.pool_mofid,
                    arc_zip=Path(arc_zip_path),
                    workers=args.denovo_workers,
                    max_donors=args.denovo_max_donors,
                    max_rmsd=args.denovo_max_rmsd,
                )
                if pre:
                    bad = {r: d for r, d in pre.items() if not d.get("ok")}
                    for q in per_q.values():
                        q["try"] = [r for r in q["try"] if str(r["pred_mofid"]) not in bad]
                    reasons = _Counter(str(d.get("error", "")).split(":")[0] for d in bad.values())
                    precheck_stats = {
                        "applied": True,
                        "n_recipes_checked": len(all_rec),
                        "n_pass": int(len(all_rec) - len(bad)),
                        "pass_rate": float((len(all_rec) - len(bad)) / max(len(all_rec), 1)),
                        "fail_reasons": dict(reasons.most_common()),
                        "max_rmsd_used": float(args.denovo_max_rmsd),
                        "sec": round(_time.time() - t_pc, 1),
                        "note": "no-build check: library fragments/consensus, topology, CN match, node RMSD, code use; "
                        "clash / builder exceptions are only seen in the real build",
                    }
                    print("  BUILDABILITY PRE-CHECK " + json.dumps(precheck_stats), flush=True)
                else:
                    precheck_stats = {"applied": False, "error": "pre-check tool failed; candidates not filtered"}
            else:
                precheck_stats = {"applied": False, "error": "disabled (--no-precheck)"}
            if int(args.max_attempts) > 0:
                # new semantics: try up to --max-attempts novel candidates (best-first), keep up to
                # --max-per-query built CIFs per query as rerank choices
                n_attempts = int(args.max_attempts)
                target_built = max(int(args.max_per_query), 1) if sur is not None else 1
            else:  # legacy: --max-per-query attempts, --rerank-n built
                n_attempts = int(args.max_per_query)
                target_built = max(int(args.rerank_n), 1) if sur is not None else 1
            for rnd in range(max(n_attempts, 1)):
                want: list[str] = []
                for q in per_q.values():
                    if len(q["built"]) >= target_built or rnd >= len(q["try"]):
                        continue
                    rec = str(q["try"][rnd]["pred_mofid"])
                    if rec not in denovo_map and rec not in want:
                        want.append(rec)
                if want:
                    print(f"  de novo round {rnd + 1}/{n_attempts}: {len(want)} new recipes", flush=True)
                    res = run_denovo(
                        want,
                        out_dir=args.out_dir,
                        cif_dir=cif_dir,
                        py=args.pormake_python,
                        pool_mofid=args.pool_mofid,
                        arc_zip=Path(arc_zip_path),
                        workers=args.denovo_workers,
                        max_donors=args.denovo_max_donors,
                        max_rmsd=args.denovo_max_rmsd,
                        min_dist_accept=0.2 if args.clash_relief else args.denovo_min_dist,
                    )
                    denovo_map.update(res)
                    rounds_run += 1
                progressed = False
                for q in per_q.values():
                    if len(q["built"]) >= target_built or rnd >= len(q["try"]):
                        continue
                    rec = str(q["try"][rnd]["pred_mofid"])
                    q["attempted"].append(rec)
                    d = denovo_map.get(rec) or {}
                    if d.get("ok") and Path(str(d.get("out", ""))).is_file():
                        q["built"].append(rec)
                    progressed = True
                if not progressed:
                    break
            # persist every attempt (run_denovo overwrites denovo_results.jsonl each round)
            (args.out_dir / "pormake_denovo").mkdir(parents=True, exist_ok=True)
            with open(args.out_dir / "pormake_denovo" / "denovo_results_all.jsonl", "w") as f:
                for r in denovo_map.values():
                    f.write(json.dumps(r) + "\n")
            # failure breakdown over ALL attempts (denovo_summary.json only covers the last round)
            import re
            from collections import Counter

            fails = [str(r.get("error", "")) for r in denovo_map.values() if not r.get("ok")]
            fail_counts = Counter(e.split(":")[0] for e in fails)
            rm = [float(m.group(1)) for e in fails for m in [re.match(r"rmsd:([0-9.]+)", e)] if m]
            denovo_fail = {
                "n_attempted": len(denovo_map),
                "n_failed": len(fails),
                "fail_reasons": dict(fail_counts.most_common()),
                "rmsd_fail_count": len(rm),
                "rmsd_fail_le_0.50": int(sum(v <= 0.50 for v in rm)),
                "rmsd_fail_le_0.70": int(sum(v <= 0.70 for v in rm)),
                "max_rmsd_used": float(args.denovo_max_rmsd),
            }
            print("  DENOVO FAIL BREAKDOWN " + json.dumps(denovo_fail), flush=True)

    # relief (+ surrogate features) for built recipes; relieved file replaces ``out`` so the assemble loop
    # sees the same structure that was scored
    built_recipes = sorted({r for q in per_q.values() for r in q["built"]})
    scores: dict[str, float] = {}
    if built_recipes and sur is not None:
        from concurrent.futures import ProcessPoolExecutor

        sys.path.insert(0, str(HERE))
        from arc_cif_features import single_thread_worker

        jobs = [
            (str(denovo_map[r]["out"]), bool(args.clash_relief), args.clash_trigger, args.clash_target,
             args.clash_steps, sur_fv)
            for r in built_recipes
        ]
        print(f"  scoring {len(jobs)} built de novo recipes for rerank", flush=True)
        with ProcessPoolExecutor(max_workers=max(args.denovo_workers, 1), initializer=single_thread_worker) as ex:
            res_list = list(ex.map(_relieve_feat_worker, jobs, chunksize=4))
        import numpy as np

        ok_items = [(r, x) for r, x in zip(built_recipes, res_list) if x.get("ok") and x.get("feat") is not None]
        if ok_items:
            X = np.stack([np.asarray(x["feat"], dtype=np.float32) for _, x in ok_items])
            yh = np.mean([sur.models[i].predict(X) for i in use_models], axis=0)
            for (r, _), v in zip(ok_items, yh):
                scores[r] = float(v)
        for r, x in zip(built_recipes, res_list):
            d = denovo_map[r]
            if x.get("relief") is not None:
                d["relief"] = x["relief"]
            if x.get("ok") and x.get("out") and x["out"] != d.get("out"):
                d["out_raw"] = d.get("out")
                d["out"] = x["out"]

    sel_rows: list[dict] = []
    n_ge1_novel = n_ge1_built = n_denovo_sel = n_ge1_buildable = 0
    n_rerank_q = 0
    err_first, err_best = [], []
    for qid in qorder:
        q = per_q[qid]
        y = next((c.get("y") for c in q["cands"] if c.get("y") is not None), None)
        y = float(y) if y is not None and pd.notna(y) else float("nan")
        if q["n_try_all"]:
            n_ge1_novel += 1
        if q["try"]:
            n_ge1_buildable += 1
        choice_rec, selection, rr_yhat, rr_err = None, "template_fallback", float("nan"), float("nan")
        built = q["built"]
        if built:
            n_ge1_built += 1
            if sur is not None and any(b in scores for b in built) and y == y:
                scored = [(abs(scores[b] - y), i, b) for i, b in enumerate(built) if b in scores]
                scored.sort()
                best_err, _, best = scored[0]
                choice_rec = best
                selection = "denovo_reranked"
                rr_yhat, rr_err = scores[best], best_err
                n_rerank_q += 1
                if built[0] in scores:
                    err_first.append(abs(scores[built[0]] - y))
                    err_best.append(best_err)
            else:
                choice_rec = built[0]
                selection = "denovo_first_built"
            n_denovo_sel += 1
        if choice_rec is not None:
            row = next(c for c in q["try"] if str(c["pred_mofid"]) == choice_rec)
        else:
            row = q["cands"][0]
        row = {k: v for k, v in row.items() if not k.startswith("_")}
        row.update(
            selection=selection,
            selected_cand_rank=int(row.get("cand_rank", 0) or 0),
            n_candidates=len(q["cands"]),
            n_novel_candidates=sum(c["_novel"] for c in q["cands"]),
            n_denovo_attempted=len(q["attempted"]),
            n_denovo_built=len(built),
            rerank_y_hat=rr_yhat,
            rerank_abs_err=rr_err,
        )
        sel_rows.append(row)

    nq = max(len(qorder), 1)
    stats = {
        "multi_candidate": True,
        "n_queries": len(qorder),
        "n_candidate_rows": int(len(pred)),
        "mean_candidates_per_query": float(len(pred) / nq),
        "frac_queries_ge1_novel_candidate": n_ge1_novel / nq,
        "frac_queries_ge1_denovo_built": n_ge1_built / nq,
        "frac_queries_denovo_selected": n_denovo_sel / nq,
        "mean_denovo_built_per_query": float(sum(len(q["built"]) for q in per_q.values()) / nq),
        "mean_denovo_attempted_per_query": float(sum(len(q["attempted"]) for q in per_q.values()) / nq),
        "n_denovo_attempted_recipes": len(denovo_map),
        "n_denovo_built_recipes": int(sum(1 for r in denovo_map.values() if r.get("ok"))),
        "denovo_rounds_run": rounds_run,
        "denovo_failures": denovo_fail,
        "max_attempts": int(args.max_attempts),
        "max_per_query": int(args.max_per_query),
        "denovo_max_rmsd": float(args.denovo_max_rmsd),
        "mean_novel_candidates_per_query": float(sum(q["n_try_all"] for q in per_q.values()) / nq),
        "frac_built_given_novel": (n_ge1_built / n_ge1_novel) if n_ge1_novel else None,
        "frac_queries_ge1_buildable_novel": n_ge1_buildable / nq,
        "mean_buildable_novel_candidates_per_query": float(sum(len(q["try"]) for q in per_q.values()) / nq),
        "frac_built_given_buildable": (n_ge1_built / n_ge1_buildable) if n_ge1_buildable else None,
        "precheck": precheck_stats,
        "rerank": sur is not None,
        "rerank_n": int(args.rerank_n) if sur is not None else None,
        "rerank_models": use_models,
        "rerank_n_queries_scored": n_rerank_q,
        "rerank_mean_abs_err_first_built": float(sum(err_first) / len(err_first)) if err_first else None,
        "rerank_mean_abs_err_selected": float(sum(err_best) / len(err_best)) if err_best else None,
        "rerank_note": (
            "best-of-N under the RERANK surrogate models only - selection-biased by construction; evaluate "
            "with the remaining fold models (eval_e2e_cifs.py --eval-models) for an unbiased MAE"
            if sur is not None
            else None
        ),
    }
    return pd.DataFrame(sel_rows).reset_index(drop=True), denovo_map, pm_status, stats


def assemble_one(
    metal: str,
    linker: str,
    topo: str,
    *,
    mode: str,
    index: pd.DataFrame | None,
    exact_map: dict,
    y: float | None,
    arc_zip: ArcZipCifs | None,
    denovo: dict | None = None,
) -> tuple[str | None, dict]:
    cif_text = None
    info: dict = {"assemble_mode": mode, "match": "fail", "error": ""}
    denovo_err = ""
    if denovo is not None:
        if denovo.get("ok") and Path(str(denovo.get("out", ""))).is_file():
            return Path(denovo["out"]).read_text(), {
                "assemble_mode": "pormake",
                "match": "denovo",
                "assemble_id": "",
                "assemble_dist": 0.0,
                "error": "",
                "denovo_error": "",
            }
        denovo_err = str(denovo.get("error", "denovo_failed"))
        info["error"] = denovo_err
    if index is not None and mode in ("template", "auto"):
        cif_text, info = assemble_template(
            metal, linker, topo, index, exact_map, y=y, arc_zip=arc_zip
        )
        if not cif_text and not info.get("error"):
            info["error"] = "template_cif_missing"
    info["denovo_error"] = denovo_err
    return cif_text, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-csv", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument(
        "--dedup-recipes",
        action="store_true",
        help="assemble each unique pred_mofid once; map CIF back to all matching queries",
    )
    ap.add_argument(
        "--assemble-mode",
        choices=("template", "pormake", "auto"),
        default="auto",
        help="auto: try pormake then fall back to recipe-matched train CIF",
    )
    ap.add_argument(
        "--pool-mofid",
        type=Path,
        default=HERE.parent / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv",
    )
    ap.add_argument(
        "--pool-cif",
        type=Path,
        default=None,
        help="optional CSV with material_id+cif (ODAC-style). ARC recipes usually need --arc-zip.",
    )
    ap.add_argument(
        "--arc-zip",
        type=Path,
        default=DEFAULT_ARC_ZIP if DEFAULT_ARC_ZIP.is_file() else None,
        help="ARCMOF zip used by Ab29 build_arc_mofid_table (stem→CIF)",
    )
    ap.add_argument(
        "--eval-prop",
        type=Path,
        default=None,
        help="surrogate .joblib path (recorded in e2e_summary; scored by eval_e2e_cifs.py)",
    )
    ap.add_argument("--run-ab31", action="store_true")
    ap.add_argument("--ab31-ckpt", type=Path, default=None)
    ap.add_argument("--lattice-ckpt", type=Path, default=None)
    ap.add_argument("--lattice-mode", choices=("inherit", "predict"), default="inherit")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--ab31-limit", type=int, default=0, help="limit refine queries (0=all assembled)")
    ap.add_argument(
        "--pormake-python",
        default=os.environ.get("ABL30_PORMAKE_PY") or sys.executable,
        help="interpreter with pormake (+jax, pymatgen) for pormake_denovo.py",
    )
    ap.add_argument("--denovo-workers", type=int, default=int(os.environ.get("NCPUS", "8") or 8))
    ap.add_argument("--denovo-max-donors", type=int, default=10)
    ap.add_argument("--denovo-max-rmsd", type=float, default=0.50)
    ap.add_argument(
        "--no-precheck",
        action="store_true",
        help="multi-candidate mode: skip the deterministic PORMake buildability pre-check that runs before the "
        "--max-attempts trimming (default: pre-check on)",
    )
    ap.add_argument("--denovo-min-dist", type=float, default=0.5, help="reject de novo builds below this min_dist (0.2 with --clash-relief)")
    ap.add_argument(
        "--refine-only-denovo",
        action="store_true",
        help="refine only de novo PORMake rows (writes ab31_refine_denovo/); merge_refine.py reuses the rest",
    )
    ap.add_argument("--clash-relief", action="store_true", help="soft-sphere relief on de novo CIFs and in Ab31 refine")
    ap.add_argument("--clash-trigger", type=float, default=0.75)
    ap.add_argument("--clash-target", type=float, default=0.85)
    ap.add_argument("--clash-steps", type=int, default=50)
    ap.add_argument(
        "--max-per-query",
        type=int,
        default=4,
        help="multi-candidate --pred-csv. Legacy (--max-attempts 0): try at most this many novel candidates per "
        "query. With --max-attempts > 0: stop a query once this many de novo CIFs are built (rerank choices).",
    )
    ap.add_argument(
        "--max-attempts",
        type=int,
        default=0,
        help="multi-candidate --pred-csv: try up to this many novel candidates per query in cand_rank order "
        "(best-first from --recipe-prop-head), e.g. 12; 0 = legacy behaviour (--max-per-query attempts)",
    )
    ap.add_argument(
        "--rerank-surrogate",
        type=Path,
        default=None,
        help="OOF surrogate .joblib: if several de novo CIFs build for a query, keep the one whose surrogate "
        "prediction (fold models --rerank-models only) is closest to y*",
    )
    ap.add_argument("--rerank-models", default="0,1,2", help="surrogate fold-model indices used for reranking")
    ap.add_argument(
        "--rerank-n",
        type=int,
        default=3,
        help="with --rerank-surrogate: collect up to N built de novo candidates per query before choosing",
    )
    ap.add_argument(
        "--passthrough-templates",
        action="store_true",
        help="with --refine-only-denovo: after refining de novo rows, build ab31_refine/ with template rows passed "
        "through UNREFINED (merge_refine.py --template-policy passthrough)",
    )
    ap.add_argument(
        "--refine-shards",
        type=int,
        default=1,
        help="run Ab31 refine.py as N parallel processes over de novo rows (CPU runs of thousands of rows)",
    )
    args = ap.parse_args()

    pred = normalize_pred_df(pd.read_csv(args.pred_csv))
    multi = bool(pred.duplicated("query_id").any() or "cand_rank" in pred.columns)
    if args.max_samples and args.max_samples > 0:
        if multi:
            keep_q = pred["query_id"].drop_duplicates().head(args.max_samples)
            pred = pred[pred["query_id"].isin(set(keep_q))].reset_index(drop=True)
        else:
            pred = pred.head(args.max_samples).reset_index(drop=True)
    if multi:
        print(f"  multi-candidate pred csv: {len(pred)} rows / {pred['query_id'].nunique()} queries", flush=True)

    cif_dir = args.out_dir / "pormake_cifs"
    cif_dir.mkdir(parents=True, exist_ok=True)

    arc_zip = None
    if args.arc_zip and Path(args.arc_zip).is_file():
        print(f"  opening ARC zip {args.arc_zip}", flush=True)
        arc_zip = ArcZipCifs(Path(args.arc_zip))

    index = None
    exact_map: dict[tuple[str, str, str], int] = {}
    mode = args.assemble_mode
    if mode in ("template", "auto"):
        if not args.pool_mofid.is_file():
            raise SystemExit("need --pool-mofid for template assemble")
        pool_cif_df = pd.read_csv(args.pool_cif) if args.pool_cif and Path(args.pool_cif).is_file() else None
        index = build_recipe_index(pd.read_csv(args.pool_mofid), pool_cif_df)
        for i, r in index.iterrows():
            k = (str(r["metal_key"]), str(r["linker_set"]), str(r["topology"]))
            if k not in exact_map:
                exact_map[k] = i
        print(f"  template index n={len(index)} exact_keys={len(exact_map)} arc_zip={bool(arc_zip)}", flush=True)
        if arc_zip is None and not index["cif"].astype(str).str.contains("data_", na=False).any():
            raise SystemExit(
                "no CIF source: pass --arc-zip ARCMOF_20230516.zip or an overlapping --pool-cif"
            )

    def _key(r) -> tuple[str, str, str]:
        return (str(r.get("pred_metal_key", "")), str(r.get("pred_linker_set", "")), str(r.get("pred_topology", "")))

    train_keys = set(exact_map) if exact_map else set()
    if not train_keys and args.pool_mofid.is_file():
        pm_df = pd.read_csv(args.pool_mofid, usecols=["metal_key", "linker_set", "topology"])
        train_keys = set(zip(pm_df.metal_key.astype(str), pm_df.linker_set.astype(str), pm_df.topology.astype(str)))

    sel_stats: dict = {}
    pm_status: dict = {"attempted": False}
    denovo_map: dict[str, dict] = {}
    if multi:
        pred, denovo_map, pm_status, sel_stats = select_candidates(
            pred,
            train_keys=train_keys,
            mode=mode,
            args=args,
            arc_zip_path=Path(args.arc_zip) if args.arc_zip else None,
            cif_dir=cif_dir,
        )
        print("CANDIDATE SELECTION " + json.dumps({k: v for k, v in sel_stats.items() if k != "rerank_note"}), flush=True)

    # Unique recipes to assemble
    if args.dedup_recipes:
        work = (
            pred.drop_duplicates("pred_mofid")
            .loc[:, ["pred_mofid", "pred_metal_key", "pred_linker_set", "pred_topology", "y"]]
            .reset_index(drop=True)
        )
        print(f"  dedup: {len(pred)} queries → {len(work)} unique recipes", flush=True)
    else:
        work = pred.reset_index(drop=True)

    pred["novel_recipe"] = [int(_key(r) not in train_keys) for _, r in pred.iterrows()]

    # de novo PORMake: novel recipes in auto, every recipe in pormake mode
    # (multi-candidate runs already did this inside select_candidates)
    if mode in ("pormake", "auto") and not multi:
        want = [
            str(r["pred_mofid"])
            for _, r in work.drop_duplicates("pred_mofid").iterrows()
            if mode == "pormake" or _key(r) not in train_keys
        ]
        pm_status = {"attempted": True, **pormake_status(args.pormake_python)}
        print(f"  pormake status: {pm_status}", flush=True)
        if not pm_status.get("importable"):
            pm_status["blocker"] = "pormake not importable in --pormake-python; " + PORMAKE_BLOCKER
            denovo_map = {m: {"recipe": m, "ok": False, "error": "pormake_not_importable"} for m in want}
        elif not arc_zip:
            pm_status["blocker"] = "no --arc-zip: de novo BB library is decomposed from ARC train CIFs"
            denovo_map = {m: {"recipe": m, "ok": False, "error": "no_arc_zip"} for m in want}
        elif want:
            print(f"  de novo PORMake for {len(want)} recipes", flush=True)
            denovo_map = run_denovo(
                want,
                out_dir=args.out_dir,
                cif_dir=cif_dir,
                py=args.pormake_python,
                pool_mofid=args.pool_mofid,
                arc_zip=Path(args.arc_zip),
                workers=args.denovo_workers,
                max_donors=args.denovo_max_donors,
                max_rmsd=args.denovo_max_rmsd,
                min_dist_accept=0.2 if args.clash_relief else args.denovo_min_dist,
            )
    relief_rows: list[dict] = []

    recipe_cache: dict[str, dict] = {}
    try:
        for i, r in work.iterrows():
            mofid = str(r["pred_mofid"])
            metal = str(r.get("pred_metal_key", ""))
            linker = str(r.get("pred_linker_set", ""))
            topo = str(r.get("pred_topology", ""))
            y = float(r["y"]) if "y" in r and pd.notna(r["y"]) else None
            cif_text, info = assemble_one(
                metal,
                linker,
                topo,
                mode=mode,
                index=index,
                exact_map=exact_map,
                y=y,
                arc_zip=arc_zip,
                denovo=denovo_map.get(mofid),
            )
            if cif_text and info.get("match") == "denovo" and args.clash_relief:
                pre_info = (denovo_map.get(mofid) or {}).get("relief")
                if pre_info is not None:  # already relieved (and scored) in select_candidates
                    relief_rows.append(pre_info)
                else:
                    sys.path.insert(0, str(A31))
                    from clash_relief import relieve_cif_text

                    cif_text, rinfo = relieve_cif_text(
                        cif_text, trigger=args.clash_trigger, target=args.clash_target, steps=args.clash_steps
                    )
                    relief_rows.append(rinfo)
            ok = bool(cif_text) and "data_" in str(cif_text)[:2000]
            # file id: recipe-based when dedup, else query_id
            if args.dedup_recipes:
                stem = _recipe_safe_id(mofid)
            else:
                qid = str(r.get("query_id", f"row{i}"))
                stem = _safe_stem(qid)
            path = cif_dir / f"{stem}.cif"
            if ok:
                path.write_text(cif_text)  # type: ignore[arg-type]
            recipe_cache[mofid] = {
                "cif": cif_text if ok else "",
                "cif_path": str(path.resolve()) if ok else "",
                "assembly_ok": int(ok),
                "natoms": 0,
                **{
                    k: info.get(k)
                    for k in ("assemble_mode", "match", "assemble_id", "assemble_dist", "error", "denovo_error")
                },
            }
            if (i + 1) % 50 == 0 or (i + 1) == len(work):
                n_ok = sum(1 for v in recipe_cache.values() if v["assembly_ok"])
                print(f"  assembled {i+1}/{len(work)} ok={n_ok}", flush=True)
    finally:
        if arc_zip is not None:
            arc_zip.close()

    # Expand to all queries
    rows = []
    for i, r in pred.iterrows():
        qid = str(r.get("query_id", f"row{i}"))
        mofid = str(r["pred_mofid"])
        metal = str(r.get("pred_metal_key", ""))
        linker = str(r.get("pred_linker_set", ""))
        topo = str(r.get("pred_topology", ""))
        y = float(r["y"]) if "y" in r and pd.notna(r["y"]) else float("nan")
        cached = recipe_cache.get(mofid)
        if cached is None:
            # should not happen unless dedup skipped and cache keyed differently
            cached = {
                "cif": "",
                "cif_path": "",
                "assembly_ok": 0,
                "assemble_mode": mode,
                "match": "fail",
                "error": "cache_miss",
            }
        # per-query CIF copy when not dedup (already written); when dedup, symlink/copy optional
        if cached["assembly_ok"] and args.dedup_recipes:
            qpath = cif_dir / f"{_safe_stem(qid)}.cif"
            if not qpath.is_file() and cached["cif"]:
                qpath.write_text(cached["cif"])
            cif_path = str(qpath.resolve())
        else:
            cif_path = cached.get("cif_path", "")
        rows.append(
            {
                "query_id": qid,
                "material_id": qid,
                "mof_name": qid,
                "parent": qid,
                "y": y,
                "prop_y": y,
                "pred_mofid": mofid,
                "pred_metal_key": metal,
                "pred_linker_set": linker,
                "pred_topology": topo,
                "cif": cached.get("cif", ""),
                "cif_path": cif_path,
                "assembly_ok": int(cached.get("assembly_ok", 0)),
                "natoms": int(cached.get("natoms", 0) or 0),
                "assemble_mode": cached.get("assemble_mode"),
                "match": cached.get("match"),
                "assemble_id": cached.get("assemble_id", ""),
                "assemble_dist": cached.get("assemble_dist"),
                "error": cached.get("error", ""),
                "denovo_error": cached.get("denovo_error", ""),
                "novel_recipe": int(r.get("novel_recipe", 0)),
                "selection": r.get("selection", ""),
                "selected_cand_rank": r.get("selected_cand_rank", ""),
                "n_candidates": r.get("n_candidates", ""),
                "n_novel_candidates": r.get("n_novel_candidates", ""),
                "n_denovo_attempted": r.get("n_denovo_attempted", ""),
                "n_denovo_built": r.get("n_denovo_built", ""),
                "rerank_y_hat": r.get("rerank_y_hat", ""),
                "rerank_abs_err": r.get("rerank_abs_err", ""),
            }
        )

    assembled = pd.DataFrame(rows)
    summary = compute_e2e_summary(pred, assembled, mode=mode)
    summary.update(assembly_source_counters(assembled, denovo_map, pm_status))
    if sel_stats:
        summary["candidate_selection"] = sel_stats
        summary["frac_queries_ge1_novel_candidate"] = sel_stats["frac_queries_ge1_novel_candidate"]
        summary["frac_queries_ge1_denovo_built"] = sel_stats["frac_queries_ge1_denovo_built"]
    if relief_rows:
        md_raw = [x["min_dist_raw"] for x in relief_rows]
        md_aft = [x["min_dist_after"] for x in relief_rows]
        summary["denovo_clash_relief"] = {
            "n": len(relief_rows),
            "n_applied": int(sum(x["relief_applied"] for x in relief_rows)),
            "mean_min_dist_raw": float(sum(md_raw) / len(md_raw)),
            "mean_min_dist_after": float(sum(md_aft) / len(md_aft)),
        }
    summary["dedup_recipes"] = bool(args.dedup_recipes)
    summary["pred_csv"] = str(args.pred_csv)
    summary["out_dir"] = str(args.out_dir)
    if args.eval_prop:
        summary["eval_prop_ckpt"] = str(args.eval_prop)
        summary["eval_prop_note"] = (
            "ckpt path recorded only; |y_hat - y*| scoring runs in eval_e2e_cifs.py "
            "(--eval-prop <arc_co2_wc_surrogate.joblib>) and is merged into e2e_summary.json['e2e_eval']"
        )
        if not Path(args.eval_prop).is_file():
            summary["eval_prop_exists"] = False
        else:
            summary["eval_prop_exists"] = True

    ab31 = assembled[assembled["assembly_ok"] == 1].copy()
    ab31_path = args.out_dir / "ab31_queries.csv"
    # refine.py --retrieve-by self: needs cif TEXT + y (cell_from_cif reads StringIO)
    ab31_out = ab31[
        [
            c
            for c in (
                "material_id",
                "mof_name",
                "parent",
                "y",
                "prop_y",
                "cif",
                "cif_path",
                "natoms",
                "query_id",
                "pred_mofid",
            )
            if c in ab31.columns
        ]
    ]
    ab31_out.to_csv(ab31_path, index=False)
    assembled.drop(columns=["cif"], errors="ignore").to_csv(args.out_dir / "assembly_log.csv", index=False)
    (args.out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2))
    (args.out_dir / "assembly_metrics.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {ab31_path} n={len(ab31_out)} cifs→{cif_dir}", flush=True)

    if args.run_ab31:
        if not args.ab31_ckpt or not Path(args.ab31_ckpt).is_file():
            raise SystemExit("--run-ab31 requires existing --ab31-ckpt")
        if ab31_out.empty:
            raise SystemExit("no successful assemblies to refine")
        refine_q = ab31_path
        out_ref = args.out_dir / "ab31_refine"
        if args.refine_only_denovo:
            # GPU-free path: only de novo PORMake structures are refined here; template rows are
            # merged from an earlier finished refine run by merge_refine.py.
            sub = ab31_out.loc[ab31["match"].astype(str) == "denovo"]
            out_ref = args.out_dir / "ab31_refine_denovo"
            summary["refine_only_denovo"] = True
            summary["n_denovo_rows_to_refine"] = int(len(sub))
            if sub.empty:
                print("no de novo rows to refine; skipping Ab31 (merge_refine.py will reuse old refine)", flush=True)
                out_ref.mkdir(parents=True, exist_ok=True)
                (out_ref / "results.json").write_text(
                    json.dumps({"summary": {"n_queries": 0, "n_ok": 0, "n_fail": 0, "ckpt": str(args.ab31_ckpt)}, "rows": []})
                )
                if args.passthrough_templates:
                    from merge_refine import merge_bridge

                    msum = merge_bridge(args.out_dir, None, policy="passthrough")
                    summary["refined_cif_source_counts"] = msum.get("refined_cif_source_counts")
                (args.out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2))
                return
            refine_q = args.out_dir / "ab31_queries_denovo.csv"
            sub.to_csv(refine_q, index=False)
            print(f"  refine-only-denovo: {len(sub)} of {len(ab31_out)} rows → {refine_q}", flush=True)
        def _refine_cmd(qpath: Path, odir: Path) -> list[str]:
            c = [
                sys.executable,
                str(A31 / "refine.py"),
                "--ckpt", str(args.ab31_ckpt),
                "--queries", str(qpath),
                "--pool", str(qpath),
                "--prop", "y",
                "--retrieve-by", "self",
                "--lattice-mode", args.lattice_mode,
                "--start-mode", "neighbour",
                "--n-steps", str(args.n_steps),
                "--out", str(odir),
                "--device", args.device,
            ]
            if args.ab31_limit and args.ab31_limit > 0:
                c += ["--limit", str(args.ab31_limit)]
            if args.clash_relief:
                c += [
                    "--clash-relief",
                    "--clash-trigger", str(args.clash_trigger),
                    "--clash-target", str(args.clash_target),
                    "--clash-steps", str(args.clash_steps),
                ]
            if args.lattice_mode == "predict":
                if not args.lattice_ckpt or not Path(args.lattice_ckpt).is_file():
                    raise SystemExit("predict mode needs --lattice-ckpt")
                c += ["--lattice-ckpt", str(args.lattice_ckpt)]
            return c

        shards = max(int(args.refine_shards), 1)
        refine_df = pd.read_csv(refine_q)
        if shards > 1 and len(refine_df) >= 2 * shards:
            ncpu = int(os.environ.get("NCPUS", "0") or 0) or (os.cpu_count() or shards)
            thr = str(max(ncpu // shards, 1))
            env = {**os.environ, "OMP_NUM_THREADS": thr, "MKL_NUM_THREADS": thr, "OPENBLAS_NUM_THREADS": thr}
            procs, shard_dirs = [], []
            for i in range(shards):
                pq = out_ref.parent / f"{out_ref.name}_shard{i}_queries.csv"
                refine_df.iloc[i::shards].to_csv(pq, index=False)
                od = out_ref.parent / f"{out_ref.name}_shard{i}"
                shard_dirs.append(od)
                c = _refine_cmd(pq, od)
                print(f"+ [shard {i}/{shards}, {thr} threads]", " ".join(c), flush=True)
                procs.append(subprocess.Popen(c, cwd=str(ROOT), env=env))
            rcs = [p.wait() for p in procs]
            if any(rcs):
                raise SystemExit(f"FATAL: refine shard failed rc={rcs}")
            out_ref.mkdir(parents=True, exist_ok=True)
            rows_all, sums = [], []
            for od in shard_dirs:
                blob = json.loads((od / "results.json").read_text())
                sums.append(blob["summary"])
                rows_all += blob["rows"]
                for f in od.iterdir():
                    if f.suffix == ".cif":
                        shutil.move(str(f), str(out_ref / f.name))
            ssum = dict(sums[0])
            ok_rows = [r for r in rows_all if "error" not in r]
            ssum.update(n_queries=int(sum(s["n_queries"] for s in sums)), n_ok=len(ok_rows),
                        n_fail=len(rows_all) - len(ok_rows), refine_shards=shards)
            if ssum.get("clash_relief"):
                mr = [r["min_dist_raw"] for r in ok_rows if "min_dist_raw" in r]
                ma = [r["min_dist_after"] for r in ok_rows if "min_dist_after" in r]
                ssum.update(
                    n_relief_applied=int(sum(1 for r in ok_rows if r.get("relief_applied"))),
                    mean_min_dist_raw=float(sum(mr) / len(mr)) if mr else None,
                    mean_min_dist_after=float(sum(ma) / len(ma)) if ma else None,
                    frac_min_dist_lt_0p6_raw=float(sum(m < 0.6 for m in mr) / len(mr)) if mr else None,
                    frac_min_dist_lt_0p6_after=float(sum(m < 0.6 for m in ma) / len(ma)) if ma else None,
                )
            (out_ref / "results.json").write_text(json.dumps({"summary": ssum, "rows": rows_all}, indent=2))
            pd.DataFrame(rows_all).to_csv(out_ref / "results.csv", index=False)
            for od in shard_dirs:
                shutil.rmtree(od, ignore_errors=True)
        else:
            cmd = _refine_cmd(refine_q, out_ref)
            print("+", " ".join(cmd), flush=True)
            subprocess.check_call(cmd, cwd=str(ROOT))
        summary["ab31_refine_out"] = str(out_ref)
        if args.refine_only_denovo and args.passthrough_templates:
            from merge_refine import merge_bridge

            msum = merge_bridge(args.out_dir, None, policy="passthrough")
            summary["refined_cif_source_counts"] = msum.get("refined_cif_source_counts")
            summary["ab31_refine_out_merged"] = str(args.out_dir / "ab31_refine")
            print("passthrough merge: " + json.dumps(msum["merge"]), flush=True)
        (args.out_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2))
        print(f"Ab31 refine done → {out_ref}", flush=True)


if __name__ == "__main__":
    main()
