#!/usr/bin/env python3
"""Collect every number the Ablation 7 paper needs into one small JSON.

Runs on the cluster after ``paper_eval.pbs`` (needs only json/numpy/pandas). For
each variant directory under ``--paper-dir`` it reads GenEval JSONs, the unrelaxed
UMA single-point file, ``queries.json``, and reports

* GenEval on all candidates and on the closest-energy neighbour per query,
* |UMA energy - query energy| over all candidates, for the closest-energy
  candidate (query-side selection only), and best-of-k by UMA error,
* |UMA energy - retrieved neighbour's DFT energy|, i.e. how far the sample moved,
* the same, split by whether the query's parent family also appears in train,
* for variants whose closest-energy candidates were relaxed (``<variant>_top1_uma``),
  the relaxed |UMA energy - query energy|,
* GenEval of a sample of real test crystals (``real_test``): the data ceiling,
* paired per-query differences against the ``retrieval`` baseline with
  query-bootstrap 95% intervals.

Copy ``paper_numbers.json`` back and run ``fill_paper_tables.py``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from after_break.families import parent_id  # noqa: E402

GEN_KEYS = (
    "n_generated", "comp_valid", "struct_valid", "valid", "wdist_density",
    "wdist_num_elems", "cov_recall", "cov_precision",
)


def _load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else None


def _geneval(d: Path) -> dict:
    out = {}
    for tag, name in (("smact", "eval_metrics.json"), ("nosmact", "eval_metrics_ignore_smact.json")):
        m = _load(d / name)
        if m is None:
            continue
        out[tag] = {k: m[k] for k in GEN_KEYS if k in m}
        if "n_generated" in m and "comp_valid" not in m and "n_comp_valid" in m:
            out[tag]["comp_valid"] = m["n_comp_valid"] / max(m["n_generated"], 1)
        for k, n in (("comp_valid", "n_comp_valid"), ("struct_valid", "n_struct_valid"), ("valid", "n_valid")):
            if k not in out[tag] and n in m and m.get("n_generated"):
                out[tag][k] = m[n] / m["n_generated"]
    return out


def _boot_ci(x: np.ndarray, n_boot: int = 2000, seed: int = 0):
    if x.size == 0:
        return [float("nan")] * 2
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def _stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"n": 0}
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "ci95": _boot_ci(x),
    }


def _relaxed(d: Path) -> tuple[dict, dict[str, float]] | None:
    """Relaxed UMA energy error of the closest-energy candidate per query."""
    top = Path(str(d) + "_top1")
    rel = Path(str(d) + "_top1_uma") / "relax_summary.json"
    rows = _load(top / "queries.json")
    summ = _load(rel)
    if rows is None or summ is None:
        return None
    by_idx = {int(c["index"]): c for c in summ["crystals"]}
    errs: dict[str, float] = {}
    signed = []
    for i, r in enumerate(rows):
        c = by_idx.get(i)
        e = None if c is None else c.get("uma_energy_eV")
        if e is None or not np.isfinite(e) or not str(c["status"]) in ("converged", "max_steps"):
            continue
        errs[str(r["query_id"])] = abs(e - float(r["query_energy"]))
        signed.append(e - float(r["query_energy"]))
    if not errs:
        return None
    out = _stats(np.array(list(errs.values())))
    out["signed_median"] = float(np.median(signed))
    out["complete"] = bool(summ.get("complete"))
    out["n_converged"] = int(summ.get("converged", 0))
    out["n_total"] = int(summ.get("n_total", 0))
    return out, errs


def _variant(d: Path, seen: dict[str, bool]) -> dict | None:
    sp = _load(d / "uma_singlepoint.json")
    rows = _load(d / "queries.json")
    if sp is None or rows is None:
        return None
    per = sp["per_crystal"]
    assert len(per) == len(rows), f"{d}: {len(per)} vs {len(rows)}"
    by_q: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        by_q.setdefault(str(r["query_id"]), []).append(i)

    def err(i):  # signed UMA - query
        return per[i]["e_uma"] - per[i]["query_energy"]

    top, best = {}, {}
    for q, idx in by_q.items():
        top[q] = min(
            idx, key=lambda i: abs(float(rows[i]["neighbor_energy"]) - float(rows[i]["query_energy"]))
        )
        best[q] = min(idx, key=lambda i: abs(err(i)) if np.isfinite(per[i]["e_uma"]) else np.inf)

    all_abs = np.array([abs(err(i)) for i in range(len(per))])
    all_sgn = np.array([err(i) for i in range(len(per))])
    t_abs = np.array([abs(err(top[q])) for q in by_q])
    t_sgn = np.array([err(top[q]) for q in by_q])
    t_pa = np.array([abs(err(top[q])) / max(per[top[q]]["n_atoms"], 1) for q in by_q])
    b_abs = np.array([abs(err(best[q])) for q in by_q])
    moved = np.array(
        [abs(per[i]["e_uma"] - float(rows[i]["neighbor_energy"])) for i in range(len(per))]
    )
    gap = np.array(
        [abs(float(rows[top[q]]["neighbor_energy"]) - float(rows[top[q]]["query_energy"])) for q in by_q]
    )
    qlist = list(by_q)
    s_mask = np.array([seen.get(q, False) for q in qlist])
    known = np.array([q in seen for q in qlist])
    res = {
        "n_queries": len(by_q),
        "n_crystals": len(per),
        "uma_all_abs": _stats(all_abs),
        "uma_all_signed_median": float(np.nanmedian(all_sgn)),
        "uma_top1_abs": _stats(t_abs),
        "uma_top1_signed_median": float(np.nanmedian(t_sgn)),
        "uma_top1_abs_per_atom": _stats(t_pa),
        "uma_best5_abs": _stats(b_abs),
        "uma_vs_neighbor_energy_abs": _stats(moved),
        "neighbor_energy_gap_top1": _stats(gap),
        "query_ids": qlist,
        "top1_abs_by_query": [float(v) for v in t_abs],
    }
    rel = _relaxed(d)
    if rel is not None:
        res["uma_relaxed_top1_abs"], res["_relaxed_by_query"] = rel
    if known.any():
        res["top1_seen_parent"] = _stats(t_abs[known & s_mask])
        res["top1_unseen_parent"] = _stats(t_abs[known & ~s_mask])
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper-dir", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    paper = Path(args.paper_dir)

    test = pd.read_csv(args.test_csv, usecols=["material_id", "mof_name"])
    train = pd.read_csv(args.train_csv, usecols=["mof_name"])
    train_parents = {parent_id(m) for m in train["mof_name"].unique()}
    seen = {
        str(mid): parent_id(name) in train_parents
        for mid, name in zip(test["material_id"], test["mof_name"])
    }

    out: dict = {"paper_dir": str(paper), "variants": {}}
    skip = ("_top1", "_top1_uma")
    for d in sorted(
        p for p in paper.iterdir()
        if p.is_dir() and not p.name.endswith(skip) and p.name != "real_test"
    ):
        v = _variant(d, seen)
        if v is None:
            continue
        v["geneval_all"] = _geneval(d)
        v["geneval_top1"] = _geneval(Path(str(d) + "_top1"))
        out["variants"][d.name] = v

    real = paper / "real_test"
    if real.is_dir():
        out["reference_real"] = {
            "geneval_all": _geneval(real),
            "n_crystals": int(
                (_load(real / "eval_metrics.json") or {}).get("n_generated", 0)
            ),
        }

    ref = out["variants"].get("retrieval")
    if ref is not None:
        for name, v in out["variants"].items():
            if name == "retrieval" or v["query_ids"] != ref["query_ids"]:
                continue
            diff = np.array(v["top1_abs_by_query"]) - np.array(ref["top1_abs_by_query"])
            v["paired_vs_retrieval_top1"] = {
                "mean_diff": float(diff.mean()),
                "ci95": _boot_ci(diff),
                "frac_better": float((diff < 0).mean()),
            }
        rr = ref.get("_relaxed_by_query")
        for name, v in out["variants"].items():
            vr = v.get("_relaxed_by_query")
            if name == "retrieval" or not vr or not rr:
                continue
            common = sorted(set(vr) & set(rr))
            if common:
                diff = np.array([vr[q] - rr[q] for q in common])
                v["paired_vs_retrieval_relaxed"] = {
                    "n": len(common),
                    "mean_diff": float(diff.mean()),
                    "ci95": _boot_ci(diff),
                    "frac_better": float((diff < 0).mean()),
                }
    flow = out["variants"].get("flow")
    if flow is not None:  # every other variant against Ablation 7 itself, same queries
        for name, v in out["variants"].items():
            if name == "flow" or v["query_ids"] != flow["query_ids"]:
                continue
            diff = np.array(v["top1_abs_by_query"]) - np.array(flow["top1_abs_by_query"])
            v["paired_vs_flow_top1"] = {
                "mean_diff": float(diff.mean()),
                "ci95": _boot_ci(diff),
                "frac_better": float((diff < 0).mean()),
            }
    for v in out["variants"].values():
        v.pop("_relaxed_by_query", None)
        v.pop("query_ids", None)
        v.pop("top1_abs_by_query", None)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(f"wrote {args.out} with variants {list(out['variants'])}")


if __name__ == "__main__":
    main()
