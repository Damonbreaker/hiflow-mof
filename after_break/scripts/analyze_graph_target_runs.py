#!/usr/bin/env python3
"""Per-stage energy-error table for graph-targeted flow runs (CPU, numpy only).

Reads the ``queries.json`` written by ``generate_targeted_graph_flow.py`` (flow dir or
polished dir) and reports, per stage, mean / median / p90 of |E_UMA - e_query|, the
honest best-of-k per query, and the share of crystals inside 0.2 / 1 / 5 eV. It also
reports why the flow may drift: type changes, volume ratio and displacement, with
rank correlations against the energy drift, and the UMA-vs-DFT offset of the
retrieved neighbours.

    python after_break/scripts/analyze_graph_target_runs.py \
        $ABL19D_RESULTS/graph_target_flow_k5_q200 \
        $ABL19D_RESULTS/sweep_q50/graph_target_flow_k5_q50_c1_t1 --out analysis.json
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

STAGES = [
    ("neighbour (no targeting)", "abs_err_uma_nbr"),
    ("targeted, pre-flow", "abs_err_uma_targeted"),
    ("post-flow", "abs_err_uma_flow"),
    ("post-flow + polish", "abs_err_uma_polished"),
]


def _arr(items: list[dict], key: str) -> np.ndarray:
    return np.asarray([it.get(key, np.nan) for it in items], dtype=np.float64)


def _rank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=np.float64)
    r[order] = np.arange(len(x), dtype=np.float64)
    return r


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 5:
        return float("nan")
    ra, rb = _rank(a[m]), _rank(b[m])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def best_of_k(items: list[dict], key: str) -> np.ndarray:
    groups: dict[str, list[float]] = defaultdict(list)
    for it in items:
        groups[str(it["query_id"])].append(float(it.get(key, np.nan)))
    out = []
    for vals in groups.values():
        v = np.asarray(vals)
        v = v[np.isfinite(v)]
        out.append(v.min() if v.size else np.nan)
    return np.asarray(out)


def stage_row(items: list[dict], key: str) -> dict | None:
    v = _arr(items, key)
    if not np.isfinite(v).any():
        return None
    f = v[np.isfinite(v)]
    b = best_of_k(items, key)
    b = b[np.isfinite(b)]
    return {
        "n": int(f.size),
        "mean": float(f.mean()),
        "median": float(np.median(f)),
        "p90": float(np.percentile(f, 90)),
        "within_0.2eV": float((f <= 0.2).mean()),
        "within_1eV": float((f <= 1.0).mean()),
        "within_5eV": float((f <= 5.0).mean()),
        "best_of_k_mean": float(b.mean()) if b.size else float("nan"),
        "best_of_k_median": float(np.median(b)) if b.size else float("nan"),
    }


def analyse(path: Path) -> dict:
    qpath = path / "queries.json" if path.is_dir() else path
    items = json.loads(qpath.read_text())
    out: dict = {"path": str(qpath), "n_crystals": len(items),
                 "n_queries": len({str(i["query_id"]) for i in items}), "stages": {}}
    for name, key in STAGES:
        row = stage_row(items, key)
        if row is not None:
            out["stages"][name] = row

    acc = _arr(items, "target_accepted_steps")
    if np.isfinite(acc).any():
        out["targeting"] = {
            "mean_accepted_steps": float(np.nanmean(acc)),
            "share_zero_accepted": float(np.nanmean(acc == 0)),
            "share_ge_10_accepted": float(np.nanmean(acc >= 10)),
        }

    e_uma, e_dft = _arr(items, "e_uma_nbr"), _arr(items, "neighbor_energy")
    m = np.isfinite(e_uma) & np.isfinite(e_dft)
    if m.any():
        d = (e_uma - e_dft)[m]
        n_at = _arr(items, "neighbor_n")[m]
        out["uma_vs_dft_neighbour"] = {
            "mean_offset_eV": float(d.mean()),
            "median_offset_eV": float(np.median(d)),
            "std_eV": float(d.std()),
            "mae_eV": float(np.abs(d).mean()),
            "mean_offset_eV_per_atom": float((d / np.maximum(n_at, 1)).mean()),
            "std_per_atom_eV": float((d / np.maximum(n_at, 1)).std()),
        }
        dft_gap = _arr(items, "abs_de_dft_neighbor")
        if np.isfinite(dft_gap).any():
            out["uma_vs_dft_neighbour"]["mean_abs_dE_dft_neighbour_to_query_eV"] = float(
                np.nanmean(dft_gap)
            )

    drift = _arr(items, "abs_err_uma_flow") - _arr(items, "abs_err_uma_targeted")
    drift[~np.isfinite(drift)] = np.nan
    diag = {}
    for key in ("type_change_frac", "vol_ratio_flow_over_targeted", "rms_disp_A"):
        v = _arr(items, key)
        if np.isfinite(v).any():
            x = np.abs(np.log(v)) if key.startswith("vol_ratio") else v
            diag[key] = {
                "median": float(np.nanmedian(v)),
                "spearman_with_energy_drift": spearman(x, drift),
            }
    if diag:
        out["flow_drift_diagnostics"] = diag
        out["flow_drift_diagnostics"]["median_energy_drift_eV"] = (
            float(np.nanmedian(drift)) if np.isfinite(drift).any() else float("nan")
        )
    return out


def print_report(r: dict) -> None:
    print(f"\n== {r['path']}\n   crystals={r['n_crystals']}  queries={r['n_queries']}")
    hdr = f"   {'stage':28s} {'mean':>7s} {'median':>7s} {'p90':>7s} {'best-k mean':>11s} {'<=0.2':>6s} {'<=1':>6s} {'<=5':>6s}"
    print(hdr)
    for name, row in r["stages"].items():
        print(
            f"   {name:28s} {row['mean']:7.2f} {row['median']:7.2f} {row['p90']:7.2f} "
            f"{row['best_of_k_mean']:11.2f} {row['within_0.2eV']:6.2f} {row['within_1eV']:6.2f} {row['within_5eV']:6.2f}"
        )
    if "targeting" in r:
        t = r["targeting"]
        print(f"   targeting: mean accepted steps {t['mean_accepted_steps']:.2f}, "
              f"zero accepted {t['share_zero_accepted']:.2f}, >=10 accepted {t['share_ge_10_accepted']:.2f}")
    if "uma_vs_dft_neighbour" in r:
        u = r["uma_vs_dft_neighbour"]
        print(f"   UMA - DFT on neighbours: mean {u['mean_offset_eV']:+.2f} eV, std {u['std_eV']:.2f}, "
              f"MAE {u['mae_eV']:.2f} ({u['mean_offset_eV_per_atom']:+.3f} +- {u['std_per_atom_eV']:.3f} eV/atom)")
    if "flow_drift_diagnostics" in r:
        d = r["flow_drift_diagnostics"]
        print(f"   flow drift (post - pre error): median {d['median_energy_drift_eV']:+.2f} eV")
        for k, v in d.items():
            if isinstance(v, dict):
                print(f"     {k:30s} median {v['median']:8.3f}   spearman vs drift {v['spearman_with_energy_drift']:+.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="run dirs (or queries.json files)")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    reports = [analyse(Path(p)) for p in args.paths]
    for r in reports:
        print_report(r)
    if args.out:
        Path(args.out).write_text(json.dumps(reports, indent=2))
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
