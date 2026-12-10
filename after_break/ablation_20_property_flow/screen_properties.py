#!/usr/bin/env python3
"""Batch headroom screen for RetFlow property choice (CPU, minutes).

For each candidate property, runs property-nearest AND energy-nearest retrieval
baselines (family-disjoint) and ranks by energy-start headroom + weak composition
R^2. Also reports property-start hard-subset size (queries with |dy|>eps).

    python after_break/ablation_20_property_flow/screen_properties.py \\
        --frames-root data/odac_nle150 \\
        --labels after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \\
        --out-dir after_break/ablation_20_property_flow/results/screen \\
        --family-disjoint

Writes:
  results/screen/<prop>_property_fd.json
  results/screen/<prop>_energy_fd.json
  results/screen/RANKING.json
  results/screen/RANKING.md
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Default eps: log1p uptake / wc → 0.1; eads → 0.05 eV; log_ratio → 0.1
DEFAULT_PROPS = [
    "h2o_up_mean",
    "co2_up_mean",
    "co2_up_20k",
    "co2_up_5k",
    "co2_wc_5_50",
    "co2_h2o_log_ratio",
    "eads_co2_min",
    "eads_h2o_min",
    "eads_co2_mean",
]


def eps_for(prop: str) -> float:
    if prop.startswith("eads_"):
        return 0.05
    return 0.1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--properties", nargs="*", default=None)
    ap.add_argument("--family-disjoint", action="store_true")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-tol", type=int, default=10)
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    import pandas as pd

    labels = pd.read_csv(args.labels)
    props = args.properties or [p for p in DEFAULT_PROPS if p in labels.columns]
    missing = [p for p in (args.properties or DEFAULT_PROPS) if p not in labels.columns]
    if missing:
        print(f"skip missing columns: {missing}")
    if not props:
        raise SystemExit("no properties to screen")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    script = Path(__file__).resolve().parent / "retrieval_property_baseline.py"
    rows = []

    for prop in props:
        n_lab = int(labels[prop].notna().sum())
        eps = eps_for(prop)
        print(f"\n=== {prop} (n={n_lab}, eps={eps}) ===", flush=True)
        for mode in ("property", "energy"):
            out = out_dir / f"{prop}_{mode}_fd.json"
            cmd = [
                args.python, "-u", str(script),
                "--frames-root", args.frames_root,
                "--labels", args.labels,
                "--property", prop,
                "--retrieve-by", mode,
                "--k", str(args.k),
                "--n-tol", str(args.n_tol),
                "--eps", str(eps),
                "--out", str(out),
            ]
            if args.family_disjoint:
                cmd.append("--family-disjoint-train")
            print(" ", " ".join(cmd), flush=True)
            r = subprocess.run(cmd, check=False)
            if r.returncode != 0 or not out.is_file():
                print(f"  FAILED {prop}/{mode}", flush=True)
                continue
            data = json.loads(out.read_text())
            u = (data.get("splits") or {}).get("test", {}).get("unseen_parent") or {}
            rec = (data.get("splits") or {}).get("test", {}).get("recommendation") or {}
            rows.append({
                "property": prop,
                "retrieve_by": mode,
                "eps": eps,
                "n_labelled_csv": n_lab,
                "n_unseen_test": u.get("n"),
                "comp_ridge_train_r2": data.get("comp_ridge_train_r2"),
                "median_best_abs_dy": u.get("median_best_abs_dy"),
                "frac_within_eps": u.get("frac_best_within_eps"),
                "headroom": rec.get("headroom_for_flow_on_y"),
                "not_near_copy": rec.get("neighbour_not_near_copy"),
                "suggest_train_flow": rec.get("suggest_train_flow"),
                "note": rec.get("note"),
                "json": str(out),
            })

    # Rank: prefer energy-start rows with high headroom + low comp R2
    energy = [r for r in rows if r["retrieve_by"] == "energy" and r.get("headroom") is not None]
    energy.sort(
        key=lambda r: (
            -(r["headroom"] or 0),
            (r["comp_ridge_train_r2"] or 1.0),
            -(r["not_near_copy"] or 0),
        )
    )
    prop_rows = [r for r in rows if r["retrieve_by"] == "property"]

    ranking = {
        "rule": "rank energy-start by headroom desc, then low comp R2; "
                "property-start: use hard subset (1-frac_within_eps) for beats metric",
        "go_gate": {
            "energy_headroom_min": 0.5,
            "comp_r2_max": 0.4,
            "suggest_train_flow": True,
        },
        "energy_start_ranked": energy,
        "property_start": prop_rows,
        "recommended": None,
    }
    for r in energy:
        if (
            (r.get("headroom") or 0) >= 0.5
            and (r.get("comp_ridge_train_r2") or 1) < 0.4
            and r.get("suggest_train_flow")
        ):
            ranking["recommended"] = r
            break
    if ranking["recommended"] is None and energy:
        ranking["recommended"] = energy[0]
        ranking["recommended_note"] = "no row cleared all gates; took best energy-start headroom"

    (out_dir / "RANKING.json").write_text(json.dumps(ranking, indent=2))

    lines = [
        "# Property screen ranking (family-disjoint, unseen test)",
        "",
        "## Energy-start (stress test: can flow move y?)",
        "",
        "| property | headroom | median\\|dy\\| | frac≤ε | comp R² | suggest |",
        "|---|---:|---:|---:|---:|:---:|",
    ]
    for r in energy:
        lines.append(
            f"| `{r['property']}` | {r.get('headroom')} | {r.get('median_best_abs_dy')} | "
            f"{r.get('frac_within_eps')} | {r.get('comp_ridge_train_r2')} | "
            f"{r.get('suggest_train_flow')} |"
        )
    lines += [
        "",
        "## Property-start (deployment; hard-subset = headroom)",
        "",
        "| property | hard-subset frac | median\\|dy\\| | frac≤ε | suggest |",
        "|---|---:|---:|---:|:---:|",
    ]
    for r in prop_rows:
        lines.append(
            f"| `{r['property']}` | {r.get('headroom')} | {r.get('median_best_abs_dy')} | "
            f"{r.get('frac_within_eps')} | {r.get('suggest_train_flow')} |"
        )
    rec = ranking.get("recommended")
    lines += ["", "## Recommended next RetFlow target", ""]
    if rec:
        lines.append(
            f"**`{rec['property']}`** (energy-start headroom={rec.get('headroom')}, "
            f"comp R²={rec.get('comp_ridge_train_r2')})"
        )
        lines.append("")
        lines.append(
            f"```bash\nABL20_PROP={rec['property']} ABL20_FD=1 ABL20_LABELS={args.labels} \\\n"
            f"  bash after_break/ablation_20_property_flow/pragya/submit.sh dual_beats\n```"
        )
    else:
        lines.append("_no recommendation_")
    (out_dir / "RANKING.md").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote {out_dir / 'RANKING.json'}")


if __name__ == "__main__":
    main()
