#!/usr/bin/env python3
"""Tables for runs_jepa_geom/*.json (trainable PaiNN / GemNet-OC JEPA), plus UMA/MPNN controls
from runs_jepa_uma/*.json for side-by-side comparison on structure-novel test pairs.

Writes ``summary_jepa_geom.txt`` in the parent of the runs directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> None:
    here = Path(__file__).resolve().parent
    d = Path(sys.argv[1] if len(sys.argv) > 1 else here / "runs_jepa_geom")
    geom_runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}

    uma_dir = here / "runs_jepa_uma"
    ctrl_names = ["mpnn_gap5", "mpnn_gap0", "base", "rank50", "mask100"]
    ctrl_runs = {}
    if uma_dir.is_dir():
        for name in ctrl_names:
            p = uma_dir / f"{name}.json"
            if p.exists():
                ctrl_runs[f"ctrl:{name}"] = json.loads(p.read_text())

    all_runs = {**geom_runs, **ctrl_runs}
    if not geom_runs:
        print(f"No JSON runs found in {d}")
        return

    order = [
        "painn_base", "painn_base_s1", "painn_base_s2",
        "painn_mask100", "painn_gap0", "painn_rank50",
        "gemnet_oc_base", "gemnet_oc_mask100",
    ]
    names = [n for n in order if n in geom_runs] + [n for n in sorted(geom_runs) if n not in order]
    names += list(ctrl_runs.keys())

    gaps = sorted({k for r in all_runs.values() for k in r["regimes"]}, key=lambda s: float(s[3:]))
    lines = []

    # Per-run header: encoder, params, epochs, timing, trueZ dE gap
    lines.append("### Run metadata and true-structure teacher encoder quality (test)")
    lines.append(
        f"{'run':20s} | {'encoder':10s} {'params':>10s} {'ep':>3s} {'ep_s':>6s} | "
        f"{'trueZ dE':>8s} {'trueZ N':>7s} {'trueZ K':>7s}"
    )
    for n in names:
        r = all_runs[n]
        a = r.get("args", {})
        enc = a.get("encoder", "?")
        ep = len(r.get("history", []))
        ep_s = r.get("epoch_sec_mean", 0.0)
        if not ep_s and r.get("history"):
            ep_s = r["history"][-1].get("sec", 0.0) / max(ep, 1)
        g0 = next(iter(r["regimes"].values()))
        tz = g0["decode"]["true_z"]["all"]
        lines.append(
            f"{n:20s} | {enc:10s} {r.get('n_params', 0):10,d} {ep:3d} {ep_s:6.1f} | "
            f"{tz['head_energy_gap_eV']:8.2f} {tz['mae_N']:7.2f} {tz['mae_K']:7.2f}"
        )

    for g in gaps:
        lines.append(f"\n### test pairs with neighbour |dE| >= {g[3:]} eV (nearest beyond the gap), structure-NOVEL pairs")
        lines.append(
            f"{'run':20s} | {'R2 jepa':>8s} {'R2 copy':>8s} {'R2 eprior':>9s} | "
            f"{'N jepa':>7s} {'N copy':>7s} {'N eprior':>8s} {'N trueZ':>7s} | "
            f"{'K jepa':>7s} {'K copy':>7s} {'K eprior':>8s} {'K trueZ':>7s} | "
            f"{'dE gap jepa':>11s} {'trueZ':>6s} | {'jepa - eprior (z-MSE) [95% CI]':>34s}"
        )
        for n in names:
            r = all_runs[n]
            if g not in r["regimes"]:
                continue
            x = r["regimes"][g]
            if "novel" not in x["r2_vs_mean"]:
                continue
            r2, dec, p = x["r2_vs_mean"]["novel"], x["decode"], x["paired"]["novel"]["jepa-energy_prior"]
            nov = lambda k: dec[k].get("novel", dec[k]["all"])
            lines.append(
                f"{n:20s} | {r2['jepa']:+8.3f} {r2['copy']:+8.3f} {r2['energy_prior']:+9.3f} | "
                f"{nov('jepa')['mae_N']:7.2f} {nov('copy')['mae_N']:7.2f} {nov('energy_prior')['mae_N']:8.2f} {dec['true_z']['all']['mae_N']:7.2f} | "
                f"{nov('jepa')['mae_K']:7.2f} {nov('copy')['mae_K']:7.2f} {nov('energy_prior')['mae_K']:8.2f} {dec['true_z']['all']['mae_K']:7.2f} | "
                f"{nov('jepa')['head_energy_gap_eV']:11.2f} {dec['true_z']['all']['head_energy_gap_eV']:6.2f} | "
                f"{p['delta']:+9.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]"
            )

    text = "\n".join(lines)
    print(text)
    out_path = d.parent / "summary_jepa_geom.txt"
    out_path.write_text(text + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
