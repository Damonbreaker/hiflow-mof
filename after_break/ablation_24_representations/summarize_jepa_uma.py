#!/usr/bin/env python3
"""Tables for runs_jepa_uma/*.json (frozen-UMA / energy-gap JEPA). R2 and paired deltas live in each run's own
teacher space; decoded N / K and head-energy gap are in common units (blocks/atoms, eV)."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "runs_jepa_uma")
runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
order = ["base", "gap0", "gap1", "gap2", "gap10", "gap20", "mask0", "mask50", "mask100", "noise10", "noise50", "ema99",
         "beta01", "beta10", "h256", "rank50", "mpnn_gap5", "mpnn_gap0"]
names = [n for n in order if n in runs] + [n for n in runs if n not in order]
lines = []
gaps = sorted({k for r in runs.values() for k in r["regimes"]}, key=lambda s: float(s[3:]))
for g in gaps:
    lines.append(f"\n### test pairs with neighbour |dE| >= {g[3:]} eV (nearest beyond the gap), structure-NOVEL pairs")
    lines.append(f"{'run':10s} | {'R2 jepa':>8s} {'R2 copy':>8s} {'R2 eprior':>9s} | {'N jepa':>7s} {'N copy':>7s} {'N eprior':>8s} {'N trueZ':>7s} | "
                 f"{'K jepa':>7s} {'K copy':>7s} {'K eprior':>8s} {'K trueZ':>7s} | {'dE gap jepa':>11s} {'trueZ':>6s} | {'jepa - eprior (z-MSE) [95% CI]':>34s}")
    for n in names:
        r = runs[n]
        if g not in r["regimes"]:
            continue
        x = r["regimes"][g]
        if "novel" not in x["r2_vs_mean"]:
            continue
        r2, dec, p = x["r2_vs_mean"]["novel"], x["decode"], x["paired"]["novel"]["jepa-energy_prior"]
        nov = lambda k: dec[k].get("novel", dec[k]["all"])
        lines.append(f"{n:10s} | {r2['jepa']:+8.3f} {r2['copy']:+8.3f} {r2['energy_prior']:+9.3f} | "
                     f"{nov('jepa')['mae_N']:7.2f} {nov('copy')['mae_N']:7.2f} {nov('energy_prior')['mae_N']:8.2f} {dec['true_z']['all']['mae_N']:7.2f} | "
                     f"{nov('jepa')['mae_K']:7.2f} {nov('copy')['mae_K']:7.2f} {nov('energy_prior')['mae_K']:8.2f} {dec['true_z']['all']['mae_K']:7.2f} | "
                     f"{nov('jepa')['head_energy_gap_eV']:11.2f} {dec['true_z']['all']['head_energy_gap_eV']:6.2f} | "
                     f"{p['delta']:+9.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]")
text = "\n".join(lines)
print(text)
(d.parent / "summary_jepa_uma.txt").write_text(text + "\n")
