#!/usr/bin/env python3
"""Table of the JEPA sweep (runs_jepa/*.json). Within a run every number is in that run's own teacher space."""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "runs_jepa")
runs = {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}
order = ["base", "mask0", "mask25", "mask75", "mask100", "noise0", "noise50", "ema90", "ema999", "beta01", "beta10",
         "rank50", "scratch", "hier", "block"]
names = [n for n in order if n in runs] + [n for n in runs if n not in order]
lines = []
for regime in ("nearest", "offset"):
    lines.append(f"\n### regime {regime} - structure-NOVEL test pairs (z-space R2 vs train mean; decoded-N MAE; paired jepa - energy_prior z-MSE)")
    lines.append(f"{'run':9s} {'ep':>3s} {'zstd':>5s} | {'R2 jepa':>8s} {'R2 copy':>8s} {'R2 eprior':>9s} | "
                 f"{'N jepa':>7s} {'N copy':>7s} {'N eprior':>8s} {'N trueZ':>7s} | {'dE gap':>7s} | {'jepa-eprior [95% CI]':>26s}")
    for n in names:
        r = runs[n]
        g = r["regimes"][regime]
        if "novel" not in g["r2_vs_mean"]:
            continue
        r2, dec, p = g["r2_vs_mean"]["novel"], g["decode"], g["paired"]["novel"]["jepa-energy_prior"]
        f = lambda k: dec[k].get("novel", dec[k]["all"])["mae_N"]
        lines.append(f"{n:9s} {len(r['history']):3d} {r['teacher_z_std_train']:5.2f} | {r2['jepa']:+8.3f} {r2['copy']:+8.3f} {r2['energy_prior']:+9.3f} | "
                     f"{f('jepa'):7.2f} {f('copy'):7.2f} {f('energy_prior'):8.2f} {dec['true_z']['all']['mae_N']:7.2f} | "
                     f"{dec['jepa']['novel']['head_energy_gap_eV']:7.1f} | {p['delta']:+8.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]")
lines.append("\n### near-copy test pairs, nearest regime (jepa vs copy, paired z-MSE; positive = jepa worse)")
for n in names:
    g = runs[n]["regimes"]["nearest"]
    if "near_copy" in g["paired"]:
        p = g["paired"]["near_copy"]["jepa-copy"]
        lines.append(f"{n:9s} copy z-MSE {g['z_mse']['near_copy']['copy']:.3f}  jepa {g['z_mse']['near_copy']['jepa']:.3f}  "
                     f"delta {p['delta']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]")
text = "\n".join(lines)
print(text)
(d.parent / "summary_jepa.txt").write_text(text + "\n")
