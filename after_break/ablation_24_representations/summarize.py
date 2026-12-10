#!/usr/bin/env python3
"""Tables for Ablation 24 from runs/*.json.

    python after_break/ablation_24_representations/summarize.py [runs_dir]
"""
import json
import sys
from pathlib import Path

REPS = ["bag_atom", "bag_block", "net", "block", "atom", "hier", "scalar"]
runs = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "runs")


def load(rep, task):
    p = runs / f"{rep}_{task}.json"
    return json.loads(p.read_text()) if p.is_file() else None


e = {r: load(r, "energy") for r in REPS}
ref = next((v for v in e.values() if v), None)
print("== energy: residual r = E - eps.composition on unseen-parent test frames (eV; lower is better) ==")
if ref:
    b = ref["baselines"]
    print(f"composition only     RMSE {b['composition_only_rmse_test_unseen']:.3f}  MAE {b['composition_only_mae_test_unseen']:.3f}")
    print(f"block-type ridge     RMSE {b['block_type_ridge_rmse_test_unseen']:.3f}  MAE {b['block_type_ridge_mae_test_unseen']:.3f}")
print(f"{'rep':10s} {'params':>8s} {'nodes+edges':>12s} {'epochs':>6s} {'val':>7s} {'test RMSE':>10s} {'MAE':>7s}   RMSE - ridge [95% CI over parents]")
for r in REPS:
    v = e[r]
    if not v:
        continue
    g = v["test_rmse_minus_block_ridge"]
    size = v["size_per_crystal"].get(r, float("nan"))
    print(f"{r:10s} {v['n_params']:8d} {size:12.0f} {v['epochs_run']:6d} {v['best_val_rmse_unseen']:7.3f} {v['test_rmse_unseen']:10.3f} {v['test_mae_unseen']:7.3f}   {g['delta']:+.3f} [{g['ci95'][0]:+.3f},{g['ci95'][1]:+.3f}]")

d = {r: load(r, "dn") for r in REPS}
ref = next((v for v in d.values() if v), None)
print("\n== dN: predict N_query - N_neighbour from the neighbour structure + energies (test, unseen parents) ==")
if ref:
    print(f"pairs {ref['n_test_pairs']}  std(dN) {ref['test_dN_std']:.2f}")
    print(f"{'model':16s} {'MAE dN':>7s} {'RMSE dN':>8s} {'MAE dK':>7s} {'dK exact':>9s} {'|dN|<=2':>8s}")
    for name in ("zero", "mean", "scalar_gbm"):
        m = ref["baselines"][name]
        if isinstance(m, dict):
            print(f"{name:16s} {m['mae_dN']:7.2f} {m['rmse_dN']:8.2f} {m['mae_dK']:7.2f} {m['frac_dK_exact']:9.3f} {m['frac_dN_within2']:8.3f}")
    for r in REPS:
        v = d[r]
        if v:
            m = v["model"]
            print(f"{'mlp+' + r if r != 'scalar' else 'scalar mlp':16s} {m['mae_dN']:7.2f} {m['rmse_dN']:8.2f} {m['mae_dK']:7.2f} {m['frac_dK_exact']:9.3f} {m['frac_dN_within2']:8.3f}")
