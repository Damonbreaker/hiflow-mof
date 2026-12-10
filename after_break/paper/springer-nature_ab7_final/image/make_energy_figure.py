#!/usr/bin/env python3
"""Fig. 2: what an ODAC total-energy condition encodes, versus application labels.

a, DFT total energy against atom count for every ODAC N<=150 frame.
b, Parent-grouped 5-fold ridge R^2 from composition (+N, MOF type) for total
   energy, energy per atom, and the GCMC-derived uptake labels.

    python make_energy_figure.py --frames .../Nle150/all_frames.csv \
        --labels .../ablation_20_property_flow/labels/mof_labels.csv \
        --out energy_is_cardinality.pdf --json energy_is_cardinality.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[4] / "after_break" / "ablation_20_property_flow"))
from families import parent_id  # noqa: E402
from label_probe import best_lambda, composition_vector, r2, ridge_fit_predict  # noqa: E402


def grouped_r2(x, y, groups, seed=1):
    lam = best_lambda(x, y, groups)
    ids = np.unique(groups)
    np.random.default_rng(seed).shuffle(ids)
    pred = np.zeros_like(y)
    for f in np.array_split(ids, 5):
        te = np.isin(groups, f)
        pred[te] = ridge_fit_predict(x[~te], y[~te], x[te], lam)
    return r2(y, pred)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="energy_is_cardinality.pdf")
    ap.add_argument("--json", default="energy_is_cardinality.json")
    args = ap.parse_args()

    fr = pd.read_csv(args.frames)
    n = fr["natoms"].to_numpy(float)
    e = fr["energy"].to_numpy(float)
    corr = float(np.corrcoef(n, e)[0, 1])
    comps = [composition_vector(f) for f in fr["formula"]]
    elems = sorted({k for c in comps for k in c})
    xc = np.array([[c.get(k, 0.0) for k in elems] for c in comps])
    types = pd.get_dummies(fr["mof_type"]).to_numpy(float)
    x_comp = np.hstack([xc, n[:, None], types])
    g = np.array([parent_id(m) for m in fr["mof_name"]])

    res = {
        "n_frames": int(len(fr)),
        "n_mofs": int(fr["mof_name"].nunique()),
        "corr_energy_N": corr,
        "r2_energy_from_N": grouped_r2(n[:, None], e, g),
        "r2_energy_from_comp": grouped_r2(x_comp, e, g),
        "r2_energy_per_atom_from_comp": grouped_r2(x_comp, e / n, g),
    }

    lab = pd.read_csv(args.labels).set_index("mof_name")
    first = fr.sort_values("select_key").drop_duplicates("mof_name").set_index("mof_name")
    names = list(first.index)
    cm = [composition_vector(f) for f in first["formula"]]
    xm = np.hstack(
        [
            np.array([[c.get(k, 0.0) for k in elems] for c in cm]),
            first["natoms"].to_numpy(float)[:, None],
            pd.get_dummies(first["mof_type"]).to_numpy(float),
        ]
    )
    gm = np.array([parent_id(m) for m in names])
    for key, col in (("co2_uptake", "co2_up_mean"), ("h2o_uptake", "h2o_up_mean")):
        y = lab[col].reindex(names).to_numpy(float)
        ok = np.isfinite(y)
        yy = np.log1p(y[ok])
        res[f"r2_{key}_log1p_from_comp"] = grouped_r2(xm[ok], yy, gm[ok])
        res[f"n_{key}"] = int(ok.sum())
    Path(args.json).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.25, 1]})
    rng = np.random.default_rng(0)
    idx = rng.choice(len(fr), size=min(12000, len(fr)), replace=False)
    ax[0].scatter(n[idx], e[idx], s=2, alpha=0.25, color="#33658a", linewidths=0, rasterized=True)
    ax[0].set_xlabel("atoms per cell $N$")
    ax[0].set_ylabel("DFT total energy $E$ (eV)")
    ax[0].text(0.04, 0.06, f"Pearson $r$ = {corr:.3f}", transform=ax[0].transAxes)
    ax[0].set_title("a", loc="left", fontweight="bold")

    labels = ["$E$\n($N$ only)", "$E$\n(comp.)", "$E/N$\n(comp.)", "CO$_2$\nuptake", "H$_2$O\nuptake"]
    vals = [
        res["r2_energy_from_N"],
        res["r2_energy_from_comp"],
        res["r2_energy_per_atom_from_comp"],
        res["r2_co2_uptake_log1p_from_comp"],
        res["r2_h2o_uptake_log1p_from_comp"],
    ]
    cols = ["#33658a"] * 3 + ["#f26419"] * 2
    ax[1].bar(range(5), vals, color=cols, width=0.7)
    for i, v in enumerate(vals):
        ax[1].text(i, max(v, 0) + 0.02, f"{v:.2f}", ha="center", fontsize=7)
    ax[1].set_xticks(range(5))
    ax[1].set_xticklabels(labels, fontsize=6.5)
    ax[1].set_ylim(0, 1.12)
    ax[1].set_ylabel("held-out $R^{2}$ (parent-grouped CV)")
    ax[1].set_title("b", loc="left", fontweight="bold")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
