#!/usr/bin/env python3
"""Data figures for the ICML paper (Figs. 3-9), unified visual language (see icml_fig_style.py).

Reads only existing result JSONs / showcase CIFs (read-only); every number is identical to the paper tables.
Run:  PYTHONPATH=/tmp/ase_shim python make_icml_figures.py [--only funnel parity pareto uma ablations structures pore]
Output: <out-dir>/<stem>.pdf (+png).  Default out-dir: ../paper/icml2027/image
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

import icml_fig_style as S
from icml_fig_style import (CORAL, CORAL_L, GRID, INK, NAVY, NAVY_L, SLATE, SLATE_L, TEAL, TEAL_L, plt, save,
                            style_axes)

HERE = Path(__file__).resolve().parent
BASE = HERE / "icml_baselines"
DEFAULT_OUT = HERE.parent / "paper" / "icml2027" / "image"


def _f(x, default=float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _load(p: Path) -> dict:
    return json.loads(p.read_text().replace("NaN", "null").replace("Infinity", "null"))


# --------------------------------------------------------------------------------------------- Fig. 3 funnel
def fig_funnel(out: Path) -> None:
    fig = plt.figure(figsize=(S.TXT_W, 2.25))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 0.88], left=0.085, right=0.995, top=0.875, bottom=0.215, wspace=0.10)
    ax = fig.add_subplot(gs[0])
    # Observed assembly: 2,161 built of 2,207 attempted (97.9%); not 2,278×0.979.
    stages = ["Checked", "Buildable", "Assembled"]
    vals = [5034, 2278, 2161]
    cols = [SLATE_L, TEAL, NAVY]
    y = np.arange(3)
    ax.barh(y, vals, color=cols, edgecolor="white", height=0.62, zorder=2)
    ax.set_yticks(y, stages)
    ax.invert_yaxis()
    ax.set_xlim(0, 7400)
    ax.set_xticks([0, 2000, 4000, 6000])
    ax.set_xticklabels(["0", "2,000", "4,000", "6,000"])
    labs_v = ["5,034", "2,278", "2,161  (97.9% of 2,207)"]
    for i, v in enumerate(vals):
        ax.text(v + 100, i, labs_v[i], va="center", fontsize=S.FS_LABEL, fontweight="bold", color=INK)
    ax.set_xlabel("Number of recipes")
    S.panel_title(ax, "(a) Deterministic buildability pre-check")
    style_axes(ax, "x")
    rej = ("Rejected (2,756), top causes:\n"
           "Missing linker consensus: 705\n"
           "Unused topology code: 672\n"
           "Node RMSD > 0.50 Å: 482\n"
           "Missing metal SBU: 378")
    ax.text(7330, 1.52, rej, ha="right", va="center", fontsize=S.FS_NOTE, color=INK, linespacing=1.45,
            bbox=dict(boxstyle="round,pad=0.35", fc=S.PANEL, ec=S.EDGE, lw=0.7), zorder=5)

    axd = fig.add_subplot(gs[1])
    sizes = [524, 377, 266]
    labs = ["Strictly novel vs. full ARC", "Linker-order permutations", "Zero-shot ARC recovery"]
    colors = [NAVY, CORAL, TEAL]
    axd.pie(sizes, colors=colors, startangle=90, counterclock=False, radius=1.0,
            wedgeprops=dict(width=0.40, edgecolor="white", linewidth=1.2))
    axd.text(0, 0.07, "1,167", ha="center", va="center", fontsize=10, fontweight="bold", color=NAVY)
    axd.text(0, -0.2, "distinct", ha="center", va="center", fontsize=S.FS_NOTE + 0.5, color=NAVY)
    axd.set_xlim(-1.08, 3.35)
    axd.set_ylim(-1.1, 1.1)
    axd.set_aspect("equal")
    axd.axis("off")
    tot = sum(sizes)
    for k, (s_, lab, c) in enumerate(zip(sizes, labs, colors)):
        yy = 0.62 - 0.62 * k
        axd.add_patch(plt.Rectangle((1.22, yy - 0.075), 0.14, 0.15, fc=c, ec="none"))
        axd.text(1.45, yy + 0.075, lab, va="center", ha="left", fontsize=S.FS_NOTE + 0.3, color=INK)
        axd.text(1.45, yy - 0.125, f"{s_}  ({100 * s_ / tot:.0f}%)", va="center", ha="left", fontsize=S.FS_NOTE + 0.3,
                 fontweight="bold", color=c)
    axd.set_title("(b) Full-ARC novelty of distinct recipes", loc="left", fontsize=S.FS_TITLE, fontweight="bold",
                  pad=4, x=0.0)
    save(fig, out / "fig2_novelty_buildability_funnel")


# --------------------------------------------------------------------------------------------- Fig. 4 parity
def fig_parity(out: Path) -> None:
    sentinel = HERE / "sprint2_out" / "owns_fig1_parity_and_controls"
    if sentinel.is_file():
        print("[make_icml_figures] skip legacy fig_parity (owned by generate_sprint2_diagnostics.py)")
        return
    arms = ["Selected\n(Ours)", "Training\nmean", "Random\nin-pool", "Random\nbuildable"]
    mae_all = [0.540, 0.646, 0.644, 0.751]
    mae_all_ci = [(0.521, 0.560), (0.630, 0.662), (0.622, 0.664), (0.727, 0.773)]
    mae_sn = [0.658, 0.753, 0.835, 0.996]
    mae_sn_ci = [(0.623, 0.695), (0.722, 0.783), (0.798, 0.873), (0.956, 1.038)]
    r_all = [0.517, np.nan, 0.360, 0.007]
    r_all_ci = [(0.493, 0.541), None, (0.338, 0.382), (-0.006, 0.021)]
    r_sn = [0.525, np.nan, 0.341, 0.004]
    r_sn_ci = [(0.488, 0.562), None, (0.310, 0.375), (-0.017, 0.026)]
    colors = [NAVY, SLATE, TEAL, CORAL]

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.TXT_W, 2.7), gridspec_kw=dict(
        left=0.105, right=0.995, top=0.835, bottom=0.19, wspace=0.22, width_ratios=[0.92, 1.18]))
    y = np.arange(4)
    h = 0.36
    for i in range(4):
        ax.barh(y[i] - h / 2, mae_all[i], height=h, color=colors[i], edgecolor="white", lw=0.4, zorder=2)
        ax.barh(y[i] + h / 2, mae_sn[i], height=h, color=colors[i], alpha=0.42, hatch="//////", edgecolor="white",
                lw=0.0, zorder=2)
        ax.plot(mae_all_ci[i], [y[i] - h / 2] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=3)
        ax.plot(mae_sn_ci[i], [y[i] + h / 2] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=3)
        for xv, yv, v in ((mae_all_ci[i][1], y[i] - h / 2, mae_all[i]), (mae_sn_ci[i][1], y[i] + h / 2, mae_sn[i])):
            ax.text(xv + 0.025, yv, f"{v:.3f}", va="center", ha="left", fontsize=S.FS_NOTE, color=INK)
    ax.set_yticks(y, arms)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.32)
    ax.set_xlabel("MAE (mmol/g, lower is better)")
    S.panel_title(ax, "(a) Property MAE (95% CI)")
    style_axes(ax, "x")

    x = np.arange(4)
    w = 0.36
    for i in range(4):
        for off, vals, cis, hatch, alpha in ((-w / 2, r_all, r_all_ci, None, 1.0), (w / 2, r_sn, r_sn_ci, "//////", 0.42)):
            v, ci = vals[i], cis[i]
            if not math.isfinite(v):
                bx.text(x[i] + off, 0.012, "n/a", ha="center", va="bottom", fontsize=S.FS_NOTE, color=SLATE)
                continue
            bx.bar(x[i] + off, v, width=w, color=colors[i], alpha=alpha, hatch=hatch, edgecolor="white", lw=0.0 if hatch else 0.4,
                   zorder=2)
            bx.plot([x[i] + off] * 2, ci, color=INK, lw=0.9, zorder=3)
            bx.text(x[i] + off + (0.15 if off < 0 else -0.15), ci[1] + 0.018, f"{v:.3f}",
                    ha="right" if off < 0 else "left", va="bottom", fontsize=S.FS_NOTE - 0.4, color=INK)
    bx.set_xticks(x, arms)
    bx.set_ylabel("Pearson $r$")
    bx.set_ylim(-0.05, 0.70)
    bx.axhline(0, color=SLATE, lw=0.6, zorder=1)
    S.panel_title(bx, "(b) Property correlation (95% CI)")
    style_axes(bx, "y")
    bx.annotate("Strictly novel: MAE 0.658,\n$r$ = 0.525 (random buildable: 0.996)", xy=(0 + w / 2 + 0.17, 0.51),
                xytext=(1.0, 0.585), fontsize=S.FS_NOTE, color=NAVY, ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.8, shrinkA=0, shrinkB=1, mutation_scale=7))

    from matplotlib.patches import Patch
    hs = [Patch(fc=NAVY, ec="white", label="All de novo ($n{=}4{,}331$)"),
          Patch(fc=NAVY, alpha=0.42, hatch="//////", ec="white", label="Strictly novel ($n{=}1{,}682$)")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=S.FS_LABEL,
               handlelength=1.6, columnspacing=2.2, handletextpad=0.5, borderaxespad=0.0)
    save(fig, out / "fig1_parity_and_controls")


# --------------------------------------------------------------------------------------------- Fig. 5 pareto
def _fam(name: str) -> str:
    n = name.lower()
    if "hiflow" in n:
        return "ours"
    if "cond-ar" in n or "cvae" in n:
        return "neural"
    if "reticular" in n or "knn" in n:
        return "heur"
    if "random" in n:
        return "ref"
    return "train"


def _short(n: str) -> str:
    return (n.replace("HiFlow-MOF (Ours)", "HiFlow-MOF").replace("Cond-AR (MOFGPT-style)", "Cond-AR")
            .replace("Random Buildable", "Random").replace("Training Mean", "Train. mean")
            .replace("Reticular-GA", "Ret.-GA"))


def fig_pareto(out: Path) -> None:
    summary = _load(BASE / "run_5k" / "baselines_summary.json")
    methods = summary.get("methods") or []
    by = {m["method"]: m for m in methods}
    train_mae = _f(by.get("Training Mean", {}).get("all_denovo_mae"), 0.639)

    fig, axs = plt.subplots(1, 3, figsize=(S.TXT_W, 2.55), gridspec_kw=dict(
        left=0.062, right=0.995, top=0.90, bottom=0.185, wspace=0.62, width_ratios=[1.0, 1.0, 0.93]))
    ax, bx, cx = axs

    # (a) Pareto: baselines coral (shape = family), ours navy
    sty = {"ours": (NAVY, "*", 90), "neural": (CORAL, "s", 26), "heur": ("#E08E6D", "D", 22), "ref": (SLATE, "o", 22)}
    off = {"HiFlow-MOF (Ours)": (0.025, 0.012, "left"), "Cond-AR (MOFGPT-style)": (-0.02, 0.045, "right"),
           "Cond-CVAE": (0.0, 0.05, "center"), "Reticular-GA": (-0.02, 0.04, "right"),
           "kNN-Mutate": (0.03, 0.02, "left"), "Random Buildable": (0.03, 0.03, "left")}
    ax.axhspan(0.38, 0.62, xmin=0, xmax=0.3, color=NAVY, alpha=0.07, lw=0, zorder=0)
    for m in methods:
        fam = _fam(m["method"])
        if fam == "train":
            continue
        mae, r = _f(m.get("strict_novel_mae")), _f(m.get("strict_novel_r"))
        if not (math.isfinite(mae) and math.isfinite(r)):
            continue
        c, mk, sz = sty[fam]
        ax.scatter(mae, r, c=c, marker=mk, s=sz, edgecolors="white", linewidths=0.5, zorder=4)
        dx, dy, ha = off.get(m["method"], (0.02, 0.03, "left"))
        ax.text(mae + dx, r + dy, _short(m["method"]), fontsize=S.FS_NOTE, color=c if fam != "ref" else INK, ha=ha,
                va="center", fontweight="bold" if fam == "ours" else "normal", zorder=5)
        if fam == "ours":
            ours = (mae, r)
    ax.annotate("3.1$\\times$ correlation gain", xy=ours, xytext=(0.80, 0.40), fontsize=S.FS_NOTE, color=NAVY,
                fontweight="bold", ha="left", va="center",
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.8, shrinkA=1, shrinkB=4, mutation_scale=7,
                                connectionstyle="arc3,rad=0.12"))
    ax.set_xlim(0.55, 1.18)
    ax.set_ylim(-0.04, 0.66)
    ax.set_xlabel("Strict-novel MAE (mmol/g) $\\downarrow$")
    ax.set_ylabel("Strict-novel Pearson $r$ $\\uparrow$")
    S.panel_title(ax, "(a) Strict-novel Pareto")
    style_axes(ax, "both")

    # (b),(c) paired bars
    def bars(a, order, k_sn, k_dn, xlab, xlim, title, ref=None):
        rows = [by[n] for n in order if n in by]
        y = np.arange(len(rows))
        h = 0.36
        for i, m in enumerate(rows):
            ours = _fam(m["method"]) == "ours"
            c_sn, c_dn = (NAVY, NAVY_L) if ours else (CORAL, CORAL_L)
            if m["method"] == "Training Mean":
                c_dn = SLATE_L
            v_sn, v_dn = _f(m.get(k_sn)), _f(m.get(k_dn))
            if math.isfinite(v_sn):
                a.barh(y[i] - h / 2, v_sn, height=h, color=c_sn, zorder=2)
            if math.isfinite(v_dn):
                a.barh(y[i] + h / 2, v_dn, height=h, color=c_dn, zorder=2)
            if ours:
                a.text(v_sn + xlim * 0.012, y[i] - h / 2, f"{v_sn:.3f}", fontsize=S.FS_NOTE, color=NAVY, va="center",
                       fontweight="bold")
                if k_dn.endswith("mae"):
                    a.text(v_dn - xlim * 0.012, y[i] + h / 2, f"{v_dn:.3f}", fontsize=S.FS_NOTE, color=NAVY,
                           va="center", ha="right", fontweight="bold")
                else:
                    a.text(v_dn + xlim * 0.012, y[i] + h / 2, f"{v_dn:.3f}", fontsize=S.FS_NOTE, color=NAVY,
                           va="center", fontweight="bold")
        a.set_yticks(y, [_short(m["method"]) for m in rows])
        a.invert_yaxis()
        a.set_xlim(0, xlim)
        a.set_xlabel(xlab)
        S.panel_title(a, title)
        style_axes(a, "x")
        return rows

    order = ["HiFlow-MOF (Ours)", "Cond-AR (MOFGPT-style)", "Cond-CVAE", "Reticular-GA", "kNN-Mutate",
             "Random Buildable", "Training Mean"]
    bars(bx, order, "strict_novel_mae", "all_denovo_mae", "MAE (mmol/g) $\\downarrow$", 1.28, "(b) Error (MAE)")
    bx.axvline(train_mae, color=SLATE, ls="--", lw=0.9, zorder=3)
    bx.text(train_mae + 0.02, 6.62, f"Train. mean {train_mae:.3f}", fontsize=S.FS_NOTE, color=SLATE, va="center",
            ha="left", fontweight="bold")
    bx.set_ylim(6.95, -0.6)
    bars(cx, order[:-1], "strict_novel_r", "all_denovo_r", "Pearson $r$ $\\uparrow$", 0.66, "(c) Correlation ($r$)")
    cx.set_ylim(5.6, -0.6)
    from matplotlib.patches import Patch
    leg = [Patch(fc=SLATE, label="Strictly novel (dark)"), Patch(fc=SLATE_L, label="All de novo (light)")]
    cx.legend(handles=leg, loc="lower right", fontsize=S.FS_NOTE, handlelength=1.1, borderaxespad=0.1)
    save(fig, out / "fig_main_benchmark_pareto")


# --------------------------------------------------------------------------------------------- Fig. 6 UMA LOO
def fig_uma(out: Path) -> None:
    labels = ["As-Assembled (PORMake)", "Uncoupled Chunk Flow", "SHCF w/o Periodic Halo", "SHCF w/o Sequential Order",
              "SHCF w/o Physics Loss", "SHCF (Rigid-Noise Prior)", "SHCF (0.15 Å / 5°)", "SHCF (Ours)"]
    f0 = [18.0, 34.0, 18.0, 18.0, 18.0, 21.7, 13.3, 11.3]
    de = [0.186, 0.493, 0.121, 0.113, 0.134, 0.175, 0.143, 0.110]
    colors = [SLATE, CORAL, "#E7A68D", "#E09B7E", "#D68A6A", SLATE_L, "#5F7899", NAVY]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.TXT_W, 2.5), gridspec_kw=dict(
        left=0.185, right=0.995, top=0.93, bottom=0.17, wspace=0.62))
    yp = np.arange(len(labels))
    for a, vals, xl, ttl, fmt, xmax in ((ax, f0, r"Median $F_0$ (eV/Å, lower is better)", "(a) UMA initial force", "{:.1f}", 42),
                                        (bx, de, r"Median $|\mathrm{d}E|$/atom (eV)", "(b) UMA energy change", "{:.3f}", 0.66)):
        a.barh(yp, vals, color=colors, edgecolor="white", height=0.68, zorder=2)
        a.set_yticks(yp, labels)
        a.invert_yaxis()
        a.set_xlim(0, xmax)
        a.set_xlabel(xl)
        S.panel_title(a, ttl)
        style_axes(a, "x")
        for i, v in enumerate(vals):
            ours = i == len(vals) - 1
            a.text(v + xmax * 0.015, i, fmt.format(v), va="center", fontsize=S.FS_NOTE,
                   fontweight="bold" if ours else "normal", color=NAVY if ours else INK)
        a.get_yticklabels()[-1].set_fontweight("bold")
        a.get_yticklabels()[-1].set_color(NAVY)
    bx.set_yticklabels([])
    ax.text(0.99, 0.05, "$n{=}19$ higher-strain slice", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=S.FS_NOTE, color=SLATE, style="italic")
    bx.annotate("($n{=}19$ slice: 175 FIRE steps,\n84% conv., 16/19 wins)", xy=(0.085, 6.68), xytext=(0.275, 5.55),
                fontsize=S.FS_NOTE, color=NAVY, va="center", ha="left",
                bbox=dict(boxstyle="round,pad=0.3", fc="#EEF2F8", ec=NAVY, lw=0.6),
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.8, mutation_scale=7, shrinkA=0, shrinkB=2))
    save(fig, out / "fig3_uma_3way_comparison")


# --------------------------------------------------------------------------------------------- Fig. 7 ablations
def fig_ablations(out: Path) -> None:
    hf = _load(BASE / "ablation_hardflow_ab32.json")
    nfe = _load(BASE / "ablation_nfe_sweep_stage1.json")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(S.TXT_W, 2.55), gridspec_kw=dict(
        left=0.075, right=0.925, top=0.80, bottom=0.235, wspace=0.34))
    by = {a["arm"]: a for a in hf["arms"]}
    order = ["nominal", "projection_late", "hardflow_tstart_0.85", "hardflow_tstart_0.70", "hardflow_tstart_0.50"]
    rows = [by[k] for k in order if k in by]
    labels = []
    for a in rows:
        k = a["arm"]
        labels.append("Nominal" if k == "nominal" else "Late proj.\n($t{=}1$)" if k == "projection_late"
                      else "HardFlow\n($t_{\\mathrm{s}}{=}" + k.split("_")[-1] + "$)")
    x = np.arange(len(rows))
    w = 0.37
    v06 = [_f(a["valid_0.6A_pct"]) for a in rows]
    v85 = [_f(a["valid_0.85A_pct"]) for a in rows]
    b1 = ax.bar(x - w / 2, v06, width=w, color=TEAL_L, label=r"$\geq 0.60$ Å", zorder=2)
    b2 = ax.bar(x + w / 2, v85, width=w, color=TEAL, label=r"$\geq 0.85$ Å", zorder=2)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.7, f"{r.get_height():.0f}%", ha="center",
                    va="bottom", fontsize=S.FS_NOTE)
    ax.set_xticks(x, labels, fontsize=S.FS_NOTE + 0.3)
    ax.set_ylabel("Clash-free validity (%; axis from 70)")
    ax.set_ylim(70, 113)
    ax.set_yticks([70, 80, 90, 100])
    nom, best = by["nominal"], by["hardflow_tstart_0.50"]
    ax.text(0.5, 0.985,
            f"$n{{=}}{int(hf.get('n_structures') or 500)}$:  $\\geq$0.85 Å  {nom['valid_0.85A_pct']:.1f}% $\\rightarrow$ "
            f"{best['valid_0.85A_pct']:.1f}%;   P05  {nom['min_dist_p05']:.3f} $\\rightarrow$ {best['min_dist_p05']:.3f} Å",
            transform=ax.transAxes, fontsize=S.FS_NOTE, ha="center", va="top", color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc=S.PANEL, ec=S.EDGE, lw=0.6))
    S.panel_title(ax, "(a) HardFlow on frozen SHCF", pad=20)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=S.FS_TICK, handlelength=1.1,
              columnspacing=1.6, borderaxespad=0.1)
    style_axes(ax, "y")

    arms = sorted(nfe["arms"], key=lambda a: int(a["n_steps"]))
    steps = [int(a["n_steps"]) for a in arms]
    ms = [_f(a["ms_per_query"]) for a in arms]
    mae = [_f(a["cached_strict_mae"]) for a in arms]
    rr = [_f(a["cached_strict_r"]) for a in arms]
    xs = np.arange(len(steps), dtype=float)
    bx2 = bx.twinx()
    l1 = bx.plot(xs, mae, "-o", color=CORAL, lw=1.4, ms=4.2, label="Strict-novel MAE $\\downarrow$", zorder=3)
    l2 = bx2.plot(xs, rr, "-s", color=NAVY, lw=1.4, ms=4.0, label="Strict-novel $r$ $\\uparrow$", zorder=3)
    bx.set_xticks(xs, [f"$S{s}$\n({m:.0f} ms)" for s, m in zip(steps, ms)], fontsize=S.FS_NOTE + 0.3)
    i20 = steps.index(20)
    bx.scatter([xs[i20]], [mae[i20]], s=95, facecolors="none", edgecolors=CORAL, lw=1.3, zorder=4)
    bx2.scatter([xs[i20]], [rr[i20]], s=95, facecolors="none", edgecolors=NAVY, lw=1.3, zorder=4)
    bx.annotate(f"operating point\nMAE = {mae[i20]:.3f}\n$r$ = {rr[i20]:.3f}", xy=(xs[i20] - 0.1, mae[i20] - 0.004),
                xytext=(2.7, 0.567), fontsize=S.FS_NOTE, color=CORAL, ha="center", va="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.9, mutation_scale=7, shrinkA=2, shrinkB=2,
                                connectionstyle="arc3,rad=0.0"), zorder=6)
    i50 = steps.index(50)
    bx.annotate("no MAE gain", xy=(xs[i50], mae[i50] + 0.006), xytext=(xs[i50] - 0.3, 0.668), fontsize=S.FS_NOTE,
                color=SLATE, ha="center", va="center",
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.7, mutation_scale=6, shrinkA=1, shrinkB=1))
    bx.set_xlabel("Euler steps $S$ (latency per query)", labelpad=4)
    bx.set_ylabel("Strict-novel MAE $\\downarrow$", color=CORAL)
    bx2.set_ylabel("Strict-novel Pearson $r$ $\\uparrow$", color=NAVY)
    bx.tick_params(axis="y", colors=CORAL)
    bx2.tick_params(axis="y", colors=NAVY)
    bx.set_xlim(-0.35, len(steps) - 0.65)
    bx.set_ylim(0.50, 0.78)
    bx2.set_ylim(-0.45, 0.72)
    for a_ in (bx, bx2):
        a_.spines["top"].set_visible(False)
    bx2.spines["right"].set_visible(True)
    bx2.spines["right"].set_linewidth(0.8)
    S.panel_title(bx, "(b) Stage-1 Euler NFE trade-off", pad=20)
    bx.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              fontsize=S.FS_TICK, handlelength=1.4, columnspacing=1.6, borderaxespad=0.1)
    bx.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    save(fig, out / "fig_ablations_hardflow_nfe", pad_inches=0.09)


# --------------------------------------------------------------------------------------------- Fig. 9 pore
def fig_pore(out: Path) -> None:
    payload = _load(BASE / "eval_pore_realism.json")
    rows = [r for r in payload["rows"] if r.get("status") == "ok" and r.get("source") in ("arc", "as_assembled")]
    n_arc = sum(r["source"] == "arc" for r in rows)
    n_sn = sum(r["source"] == "as_assembled" for r in rows)
    fill = {"arc": SLATE_L, "as_assembled": NAVY}
    edge = {"arc": SLATE, "as_assembled": NAVY}
    alpha = {"arc": 0.95, "as_assembled": 0.55}
    lab = {"arc": f"ARC-MOF ($n{{=}}{n_arc}$)", "as_assembled": f"HiFlow-MOF strictly novel ($n{{=}}{n_sn}$)"}
    fig, axs = plt.subplots(2, 2, figsize=(S.TXT_W, 4.4), gridspec_kw=dict(
        left=0.065, right=0.985, top=0.885, bottom=0.095, wspace=0.17, hspace=0.62))
    axs = axs.ravel()

    def vals(key, s):
        v = np.array([r[key] for r in rows if r["source"] == s], float)
        return v[np.isfinite(v)]

    def hist(a, key, title, xl, bins=28):
        allv = np.concatenate([vals(key, s) for s in fill])
        hi = float(np.percentile(allv, 99.5))
        edges = np.linspace(allv.min(), hi, bins + 1)
        for s in ("arc", "as_assembled"):
            a.hist(vals(key, s), bins=edges, density=True, color=fill[s], alpha=alpha[s], edgecolor="white", linewidth=0.3,
                   zorder=2 if s == "arc" else 3)
        a.set_xlim(edges[0], hi)
        S.panel_title(a, title)
        a.set_xlabel(xl)
        style_axes(a, "y")

    hist(axs[0], "density_g_cm3", "(a) Density", r"g cm$^{-3}$")
    a = axs[1]
    for s in ("arc", "as_assembled"):
        a.hist(vals("void_frac_he", s), bins=24, density=True, color=fill[s], alpha=alpha[s] * 0.8, histtype="stepfilled",
               edgecolor="white", lw=0.3, zorder=2 if s == "arc" else 3)
    for s, c in (("arc", SLATE), ("as_assembled", CORAL)):
        a.hist(vals("void_frac_co2", s), bins=24, density=True, color=c, histtype="step", lw=1.4, zorder=4)
    S.panel_title(a, "(b) Void fraction (He fill, CO$_2$ outline)")
    a.set_xlabel("void fraction")
    style_axes(a, "y")
    hist(axs[2], "lcd_proxy_A", "(c) LCD proxy", "Å")
    hist(axs[3], "n_atoms", "(d) Atom count", "atoms per cell", bins=30)
    for a in axs:
        a.set_ylabel("probability density" if a in (axs[0], axs[2]) else "")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Patch(fc=fill["arc"], ec=SLATE, lw=0.5, label=lab["arc"]),
          Patch(fc=fill["as_assembled"], alpha=0.6, label=lab["as_assembled"]),
          Line2D([0], [0], color=SLATE, lw=1.4, label="ARC CO$_2$"),
          Line2D([0], [0], color=CORAL, lw=1.4, label="HiFlow CO$_2$")]
    fig.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.53, 1.0), ncol=4, fontsize=S.FS_NOTE,
               handlelength=1.3, columnspacing=1.2, handletextpad=0.5, borderaxespad=0.0)
    save(fig, out / "fig_pore_realism_audit", pad_inches=0.06)


# --------------------------------------------------------------------------------------------- Fig. 8 structures
def _tight_view(ax, atoms, elev=18, azim=35):
    """Non-cubic, data-tight limits so thin cells fill their axes (returns projected height / width)."""
    pos = atoms.get_positions()
    cell = np.asarray(atoms.cell, float)
    corners = np.array([i * cell[0] + j * cell[1] + k * cell[2] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    allp = np.vstack([pos, corners])
    c = pos.mean(axis=0)
    p = allp - c
    lo, hi = p.min(0), p.max(0)
    ctr = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo) * 1.02 + 0.2
    ax.set_xlim(ctr[0] - half[0], ctr[0] + half[0])
    ax.set_ylim(ctr[1] - half[1], ctr[1] + half[1])
    ax.set_zlim(ctr[2] - half[2], ctr[2] + half[2])
    ax.set_box_aspect(tuple(2 * half))
    e, a = np.radians(elev), np.radians(azim)
    v = np.array([-np.sin(a), np.cos(a), 0.0])  # screen x
    u = np.array([-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)])  # screen y
    ptsx, ptsy = p @ v, p @ u
    return float(np.ptp(ptsy) / max(np.ptp(ptsx), 1e-6))


def fig_structures(out: Path) -> None:
    import sys

    sys.path.insert(0, str(HERE))
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    import viz_crystal as vc

    cif_dir = HERE / "showcase_cifs"
    cases = [("DB0-m3_o20_o25_f0_nbo.sym.137_repeat", 0.126, "28.9", "6.6"),
             ("DB0-m29_o99_o45_f0_pts.sym.140_repeat", 0.532, "6.3", "3.7"),
             ("DB0-m3_o8_o28_f0_pcu.sym.106_repeat", 0.269, "4.6", "3.9"),
             ("DB0-m2_o1_o23_f0_nbo.sym.92_repeat", 0.192, "3.4", "2.2")]
    keys = ["pre", "ab31", "ab32_v2", "final"]
    titles = ["As-Assembled (PORMake)", "Uncoupled Chunk Flow", "SHCF (Rigid-Noise Prior)", "SHCF (Ours)"]
    blob = json.loads((HERE / "showcase_manifest.json").read_text())
    W, left, right = S.TXT_W, 0.02, 0.02
    colw = (W - left - right) / 4
    cap_h, note_h, hdr_h = 0.27, 0.17, 0.26
    # structure-row height follows each cell's projected aspect (no dead space around flat cells)
    asp = []
    for qid, *_ in cases:
        asp.append(_tight_view(plt.figure().add_subplot(projection="3d"), vc.load_atoms(cif_dir / f"{qid}_pre.cif")))
        plt.close("all")
    st_hs = [float(np.clip(colw * 0.93 * a_ + 0.1, 1.05, 1.62)) for a_ in asp]
    H = hdr_h + sum(cap_h + h_ + note_h for h_ in st_hs) + 0.04
    fig = plt.figure(figsize=(W, H), facecolor="white")
    for c, t in enumerate(titles):
        fig.text((left + (c + 0.5) * colw) / W, 1 - 0.13 / H, t, ha="center", va="center", fontsize=S.FS_LABEL,
                 fontweight="bold", color=NAVY if c == 3 else INK)
    y_top = hdr_h
    for r, (qid, ystar, f0p, f0f) in enumerate(cases):
        st_h = st_hs[r]
        item = next((it for it in blob.get("items", []) if it.get("query_id") == qid), {})
        topo = item.get("gen_topology") or vc_topo(cif_dir / f"{qid}_pre.cif")
        notes = item.get("uma_notes") or {}
        if r > 0:
            fig.add_artist(plt.Line2D([0.03, 0.97], [1 - (y_top + 0.015) / H] * 2, color=S.GRID, lw=0.8))
        fig.text(0.5, 1 - (y_top + cap_h * 0.62) / H,
                 f"MOF-{r + 1} ({topo} net)  |  $y^{{\\star}}$ = {ystar:.2f} mmol/g  |  $F_0$: {f0p} $\\rightarrow$ {f0f} eV/Å",
                 ha="center", va="center", fontsize=S.FS_NOTE + 0.7, fontweight="bold", color=INK)
        for c, k in enumerate(keys):
            x0 = left + c * colw
            ax = fig.add_axes([x0 / W, 1 - (y_top + cap_h + st_h) / H, colw / W, st_h / H], projection="3d",
                              facecolor="none")
            at = vc.load_atoms(cif_dir / f"{qid}_{k}.cif")
            vc.draw_structure(ax, at)
            _tight_view(ax, at)
            ax.set_box_aspect(ax.get_box_aspect(), zoom=1.16)
            n = str(notes.get(k, "")).split("\n")[0].replace("F0=", "$F_0$=").replace("dE=", "d$E$=")
            fig.text((x0 + colw / 2) / W, 1 - (y_top + cap_h + st_h + note_h * 0.55) / H, n, ha="center", va="center",
                     fontsize=7.0, color="#4A5565")
        y_top += cap_h + st_h + note_h
    save(fig, out / "fig4_ablation_structures", pad_inches=0.04)


def vc_topo(p: Path) -> str:
    import re
    try:
        m = re.search(r"#\s*Topology\s+([A-Za-z0-9_\-]+)", p.read_text(errors="ignore")[:1200])
        return m.group(1) if m else "net"
    except OSError:
        return "net"


FIGS = {"funnel": fig_funnel, "parity": fig_parity, "pareto": fig_pareto, "uma": fig_uma, "ablations": fig_ablations,
        "structures": fig_structures, "pore": fig_pore}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(FIGS))
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    S.setup()
    for k in a.only:
        FIGS[k](a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
