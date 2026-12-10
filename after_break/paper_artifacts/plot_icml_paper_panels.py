#!/usr/bin/env python3
"""Publication-quality ICML / Nature-style panels from pulled PRAGYA JSONs.

Exports (PDF + 300 DPI PNG):
  fig_main_benchmark_pareto.{pdf,png}   — 3-panel Pareto / MAE / r
  fig_ablations_hardflow_nfe.{pdf,png}  — HardFlow + Stage-1 NFE
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE / "icml_baselines"

# Colorblind-safe categorical palette
OURS = "#0072B2"
NEURAL = "#E69F00"
HEUR = "#009E73"
REF = "#CC79A7"
TRAIN = "#999999"
INK = "#1A1A1A"
GRID = "#E5E7EB"
SHADE = "#D6EAF8"


def _setup_mpl():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.titlesize": 10,
        "axes.linewidth": 0.9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
    })
    return plt


def _f(x, default=float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _load(path: Path) -> dict:
    # PRAGYA dumps may contain non-JSON NaN literals.
    return json.loads(path.read_text().replace("NaN", "null").replace("Infinity", "null"))


def _save(fig, out_stem: Path, *, pad_inches: float = 0.06) -> None:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(out_stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    print(f"[wrote] {out_stem.with_suffix('.pdf')}  {out_stem.with_suffix('.png')}", flush=True)


def _family(name: str) -> str:
    n = name.lower()
    if "hiflow" in n or "ours" in n:
        return "ours"
    if "cond-ar" in n or "cvae" in n:
        return "neural"
    if "reticular" in n or "knn" in n:
        return "heur"
    if "random" in n:
        return "ref"
    if "training" in n:
        return "train"
    return "other"


def _style(fam: str):
    return {
        "ours": (OURS, "*", 160, 1.0),
        "neural": (NEURAL, "s", 70, 0.95),
        "heur": (HEUR, "D", 60, 0.95),
        "ref": (REF, "o", 55, 0.9),
        "train": (TRAIN, "x", 50, 0.8),
    }.get(fam, (INK, "o", 50, 0.8))


def _short(name: str) -> str:
    return (
        name.replace("HiFlow-MOF (Ours)", "HiFlow-MOF")
        .replace("Cond-AR (MOFGPT-style)", "Cond-AR")
        .replace("Random Buildable", "Random")
        .replace("Training Mean", "Train. Mean")
        .replace("Reticular-GA", "Ret.-GA")
    )


def plot_main_benchmark(summary: dict, out_stem: Path) -> None:
    plt = _setup_mpl()
    methods = summary.get("methods") or []
    by = {m["method"]: m for m in methods}
    train_mae = _f(by.get("Training Mean", {}).get("all_denovo_mae"), 0.639)

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.05), constrained_layout=True)

    # ---- (a) Pareto ----
    ax = axes[0]
    ax.set_title("(a) Strict-novel Pareto", loc="left", fontweight="semibold", pad=10)
    ax.axhspan(0.38, 0.60, xmin=0.0, xmax=0.28, color=SHADE, alpha=0.45, zorder=0)
    # Optimal callout left/down inside the shaded region (no overlap with HiFlow star).
    ax.text(0.555, 0.52, "Optimal:\nlow err.,\nhigh fid.", fontsize=7, color="#1F4E79", va="top", ha="left")
    pareto = [m for m in methods if _family(m["method"]) != "train"]
    # Manual offsets: kNN right/up, Random right/down (never touching).
    label_off = {
        "HiFlow-MOF (Ours)": (0.018, 0.028),
        "Cond-AR (MOFGPT-style)": (-0.13, 0.040),
        "Cond-CVAE": (0.028, -0.060),
        "Reticular-GA": (-0.10, 0.030),
        "kNN-Mutate": (0.040, 0.055),
        "Random Buildable": (0.040, -0.070),
    }
    ours_xy = None
    for m in pareto:
        mae = _f(m.get("strict_novel_mae"))
        r = _f(m.get("strict_novel_r"))
        if not (math.isfinite(mae) and math.isfinite(r)):
            continue
        fam = _family(m["method"])
        c, mk, sz, a = _style(fam)
        ax.scatter(
            mae, r, c=c, marker=mk, s=sz, alpha=a, zorder=3,
            edgecolors="white", linewidths=0.6, label=_short(m["method"]),
        )
        dx, dy = label_off.get(m["method"], (0.02, 0.03))
        ax.text(mae + dx, r + dy, _short(m["method"]), fontsize=6.5, color=c, zorder=4)
        if fam == "ours":
            ours_xy = (mae, r)
    if ours_xy is not None:
        # Annotation strictly below the arrow; clear of upper-right legend.
        ax.annotate(
            "3.1× correlation gain",
            xy=ours_xy, xytext=(0.73, 0.36),
            fontsize=7.5, color=OURS, fontweight="semibold",
            ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color=OURS, lw=0.9,
                            connectionstyle="arc3,rad=0.05"),
        )
    ax.set_xlim(0.55, 1.15)
    ax.set_ylim(0.00, 0.62)
    ax.set_xlabel("Strict-novel MAE (mmol/g) ↓")
    ax.set_ylabel("Strict-novel Pearson $r$ ↑")
    ax.legend(
        frameon=False, loc="upper right", fontsize=7,
        handletextpad=0.3, borderaxespad=0.25, labelspacing=0.3,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="both", color=GRID, lw=0.6, zorder=0)

    # ---- (b) MAE bars ----
    ax = axes[1]
    ax.set_title("(b) Error comparison (MAE ↓)", loc="left", fontweight="semibold", pad=14)
    order = [
        "HiFlow-MOF (Ours)", "Cond-AR (MOFGPT-style)", "Cond-CVAE",
        "Reticular-GA", "kNN-Mutate", "Random Buildable", "Training Mean",
    ]
    rows = [by[n] for n in order if n in by]
    y = np.arange(len(rows))
    h = 0.36
    sn = [_f(m.get("strict_novel_mae")) for m in rows]
    dn = [_f(m.get("all_denovo_mae")) for m in rows]
    # Training Mean has no strict-novel MAE
    sn_plot = [v if math.isfinite(v) else 0.0 for v in sn]
    sn_mask = [math.isfinite(v) for v in sn]
    ax.barh(y - h / 2, [v if m else 0 for v, m in zip(sn_plot, sn_mask)], height=h,
            color=OURS, alpha=0.85, label="Strict-novel MAE", zorder=2)
    ax.barh(y + h / 2, dn, height=h, color="#56B4E9", alpha=0.9, label="All de novo MAE", zorder=2)
    ax.axvline(train_mae, color=TRAIN, ls="--", lw=1.2, zorder=3)
    # Inside plot, bottom-right of dashed line (clear of title and bars).
    ax.text(
        0.66, 5.6, f"Train. mean ({train_mae:.3f})",
        fontsize=7, color=TRAIN, va="center", ha="left", fontweight="semibold",
        clip_on=True, zorder=5,
    )
    for i, m in enumerate(rows):
        if _family(m["method"]) == "ours":
            if math.isfinite(sn[i]):
                ax.text(sn[i] + 0.01, i - h / 2, f"{sn[i]:.3f}", fontsize=7, color=OURS, va="center", fontweight="semibold")
            ax.text(dn[i] + 0.01, i + h / 2, f"{dn[i]:.3f}", fontsize=7, color=OURS, va="center", fontweight="semibold")
    ax.set_yticks(y)
    ax.set_yticklabels([_short(m["method"]) for m in rows])
    ax.set_xlabel("MAE (mmol/g) ↓")
    ax.set_xlim(0, 1.25)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)

    # ---- (c) r bars ----
    ax = axes[2]
    ax.set_title("(c) Correlation comparison ($r$ ↑)", loc="left", fontweight="semibold")
    order_r = [
        "HiFlow-MOF (Ours)", "Cond-AR (MOFGPT-style)", "Cond-CVAE",
        "Reticular-GA", "kNN-Mutate", "Random Buildable",
    ]
    rows = [by[n] for n in order_r if n in by]
    y = np.arange(len(rows))
    snr = [_f(m.get("strict_novel_r")) for m in rows]
    dnr = [_f(m.get("all_denovo_r")) for m in rows]
    ax.barh(y - h / 2, snr, height=h, color=OURS, alpha=0.85, label="Strict-novel $r$", zorder=2)
    ax.barh(y + h / 2, dnr, height=h, color="#56B4E9", alpha=0.9, label="All de novo $r$", zorder=2)
    for i, m in enumerate(rows):
        if _family(m["method"]) == "ours":
            ax.text(snr[i] + 0.01, i - h / 2, f"{snr[i]:.3f}", fontsize=7, color=OURS, va="center", fontweight="semibold")
            ax.text(dnr[i] + 0.01, i + h / 2, f"{dnr[i]:.3f}", fontsize=7, color=OURS, va="center", fontweight="semibold")
    ax.set_yticks(y)
    ax.set_yticklabels([_short(m["method"]) for m in rows])
    ax.set_xlabel("Pearson $r$ ↑")
    ax.set_xlim(0, 0.65)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="x", color=GRID, lw=0.6, zorder=0)

    _save(fig, out_stem)
    plt.close(fig)


def plot_ablations(hf: dict, nfe: dict, out_stem: Path) -> None:
    plt = _setup_mpl()
    # Manual top margin so title (pad=22) + legend (bbox 1.01) never collide.
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.95))
    fig.subplots_adjust(top=0.72, bottom=0.16, left=0.08, right=0.92, wspace=0.34)

    # ---- (a) HardFlow ----
    ax = axes[0]
    ax.set_title("(a) HardFlow on frozen SHCF (zero retrain)", loc="left", fontweight="semibold", pad=22)
    arms = hf.get("arms") or []
    # preferred display order
    order = ["nominal", "projection_late", "hardflow_tstart_0.85", "hardflow_tstart_0.70", "hardflow_tstart_0.50"]
    by = {a["arm"]: a for a in arms}
    rows = [by[k] for k in order if k in by]
    labels = []
    for a in rows:
        arm = a["arm"]
        if arm == "nominal":
            labels.append("Nominal")
        elif arm == "projection_late":
            labels.append("Late proj.\n($t=1$)")
        else:
            ts = arm.split("_")[-1]
            labels.append("HardFlow\n($t_{\\mathrm{start}}=" + ts + "$)")
    x = np.arange(len(rows))
    w = 0.36
    v06 = [_f(a.get("valid_0.6A_pct")) for a in rows]
    v85 = [_f(a.get("valid_0.85A_pct")) for a in rows]
    b1 = ax.bar(x - w / 2, v06, width=w, color="#56B4E9", label=r"$\geq 0.60\,\mathrm{\AA}$", zorder=2)
    b2 = ax.bar(x + w / 2, v85, width=w, color=OURS, label=r"$\geq 0.85\,\mathrm{\AA}$", zorder=2)
    for bars in (b1, b2):
        for rect in bars:
            h = rect.get_height()
            ax.text(rect.get_x() + rect.get_width() / 2, h + 0.6, f"{h:.0f}%",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Clash-free validity (%)")
    ax.set_ylim(78, 110)
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.01),
        ncol=2, fontsize=7, borderaxespad=0.0,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)
    # callout from nominal → best hardflow (report Med. RMSD as 0.000 when < 1e-3)
    nom = by.get("nominal", {})
    best = by.get("hardflow_tstart_0.50", {})
    p05_n = _f(nom.get("min_dist_p05"))
    p05_b = _f(best.get("min_dist_p05"))
    drift = _f(best.get("rms_vs_nominal_median"), 0.0)
    drift_s = "0.000" if (not math.isfinite(drift) or abs(drift) < 1e-3) else f"{drift:.3f}"
    n_ok = int(hf.get("n_structures") or nom.get("n_ok") or 0)
    callout = (
        f"n={n_ok}  |  ≥0.85 Å: "
        f"{_f(nom.get('valid_0.85A_pct')):.1f}% → {_f(best.get('valid_0.85A_pct')):.1f}%\n"
        f"P05: {p05_n:.3f} → {p05_b:.3f} Å; "
        f"median drift {drift_s} Å"
    )
    ax.text(
        0.02, 0.02, callout,
        transform=ax.transAxes, fontsize=6.8, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#CBD5E1", lw=0.7),
    )

    # ---- (b) NFE: categorical Euler steps (avoids zig-zag from non-monotone ms/q). ----
    ax = axes[1]
    ax.set_title("(b) Stage-1 Euler NFE trade-off", loc="left", fontweight="semibold", pad=22)
    arms = sorted(nfe.get("arms") or [], key=lambda a: int(a["n_steps"]))
    ms = [_f(a.get("ms_per_query")) for a in arms]
    mae = [_f(a.get("cached_strict_mae")) for a in arms]
    rr = [_f(a.get("cached_strict_r")) for a in arms]
    steps = [int(a["n_steps"]) for a in arms]
    x = np.arange(len(steps), dtype=float)

    ax2 = ax.twinx()
    l1 = ax.plot(x, mae, "-o", color="#D55E00", lw=1.6, ms=6, label="Strict-novel MAE ↓")
    l2 = ax2.plot(x, rr, "-s", color=OURS, lw=1.6, ms=6, label="Strict-novel $r$ ↑")
    tick_labels = [f"$S{s}$\n({m:.0f} ms)" for s, m in zip(steps, ms)]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, fontsize=7.5)
    for i, S in enumerate(steps):
        if S == 20:
            ax.scatter([x[i]], [mae[i]], s=120, facecolors="none", edgecolors="#D55E00", lw=1.6, zorder=4)
            ax2.scatter([x[i]], [rr[i]], s=120, facecolors="none", edgecolors=OURS, lw=1.6, zorder=4)
            # Between S10 (x=3) and S20 (x=4), just above the declining MAE segment.
            ax.annotate(
                f"operating point\nMAE={mae[i]:.3f}, $r$={rr[i]:.3f}",
                xy=(x[i], mae[i]), xytext=(3.35, 0.645),
                fontsize=6.8, color="#D55E00", ha="center", va="bottom",
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.9,
                                connectionstyle="arc3,rad=-0.2"),
            )
        elif S == 50:
            ax.annotate(
                "no MAE gain",
                xy=(x[i], mae[i]), xytext=(x[i] - 0.55, 0.66),
                fontsize=6.5, color="#7F8C8D", ha="center",
                arrowprops=dict(arrowstyle="->", color="#94A3B8", lw=0.8),
            )
        # S=1/2/5/10: latency is on the tick label; no extra callouts (avoids left-border clips).
    ax.set_xlabel("Euler steps $S$ (latency under tick)")
    ax.set_ylabel("Strict-novel MAE ↓", color="#D55E00")
    ax2.set_ylabel("Strict-novel Pearson $r$ ↑", color=OURS)
    ax.tick_params(axis="y", colors="#D55E00")
    ax2.tick_params(axis="y", colors=OURS)
    ax.spines["top"].set_visible(False)
    ax.set_xlim(-0.35, len(steps) - 0.65)
    ax.set_ylim(0.50, 0.78)
    ax2.set_ylim(-0.45, 0.72)
    lines = l1 + l2
    ax.legend(
        lines, [ln.get_label() for ln in lines], frameon=False,
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=7, borderaxespad=0.0,
    )
    ax.grid(True, axis="y", color=GRID, lw=0.6, zorder=0)

    _save(fig, out_stem)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baselines-json", type=Path, default=BASE / "run_5k" / "baselines_summary.json")
    ap.add_argument("--hardflow-json", type=Path, default=BASE / "ablation_hardflow_ab32.json")
    ap.add_argument("--nfe-json", type=Path, default=BASE / "ablation_nfe_sweep_stage1.json")
    ap.add_argument("--out-dir", type=Path, default=HERE / "icml_baselines" / "figures")
    args = ap.parse_args(argv)

    for p in (args.baselines_json, args.hardflow_json, args.nfe_json):
        if not p.is_file():
            raise SystemExit(
                f"FATAL: missing {p}\n"
                "rsync -avP chz258281@pragya.iitd.ac.in:"
                "/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/"
                "after_break/paper_artifacts/icml_baselines/ "
                f"{HERE}/icml_baselines/"
            )

    summary = _load(args.baselines_json)
    hf = _load(args.hardflow_json)
    nfe = _load(args.nfe_json)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_main_benchmark(summary, args.out_dir / "fig_main_benchmark_pareto")
    plot_ablations(hf, nfe, args.out_dir / "fig_ablations_hardflow_nfe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
