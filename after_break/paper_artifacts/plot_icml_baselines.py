#!/usr/bin/env python3
"""Publication figures for ICML baselines + chemical-space analysis.

Outputs (300 DPI PNG + PDF):
  fig_baselines_benchmark.{pdf,png}  — 4-panel MAE / r / de novo / novelty+diversity
  fig_chemical_space.{pdf,png}       — density/atoms, t-SNE, topology/metal coverage
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
sys.path.insert(0, str(A30))

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#C26D1F"
SLATE = "#64748B"
GREY = "#94A3B8"
PALETTE = [NAVY, TEAL, AMBER, SLATE, "#0E7490", "#B45309", GREY]


def _setup_mpl():
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    return plt


def _ci(row: dict, key: str) -> tuple[float, float]:
    ci = row.get(f"{key}_ci") or row.get(f"{key}_mae_ci")
    if isinstance(ci, (list, tuple)) and len(ci) == 2:
        return float(ci[0]), float(ci[1])
    return float("nan"), float("nan")


def plot_benchmark(summary: dict, out_dir: Path) -> None:
    plt = _setup_mpl()
    methods = summary.get("methods") or summary.get("rows") or []
    # drop Training Mean from bars (reference only); keep Random Buildable
    bars = [m for m in methods if m.get("method") != "Training Mean"]
    labels = [m["method"].replace(" (MOFGPT-style)", "\n(MOFGPT-style)").replace("HiFlow-MOF (Ours)", "HiFlow-MOF\n(Ours)") for m in bars]
    x = np.arange(len(bars))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    panels = [
        (axes[0, 0], "strict_novel_mae", "strict_novel_mae_ci", "(a) Strictly novel CO₂-WC MAE (↓)", True),
        (axes[0, 1], "strict_novel_r", "strict_novel_r_ci", "(b) Strictly novel Pearson r (↑)", False),
        (axes[1, 0], "denovo_query_rate_pct", None, "(c) Per-query buildable de novo rate % (↑)", False),
        (axes[1, 1], "combo", None, "(d) Strict novelty % & chemical diversity (↑)", False),
    ]

    for ax, key, ci_key, title, invert in panels:
        ax.set_title(title, loc="left", fontweight="semibold", color=NAVY)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=0, ha="center")
        ax.tick_params(axis="x", pad=2)
        if key == "combo":
            w = 0.38
            nov = [float(m.get("strict_novel_query_pct") or float("nan")) for m in bars]
            div = [100.0 * float(m.get("diversity_jaccard")) if m.get("diversity_jaccard") == m.get("diversity_jaccard") else float("nan") for m in bars]
            ax.bar(x - w / 2, nov, width=w, color=TEAL, edgecolor="white", linewidth=0.5, label="Strict novel query %")
            ax.bar(x + w / 2, div, width=w, color=AMBER, edgecolor="white", linewidth=0.5, label="Diversity (Jaccard×100)")
            ax.legend(frameon=False, loc="upper right")
            ax.set_ylabel("%")
            continue
        vals = [float(m.get(key) if m.get(key) is not None else float("nan")) for m in bars]
        yerr = None
        if ci_key:
            los, his = [], []
            for m, v in zip(bars, vals):
                lo, hi = _ci(m, key if key.endswith("_mae") or key.endswith("_r") else key)
                # keys stored as strict_novel_mae_ci
                ci = m.get(ci_key) or m.get(f"{key}_ci")
                if isinstance(ci, (list, tuple)) and len(ci) == 2 and math.isfinite(v):
                    los.append(max(0.0, v - float(ci[0])))
                    his.append(max(0.0, float(ci[1]) - v))
                else:
                    los.append(0.0)
                    his.append(0.0)
            yerr = np.vstack([los, his])
        colors = [PALETTE[i % len(PALETTE)] for i in range(len(bars))]
        ax.bar(x, vals, color=colors, edgecolor="white", linewidth=0.6, yerr=yerr, capsize=2.5, error_kw={"elinewidth": 0.9})
        if invert:
            ax.set_ylabel("MAE")
        elif key.endswith("_r"):
            ax.set_ylabel("Pearson r")
        else:
            ax.set_ylabel("%")

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_baselines_benchmark.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out_dir / 'fig_baselines_benchmark.pdf'}", flush=True)


def _atoms_density(cif_path: Path) -> tuple[float, float] | None:
    try:
        from ase.io import read

        atoms = read(str(cif_path))
        vol = float(atoms.get_volume())
        if vol <= 0:
            return None
        dens = float(atoms.get_masses().sum()) / vol * 1.66054  # u/Å³ → g/cm³
        return dens, float(len(atoms))
    except Exception:
        return None


def plot_chemical_space(
    *,
    bridge_dir: Path | None,
    train_csv: Path,
    test_csv: Path,
    out_dir: Path,
    max_embed: int = 2500,
) -> None:
    plt = _setup_mpl()
    from matplotlib.lines import Line2D

    test = pd.read_csv(test_csv)
    train = pd.read_csv(train_csv)
    for df in (train, test):
        df["topology"] = df["topology"].astype(str)
        df["metal_key"] = df["metal_key"].astype(str)

    # Collect HiFlow recipes / CIFs from bridge if present
    hiflow_recipes = []
    hiflow_cifs = []
    zero_shot = []
    if bridge_dir is not None and (bridge_dir / "e2e_eval.csv").is_file():
        e = pd.read_csv(bridge_dir / "e2e_eval.csv")
        dn = e[e.get("pormake_denovo", False) == True] if "pormake_denovo" in e.columns else e  # noqa: E712
        nov_path = bridge_dir / "full_arc_novelty_recipes.csv"
        strict_set, recovery_set = set(), set()
        if nov_path.is_file():
            n = pd.read_csv(nov_path)
            for _, r in n.iterrows():
                key = str(r.get("recipe_canonical", ""))
                if "in_full_arc_strict" in n.columns and not bool(r["in_full_arc_strict"]):
                    strict_set.add(key)
                if "in_train40k_strict" in n.columns and (not bool(r.get("in_train40k_strict", True))) and bool(r.get("in_full_arc_strict", False)):
                    recovery_set.add(key)
        for _, r in dn.iterrows():
            rec = str(r.get("pred_mofid", ""))
            hiflow_recipes.append(rec)
            cif = r.get("cif_path") or r.get("pre_cif") or ""
            if cif and Path(str(cif)).is_file():
                hiflow_cifs.append(str(cif))
            parts = rec.split(";;")
            if len(parts) == 3:
                can = parts[0] + ";;" + "|".join(sorted(x for x in parts[1].split("|") if x)) + ";;" + parts[2]
                if can in recovery_set:
                    zero_shot.append(rec)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), constrained_layout=True)

    # (a) density / atom-count
    ax = axes[0]
    ax.set_title("(a) Framework density & atom count", loc="left", fontweight="semibold", color=NAVY)
    dens_h, nat_h, dens_a, nat_a = [], [], [], []
    for p in hiflow_cifs[:400]:
        got = _atoms_density(Path(p))
        if got:
            dens_h.append(got[0])
            nat_h.append(got[1])
    # ARC test: sample labelled geometries unavailable as CIF here → use uc_volume proxy if present
    if "uc_volume" in test.columns and "order_geo" in test.columns:
        vol = pd.to_numeric(test["uc_volume"], errors="coerce")
        # rough mass proxy unavailable; plot atom-count from order_geo only
        nat_a = pd.to_numeric(test["order_geo"], errors="coerce").dropna().to_numpy(dtype=float)
        dens_a = []
    if dens_h and nat_a is not None and len(nat_a):
        parts = ax.violinplot([nat_h, list(nat_a[:2000])], positions=[0, 1], showmeans=True, showextrema=False)
        for i, b in enumerate(parts["bodies"]):
            b.set_facecolor(TEAL if i == 0 else GREY)
            b.set_alpha(0.75)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["HiFlow-MOF\nstrictly novel", "ARC-MOF\ntest"])
        ax.set_ylabel("Atoms / cell")
    else:
        ax.text(0.5, 0.5, "CIF density panel requires\nFlagship bridge CIFs on disk", ha="center", va="center", transform=ax.transAxes, color=SLATE)
        ax.set_axis_off()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (b) t-SNE of bag-of-tokens recipe embeddings
    ax = axes[1]
    ax.set_title("(b) Recipe embedding t-SNE", loc="left", fontweight="semibold", color=NAVY)
    try:
        from sklearn.manifold import TSNE

        def embed_df(df, n):
            sub = df.sample(n=min(n, len(df)), random_state=0) if len(df) > n else df
            toks = sorted(set(sub["metal_key"]) | set(sub["topology"]) | {p for s in sub["linker_set"].astype(str) for p in s.split("|") if p})
            idx = {t: i for i, t in enumerate(toks)}
            X = np.zeros((len(sub), len(idx)), dtype=np.float32)
            for i, (_, r) in enumerate(sub.iterrows()):
                for t in (str(r["metal_key"]), str(r["topology"]), *[p for p in str(r["linker_set"]).split("|") if p]):
                    if t in idx:
                        X[i, idx[t]] += 1.0
            return X, sub

        X_arc, _ = embed_df(test, max_embed // 2)
        # HiFlow recipes → synthetic frame
        if hiflow_recipes:
            rows = []
            for rec in hiflow_recipes:
                p = rec.split(";;")
                if len(p) == 3:
                    rows.append({"metal_key": p[0], "linker_set": p[1], "topology": p[2]})
            hf = pd.DataFrame(rows)
            X_hf, _ = embed_df(hf, max_embed // 2) if len(hf) else (np.zeros((0, X_arc.shape[1])), hf)
            # align dims
            dim = max(X_arc.shape[1], X_hf.shape[1] if X_hf.size else 0)
            def pad(X, d):
                if X.shape[1] == d:
                    return X
                Z = np.zeros((X.shape[0], d), dtype=np.float32)
                Z[:, : X.shape[1]] = X
                return Z
            X_arc, X_hf = pad(X_arc, dim), pad(X_hf, dim) if X_hf.size else X_hf
            X = np.vstack([X_arc, X_hf]) if X_hf.size else X_arc
            y = np.array([0] * len(X_arc) + [1] * (len(X) - len(X_arc)))
        else:
            X, y = X_arc, np.zeros(len(X_arc), dtype=int)
        if len(X) >= 10:
            ts = TSNE(n_components=2, perplexity=min(30, max(5, len(X) // 10)), random_state=0, init="pca", learning_rate="auto")
            Z = ts.fit_transform(X)
            ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=6, c=GREY, alpha=0.45, linewidths=0, label="ARC-MOF")
            if (y == 1).any():
                ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=10, c=TEAL, alpha=0.75, linewidths=0, label="HiFlow-MOF strictly novel")
            ax.legend(frameon=False, markerscale=1.8, loc="best")
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            ax.text(0.5, 0.5, "Not enough recipes for t-SNE", ha="center", va="center", transform=ax.transAxes, color=SLATE)
            ax.set_axis_off()
    except Exception as e:
        ax.text(0.5, 0.5, f"t-SNE unavailable\n({type(e).__name__})", ha="center", va="center", transform=ax.transAxes, color=SLATE)
        ax.set_axis_off()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # (c) topology & metal coverage
    ax = axes[2]
    ax.set_title("(c) Topology & metal-SBU coverage", loc="left", fontweight="semibold", color=NAVY)
    arc_topo = test["topology"].value_counts().head(8)
    if hiflow_recipes:
        tops = []
        mets = []
        for rec in hiflow_recipes:
            p = rec.split(";;")
            if len(p) == 3:
                tops.append(p[2])
                mets.append(p[0])
        hf_topo = pd.Series(tops).value_counts()
        keys = list(dict.fromkeys(list(arc_topo.index) + list(hf_topo.head(8).index)))[:8]
        a = np.array([arc_topo.get(k, 0) for k in keys], dtype=float)
        b = np.array([hf_topo.get(k, 0) for k in keys], dtype=float)
        a = 100.0 * a / max(a.sum(), 1)
        b = 100.0 * b / max(b.sum(), 1)
        yy = np.arange(len(keys))
        ax.barh(yy - 0.18, a, height=0.36, color=GREY, label="ARC-MOF test")
        ax.barh(yy + 0.18, b, height=0.36, color=TEAL, label="HiFlow-MOF")
        ax.set_yticks(yy)
        ax.set_yticklabels(keys)
        ax.set_xlabel("Share of recipes (%)")
        ax.legend(frameon=False, loc="lower right")
    else:
        keys = list(arc_topo.index)
        ax.barh(np.arange(len(keys)), 100.0 * arc_topo.to_numpy() / arc_topo.sum(), color=GREY)
        ax.set_yticks(np.arange(len(keys)))
        ax.set_yticklabels(keys)
        ax.set_xlabel("Share of ARC-MOF test (%)")
    ax.invert_yaxis()
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_chemical_space.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] wrote {out_dir / 'fig_chemical_space.pdf'}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--train-csv", type=Path, default=ROOT / "after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_train.csv")
    ap.add_argument("--test-csv", type=Path, default=ROOT / "after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_test.csv")
    args = ap.parse_args(argv)
    out = args.out_dir or (args.summary_dir / "figures")
    summary_path = args.summary_dir / "baselines_summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing {summary_path}")
    summary = json.loads(summary_path.read_text())
    plot_benchmark(summary, out)
    plot_chemical_space(
        bridge_dir=args.bridge_dir, train_csv=args.train_csv, test_csv=args.test_csv, out_dir=out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
