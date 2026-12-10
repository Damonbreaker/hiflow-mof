#!/usr/bin/env python3
"""Regenerate polished publication figures into this image/ directory.
Writes vector PDF + 300 DPI PNG. Does not touch checkpoints.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Wedge

OUT = Path(__file__).resolve().parent
PAL = {
    "navy": "#1B365D",
    "teal": "#0F766E",
    "amber": "#C26D1F",
    "slate": "#64748B",
    "crimson": "#B91C1C",
    "soft": "#F8FAFC",
    "coral": "#E8A598",
    "softnavy": "#9BB0C9",
}


def setup():
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "font.family": "sans-serif",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save(fig, stem: str):
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.25)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    pdf = OUT / f"{stem}.pdf"
    print(f"wrote {pdf.name} ({pdf.stat().st_size/1024:.1f} KB)")


def fig_property_controls():
    """Rebuild blank Fig. 3 from verified control table numbers."""
    # All de novo n=4331
    arms = ["Selected\n(Ours)", "Training\nMean", "Random\nIn-Pool", "Random\nBuildable"]
    mae_all = [0.540, 0.646, 0.644, 0.751]
    mae_all_lo = [0.521, 0.630, 0.622, 0.727]
    mae_all_hi = [0.560, 0.662, 0.664, 0.773]
    r_all = [0.517, float("nan"), 0.360, 0.007]
    r_all_lo = [0.493, float("nan"), 0.338, -0.006]
    r_all_hi = [0.541, float("nan"), 0.382, 0.021]
    # Strict novel n=1682
    mae_sn = [0.658, 0.753, 0.835, 0.996]
    mae_sn_lo = [0.623, 0.722, 0.798, 0.956]
    mae_sn_hi = [0.695, 0.783, 0.873, 1.038]
    r_sn = [0.525, float("nan"), 0.341, 0.004]
    r_sn_lo = [0.488, float("nan"), 0.310, -0.017]
    r_sn_hi = [0.562, float("nan"), 0.375, 0.026]
    colors = [PAL["navy"], PAL["slate"], PAL["teal"], PAL["amber"]]

    # Extra height so shared legend sits under the suptitle and clear of subplot titles.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 5.35))

    # Left: forest-style MAE comparison All vs Strict
    ax = axes[0]
    y = np.arange(len(arms))
    h = 0.35
    h_all = ax.barh(y + h / 2, mae_all, height=h, color=colors, edgecolor="white", lw=0.4,
                    label="All de novo ($n=4331$)")
    h_sn = ax.barh(y - h / 2, mae_sn, height=h, color=colors, alpha=0.45, edgecolor="white", lw=0.4, hatch="///",
                   label="Strictly novel ($n=1682$)")
    for i in range(len(arms)):
        ax.plot([mae_all_lo[i], mae_all_hi[i]], [y[i] + h / 2, y[i] + h / 2], color="black", lw=1.0)
        ax.plot([mae_sn_lo[i], mae_sn_hi[i]], [y[i] - h / 2, y[i] - h / 2], color="black", lw=1.0)
    ax.set_yticks(y, arms, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("MAE (lower better)")
    # Left-aligned titles so centered legend never covers them horizontally.
    ax.set_title("Property MAE + 95% CI", loc="left", pad=22)
    ax.set_xlim(0, 1.25)
    ax.axvline(0.658, color=PAL["navy"], ls=":", lw=0.8, alpha=0.7)

    # Right: Pearson r
    ax = axes[1]
    x = np.arange(len(arms))
    w = 0.36
    # mask nan for train mean
    ra = np.array(r_all, dtype=float)
    rs = np.array(r_sn, dtype=float)
    ax.bar(x - w / 2, np.nan_to_num(ra, nan=0.0), width=w, color=colors, edgecolor="white",
           label="All de novo")
    ax.bar(x + w / 2, np.nan_to_num(rs, nan=0.0), width=w, color=colors, alpha=0.45, hatch="///",
           edgecolor="white", label="Strictly novel")
    for i in range(len(arms)):
        if math.isfinite(r_all[i]):
            ax.plot([x[i] - w / 2, x[i] - w / 2], [r_all_lo[i], r_all_hi[i]], color="black", lw=1.0)
            ax.text(x[i] - w / 2, r_all[i] + 0.03, f"{r_all[i]:.3f}", ha="center", fontsize=6.5)
        else:
            ax.text(x[i] - w / 2, 0.02, "n/a", ha="center", fontsize=7, color=PAL["slate"])
        if math.isfinite(r_sn[i]):
            ax.plot([x[i] + w / 2, x[i] + w / 2], [r_sn_lo[i], r_sn_hi[i]], color="black", lw=1.0)
            ax.text(x[i] + w / 2, r_sn[i] + 0.03, f"{r_sn[i]:.3f}", ha="center", fontsize=6.5)
        else:
            ax.text(x[i] + w / 2, 0.02, "n/a", ha="center", fontsize=7, color=PAL["slate"])
    ax.set_xticks(x, ["Selected\n(Ours)", "Training\nMean", "Random\nIn-Pool", "Random\nBuildable"], fontsize=8)
    ax.set_ylabel("Pearson $r$")
    ax.set_title("Property correlation + 95% CI", loc="left", pad=22)
    ax.set_ylim(-0.05, 0.72)
    ax.axhline(0, color="#ccc", lw=0.6)
    # callout
    ax.annotate("Strict novel:\nMAE 0.658, $r$=0.525\nvs random 0.996",
                xy=(0 + w / 2, 0.525), xytext=(1.6, 0.55),
                fontsize=7, color=PAL["navy"],
                arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.8))

    # Shared legend between suptitle and left-aligned subplot titles.
    fig.suptitle("Property control on HiFlow-MOF outputs (disjoint OOF surrogate)", fontsize=11, y=0.98)
    fig.legend(
        [h_all, h_sn],
        ["All de novo ($n=4331$)", "Strictly novel ($n=1682$)"],
        loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=7, frameon=False,
        borderaxespad=0.0, handletextpad=0.4, columnspacing=1.2,
    )
    fig.subplots_adjust(top=0.80, wspace=0.28)
    save(fig, "fig1_parity_and_controls")


def fig_funnel_novelty():
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.0), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    stages = ["Checked recipes", "Buildable", "Assembled (97.9%)"]
    vals = [5034, 2278, 2230]
    cols = [PAL["softnavy"], PAL["teal"], PAL["navy"]]
    ypos = np.arange(len(stages))
    ax.barh(ypos, vals, color=cols, edgecolor="white", height=0.65)
    ax.set_yticks(ypos, stages)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v + 50, i, f"{v:,}", va="center", fontsize=9, fontweight="bold")
    ax.set_xlabel("Number of recipes")
    ax.set_title("Deterministic buildability pre-check")
    ax.set_xlim(0, 6200)
    # rejection inset as text box
    rej = (
        "Top rejection causes (of 2,756):\n"
        "• Missing linker consensus: 705\n"
        "• Unused topology code: 672\n"
        "• Node RMSD > 0.50 Å: 482\n"
        "• Missing metal SBU: 378"
    )
    ax.text(0.98, 0.02, rej, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7, color=PAL["slate"],
            bbox=dict(boxstyle="round,pad=0.35", facecolor=PAL["soft"], edgecolor="#CBD5E1", lw=0.8))

    # Donut
    ax2 = axes[1]
    sizes = [524, 377, 266]
    labels = ["Strictly Novel\nvs Full ARC", "Linker-Order\nPermutations", "Zero-Shot\nARC Recovery"]
    colors = [PAL["navy"], PAL["amber"], PAL["teal"]]
    wedges, *_ = ax2.pie(
        sizes, colors=colors, startangle=90,
        wedgeprops=dict(width=0.42, edgecolor="white", linewidth=1.5),
    )
    ax2.text(0, 0, "1,167\nDistinct", ha="center", va="center", fontsize=11, fontweight="bold", color=PAL["navy"])
    # external callouts
    callouts = [
        (524, "524 (45%)", PAL["navy"]),
        (377, "377 (32%)", PAL["amber"]),
        (266, "266 (23%)", PAL["teal"]),
    ]
    ang = 90
    for size, txt, c in callouts:
        sweep = 360 * size / sum(sizes)
        mid = math.radians(ang - sweep / 2)
        x, y = 1.25 * math.cos(mid), 1.25 * math.sin(mid)
        ax2.annotate(f"{labels[callouts.index((size, txt, c))]}\n{txt}",
                     xy=(0.85 * math.cos(mid), 0.85 * math.sin(mid)),
                     xytext=(x * 1.05, y * 1.05),
                     fontsize=7.5, ha="center", color=c, fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=c, lw=0.8))
        ang -= sweep
    ax2.set_title("Full-ARC novelty of distinct recipes")
    fig.tight_layout()
    save(fig, "fig2_novelty_buildability_funnel")


def fig_uma_8way():
    labels = [
        "As-Assembled (PORMake)",
        "Uncoupled Chunk Flow",
        "SHCF w/o Periodic Halo",
        "SHCF w/o Sequential Order",
        "SHCF w/o Physics Loss",
        "SHCF (Rigid-Noise Prior)",
        "SHCF (0.15 Å / 5°)",
        "SHCF (Ours)",
    ]
    f0 = [18.0, 34.0, 18.0, 18.0, 18.0, 21.7, 13.3, 11.3]
    de = [0.186, 0.493, 0.121, 0.113, 0.134, 0.175, 0.143, 0.110]
    colors = [
        PAL["softnavy"], PAL["coral"],
        "#F0C4B8", "#E8A598", "#D9897A",
        "#A8B8C8", "#6B8AA8", PAL["navy"],
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))
    ypos = np.arange(len(labels))
    ax = axes[0]
    ax.barh(ypos, f0, color=colors, edgecolor="white", height=0.72)
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Median $F_0$ [eV/Å] (lower better)")
    ax.set_title("UMA start force ($n=19$ paired)")
    ax.set_xlim(0, 42)
    for y, v in zip(ypos, f0):
        ax.text(v + 0.5, y, f"{v:.1f}", va="center", fontsize=7.5,
                fontweight="bold" if y == len(labels) - 1 else "normal",
                color=PAL["navy"] if y == len(labels) - 1 else "#333")
    # highlight ours
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(PAL["navy"])

    ax = axes[1]
    ax.barh(ypos, de, color=colors, edgecolor="white", height=0.72)
    ax.set_yticks(ypos, labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel(r"Median $|\mathrm{d}E/\mathrm{atom}|$ [eV]")
    ax.set_title("UMA energy change")
    ax.set_xlim(0, 0.58)
    for y, v in zip(ypos, de):
        ax.text(v + 0.008, y, f"{v:.3f}", va="center", fontsize=7.5,
                fontweight="bold" if y == len(labels) - 1 else "normal")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(PAL["navy"])
    ax.annotate("175 FIRE steps\n84% converged\n84% win vs PORMake",
                xy=(0.110, len(labels) - 1), xytext=(0.28, 5.2),
                fontsize=7.5, color=PAL["navy"],
                arrowprops=dict(arrowstyle="->", color=PAL["navy"], lw=0.9),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#EEF2F7", edgecolor=PAL["navy"], lw=0.6))

    fig.suptitle("Independent UMA-$s$-1p2/odac geometry benchmark", fontsize=11, y=1.01)
    fig.tight_layout()
    save(fig, "fig3_uma_3way_comparison")


def _gen_topology_from_pre(cif_path: Path) -> str:
    """Read generated recipe topology from PORMake CIF header (not the query id)."""
    import re
    try:
        head = cif_path.read_text(errors="ignore")[:1200]
    except OSError:
        return "net"
    m = re.search(r"#\s*Topology\s+([A-Za-z0-9_\-]+)", head)
    return m.group(1) if m else "net"


def fig_ablation_structures():
    """4-col ablation of the same generated crystal (no True-ARC query column)."""
    import sys
    ROOT = OUT.parents[2]  # after_break
    sys.path.insert(0, str(ROOT / "paper_artifacts"))
    import viz_crystal as vc

    cif_dir = ROOT / "paper_artifacts" / "showcase_cifs"
    cases = [
        ("DB0-m3_o20_o25_f0_nbo.sym.137_repeat", 0.126, "28.9", "6.6"),
        ("DB0-m29_o99_o45_f0_pts.sym.140_repeat", 0.532, "6.3", "3.7"),
        ("DB0-m3_o8_o28_f0_pcu.sym.106_repeat", 0.269, "4.6", "3.9"),
        ("DB0-m2_o1_o23_f0_nbo.sym.92_repeat", 0.192, "3.4", "2.2"),
    ]
    col_keys = ["pre", "ab31", "ab32_v2", "final"]
    col_titles = [
        "As-Assembled (PORMake)",
        "Uncoupled Chunk Flow",
        "SHCF (Rigid-Noise Prior)",
        "SHCF (Ours)",
    ]
    rows = []
    man = ROOT / "paper_artifacts" / "showcase_manifest.json"
    blob = json.loads(man.read_text()) if man.is_file() else {}
    for i, (qid, ystar, f0p, f0f) in enumerate(cases, start=1):
        panels = {}
        for k, suf in [("pre", "pre"), ("ab31", "ab31"), ("ab32_v2", "ab32_v2"), ("final", "final")]:
            p = cif_dir / f"{qid}_{suf}.cif"
            if p.is_file():
                panels[k] = str(p)
        if "final" not in panels or "pre" not in panels:
            print(f"skip {qid}: missing panels")
            continue
        item = next((it for it in blob.get("items", []) if it.get("query_id") == qid), None)
        topo = (item or {}).get("gen_topology") or _gen_topology_from_pre(Path(panels["pre"]))
        # Persist topology back into a lightweight field for the manifest consumers.
        if item is not None:
            item["gen_topology"] = topo
        notes = {}
        if item and item.get("uma_notes"):
            notes = {
                "pre": item["uma_notes"].get("pre", ""),
                "ab31": item["uma_notes"].get("ab31", ""),
                "ab32_v2": item["uma_notes"].get("ab32_v2", ""),
                "final": item["uma_notes"].get("final", "").split("\n")[0],
            }
        cap = f"MOF-{i} ({topo} net)  |  $y^*={ystar:.2f}$ mmol/g  |  $F_0$: {f0p} → {f0f} eV/Å"
        rows.append({"caption": cap, "panels": panels, "panel_notes": notes})

    if blob.get("items"):
        man.write_text(json.dumps(blob, indent=2) + "\n")

    fig_png = OUT / "fig4_ablation_structures.png"
    fig_pdf = OUT / "fig4_ablation_structures.pdf"
    try:
        vc.render_grid_figure(
            rows, fig_png, fig_pdf, dpi=300,
            col_keys=col_keys,
            col_titles=col_titles,
        )
        print(f"wrote {fig_pdf.name} ({fig_pdf.stat().st_size/1024:.1f} KB)")
    except Exception as e:
        print(f"WARN ablation grid via viz_crystal failed: {e}; writing placeholder text figure")
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        ax.text(0.5, 0.5, "See showcase CIFs; re-render failed:\n" + str(e), ha="center", va="center")
        save(fig, "fig4_ablation_structures")


def main():
    setup()
    fig_property_controls()
    fig_funnel_novelty()
    fig_uma_8way()
    fig_ablation_structures()
    print("DONE", OUT)


if __name__ == "__main__":
    main()
