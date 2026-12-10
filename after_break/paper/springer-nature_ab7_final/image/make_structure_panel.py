#!/usr/bin/env python3
"""Compose the RetFlow structure-comparison figures (relax strip and 4x4 gallery).

Each source strip (2160x648 px, four axes drawn at 10 px/A, origin at the cell
centre of mass) is cut into its four panels, which are cropped to a +-15 A window
around the origin and re-laid out at a much larger size than in the raw strip.
The same window is used for every panel.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SELECTED = ROOT / "ablation_7_energy_cond" / "structure_views" / "selected"
OUT_DIR = Path(__file__).resolve().parent

# axes frames in the source strips (px): x-start of each panel, y range, size
X0 = [80, 615, 1151, 1686]
Y0, SIDE = 116, 456
CX, CY = 228, 228  # origin inside each axes (px)
HALF = 150  # crop half-width in px -> 15 A

# (file, framework tag, RetFlow/true formula, N, CDVAE formula, N_cdvae, CDVAE sample index)
PICKS = [
    ("0177_ATIBAG__sid107848.png", "ATIBAG", "MnH$_2$(CO$_2$)$_2$", 108, "ErCo$_4$H$_{35}$C$_{41}$O$_{25}$", 106, 177),
    ("0243_BEPNOB__sid10996.png", "BEPNOB-1", "ZnH$_{10}$C$_9$(NO)$_2$", 144, "Zr$_3$Ga$_3$H$_{29}$C$_{37}$NO$_{29}$", 102, 243),
    ("0252_BEPNOB__sid11249.png", "BEPNOB-2", "ZnH$_{10}$C$_9$(NO)$_2$", 144, "Zr$_2$H$_{31}$C$_{52}$NO$_{14}$", 100, 252),
    ("0433_CAXVII_0.16_0__sid104509.png", "CAXVII", "Fe$_{12}$H$_{19}$(C$_{10}$O$_9$)$_4$", 107, "Zn$_7$H$_{35}$C$_{71}$O$_{25}$", 138, 433),
]
COLS = ["RetFlow\nbefore relaxation", "RetFlow\nafter relaxation", "CDVAE\n(same index)", "True test\ncrystal"]


def panels(name: str):
    im = Image.open(SELECTED / name).convert("RGB")
    out = []
    for x in X0:
        cx, cy = x + CX, Y0 + CY
        out.append(im.crop((cx - HALF, cy - HALF, cx + HALF, cy + HALF)))
    return out


def draw(ax, img, text=None, fs=6.5, scalebar=False):
    ax.imshow(img, interpolation="lanczos", extent=(-15, 15, -15, 15))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
        s.set_color("#777777")
    if scalebar:
        ax.plot([-13.5, -8.5], [-13, -13], color="black", lw=1.2, solid_capstyle="butt")
        ax.text(-11, -12.2, "5 Å", ha="center", va="bottom", fontsize=fs - 0.5)
    if text:
        ax.set_xlabel(text, fontsize=fs, labelpad=2)


def labels_for(pick):
    _, _, f, n, fc, nc, _ = pick
    return [f"{f}, $N$={n}", f"{f}, $N$={n}", f"{fc}, $N$={nc}", f"{f}, $N$={n}"]


def make_relaxation_focus() -> Path:
    pick = PICKS[0]
    ims = panels(pick[0])
    fig = plt.figure(figsize=(6.92, 2.45), facecolor="white")
    gs = GridSpec(1, 4, figure=fig, left=0.005, right=0.995, top=0.82, bottom=0.14, wspace=0.05)
    labs = labels_for(pick)
    for i in range(4):
        ax = fig.add_subplot(gs[0, i])
        draw(ax, ims[i], labs[i], fs=7.5, scalebar=(i == 0))
        ax.set_title(COLS[i], fontsize=8, pad=3, linespacing=1.15)
    out = OUT_DIR / "structure_relax_strip.pdf"
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "structure_relax_strip.png", dpi=200, facecolor="white")
    plt.close(fig)
    return out


def make_main_gallery() -> Path:
    fig = plt.figure(figsize=(6.92, 6.5), facecolor="white")
    gs = GridSpec(4, 4, figure=fig, left=0.07, right=0.995, top=0.945, bottom=0.015, wspace=0.05, hspace=0.20)
    for r, pick in enumerate(PICKS):
        ims = panels(pick[0])
        labs = labels_for(pick)
        for c in range(4):
            ax = fig.add_subplot(gs[r, c])
            draw(ax, ims[c], labs[c], fs=6.3, scalebar=(r == 0 and c == 0))
            if r == 0:
                ax.set_title(COLS[c], fontsize=7.5, pad=3, linespacing=1.15)
            if c == 0:
                ax.text(-0.09, 0.5, f"({'abcd'[r]}) {pick[1]}", transform=ax.transAxes,
                        rotation=90, ha="right", va="center", fontsize=7.5, fontweight="bold")
    out = OUT_DIR / "structure_compare_gallery.pdf"
    fig.savefig(out, dpi=300, facecolor="white")
    fig.savefig(OUT_DIR / "structure_compare_gallery.png", dpi=200, facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for p in (make_relaxation_focus(), make_main_gallery()):
        print(p)
