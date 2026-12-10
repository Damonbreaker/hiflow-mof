#!/usr/bin/env python3
"""Schematic figures for the ICML paper: Fig. 1 (graphical_abstract) and Fig. 2 (fig_method_shcf).

Drawn on an inch-addressed canvas at the exact printed text width (6.75 in) so every font size below is the true
printed size.  Numbers/labels are the same as the paper text (n=60 UMA panel etc.); nothing is recomputed.
Run: python make_icml_schematics.py [--out-dir DIR] [--only ga method]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import icml_fig_style as S
from icml_fig_style import CORAL, CORAL_L, INK, NAVY, NAVY_L, SLATE, SLATE_L, TEAL, TEAL_L, plt, save

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE.parent / "paper" / "icml2027" / "image"
GOLD = "#D08A1E"
GOLD_D = "#9A6212"
PANEL_BG = "#F7F9FC"
EDGE = "#C5CEDA"
ORANGE_BG = "#FBF1E9"
TEAL_BG = "#E9F4F5"
LAT_BG = "#E8EEF6"


class Canvas:
    def __init__(self, w: float, h: float):
        self.fig = plt.figure(figsize=(w, h))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, w)
        self.ax.set_ylim(0, h)
        self.ax.axis("off")
        self.w, self.h = w, h

    def box(self, x, y, w, h, fc="white", ec=EDGE, lw=0.7, r=0.04, z=1):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z)
        self.ax.add_patch(p)
        return p

    def text(self, x, y, s, size=6.6, color=INK, ha="center", va="center", weight="normal", style="normal", z=5,
             ls=1.25, **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style,
                            zorder=z, linespacing=ls, **kw)

    def pill(self, x, y, w, h, s, fc, tc="white", size=6.3, weight="bold", ec="none", lw=0.6, z=4):
        self.box(x, y, w, h, fc=fc, ec=ec, lw=lw, r=min(h / 2, 0.06), z=z)
        self.text(x + w / 2, y + h / 2, s, size=size, color=tc, weight=weight, z=z + 1)

    def arrow(self, p0, p1, color=NAVY, lw=1.0, ms=7, z=3, rad=0.0, style="-|>"):
        a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, zorder=z,
                            connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0)
        self.ax.add_patch(a)

    def circ(self, x, y, r, fc, ec="none", lw=0.5, z=4, alpha=1.0, ls="-"):
        self.ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z, alpha=alpha, ls=ls))

    def atom(self, x, y, r, fc=GOLD, z=5):
        self.circ(x, y, r, GOLD_D, z=z)
        self.circ(x - r * 0.12, y + r * 0.12, r * 0.82, fc, z=z + 0.1)
        self.circ(x - r * 0.33, y + r * 0.35, r * 0.28, "#F2C777", z=z + 0.2)

    def line(self, xs, ys, color=INK, lw=0.8, z=3, ls="-"):
        self.ax.plot(xs, ys, color=color, lw=lw, zorder=z, ls=ls, solid_capstyle="round")


def cube(c: Canvas, cx, cy, s, node=GOLD, edge=NAVY, lw=0.8, z=5):
    """Small isometric unit-cell icon: metal nodes at corners, linker bars on edges."""
    dx, dy = s * 0.35, s * 0.28
    front = np.array([[cx - s / 2, cy - s / 2 - dy / 2], [cx + s / 2, cy - s / 2 - dy / 2],
                      [cx + s / 2, cy + s / 2 - dy / 2], [cx - s / 2, cy + s / 2 - dy / 2]])
    back = front + np.array([dx, dy])
    for a, b in zip(front, np.roll(front, -1, 0)):
        c.line([a[0], b[0]], [a[1], b[1]], edge, lw, z)
    for a, b in zip(back, np.roll(back, -1, 0)):
        c.line([a[0], b[0]], [a[1], b[1]], edge, lw * 0.8, z - 0.5, ls=(0, (2, 1.5)))
    for a, b in zip(front, back):
        c.line([a[0], b[0]], [a[1], b[1]], edge, lw, z)
    for p in np.vstack([front, back]):
        c.circ(p[0], p[1], s * 0.065, node, GOLD_D, 0.35, z + 0.3)


def benzene(c: Canvas, cx, cy, r, color=NAVY, lw=0.8, bars=True, z=5):
    ang = np.radians(np.arange(6) * 60 + 30)
    pts = np.c_[cx + r * np.cos(ang), cy + r * np.sin(ang)]
    c.ax.add_patch(Polygon(pts, closed=True, fc="none", ec=color, lw=lw, zorder=z))
    c.circ(cx, cy, r * 0.55, "none", color, lw * 0.7, z)
    if bars:
        c.line([cx - r * 2.0, cx - r], [cy, cy], color, lw, z)
        c.line([cx + r, cx + r * 2.0], [cy, cy], color, lw, z)
        for sx in (-2.0, 2.0):
            c.circ(cx + sx * r, cy, r * 0.2, "white", color, lw * 0.8, z + 0.1)


# ===================================================================================== Fig. 1 graphical abstract
LP = 0.093  # line pitch (in) of a 6 pt, linespacing-1.15 text line


def fig_ga(out: Path) -> None:
    W, H = S.TXT_W, 3.0
    c = Canvas(W, H)
    c.box(0.02, H - 0.235, W - 0.04, 0.215, fc=NAVY, ec="none", r=0.04)
    c.text(W / 2, H - 0.128, "End-to-End Inference: Hierarchical Latent-to-Atomic Flow Matching for De Novo MOF Inverse Design",
           size=7.8, color="white", weight="bold")
    top, bot = H - 0.29, 0.02
    cols = {"in": (0.02, 0.62), "lrf": (0.79, 1.27), "bld": (2.21, 1.58), "shc": (3.94, 1.37), "out": (5.46, 1.27)}
    pan = {k: v for k, v in cols.items()}
    for k, (x, w) in cols.items():
        c.box(x, bot, w, top - bot, fc=PANEL_BG, ec=EDGE, lw=0.8, r=0.05, z=0)
    hh = 0.29

    def header(k, s_):
        x, w = pan[k]
        c.box(x + 0.04, top - 0.04 - hh, w - 0.08, hh, fc=NAVY, ec="none", r=0.04, z=2)
        c.text(x + w / 2, top - 0.04 - hh / 2, s_, size=7.0, color="white", weight="bold", z=6, ls=1.1)
        return top - 0.04 - hh - 0.04

    def role(k, y, s_, fc, ec, tc):
        x, w = pan[k]
        c.box(x + 0.08, y - 0.235, w - 0.16, 0.235, fc=fc, ec=ec, lw=0.7, r=0.045, z=2)
        c.text(x + w / 2, y - 0.1175, s_, size=6.0, color=tc, weight="bold", z=6, ls=1.1)
        return y - 0.235 - 0.04

    ya = 1.30
    for (a_, b_), lab in ((("in", "lrf"), None), (("lrf", "bld"), "recipes"), (("bld", "shc"), "cell $x_0$"),
                          (("shc", "out"), "$x_1$")):
        xa = pan[a_][0] + pan[a_][1]
        xb = pan[b_][0]
        c.arrow((xa - 0.012, ya), (xb + 0.012, ya), NAVY, 1.0, 6, z=7)
        if lab:
            tw = 0.44 if lab == "recipes" else 0.40 if lab.startswith("cell") else 0.22
            c.box((xa + xb) / 2 - tw / 2, ya + 0.05, tw, 0.15, fc="white", ec=EDGE, lw=0.5, r=0.05, z=8)
            c.text((xa + xb) / 2, ya + 0.125, lab, size=5.9, color=NAVY, weight="bold", z=9)

    # ---------------- Input
    x, w = pan["in"]
    y = header("in", "Input")
    c.box(x + 0.04, y - 0.62, w - 0.08, 0.62, fc=CORAL, ec="none", r=0.04, z=2)
    c.text(x + w / 2, y - 0.31, "Target\nCO$_2$ WC\n$y^{\\star}$ (e.g.\n2.8 mmol/g)", size=5.9, color="white", weight="bold", ls=1.12, z=6)
    yb_ = y - 0.72
    c.box(x + 0.04, yb_ - 1.06, w - 0.08, 1.06, fc=NAVY, ec="none", r=0.04, z=2)
    c.text(x + w / 2, yb_ - 0.53, "Gaussian\nnoise\n$N{=}64$\ndraws\n$z_0\\sim\\mathcal{N}$\n$(\\mu,\\,\\mathrm{diag}\\,\\sigma^2)$",
           size=5.9, color="white", weight="bold", ls=1.15, z=6)
    c.text(x + w / 2, yb_ - 1.4, "Direct de\nnovo infer-\nence from\n$y^{\\star}$ + noise", size=5.9, color=INK, ls=1.18)

    # ---------------- 1. LRF
    x, w = pan["lrf"]
    y = header("lrf", "1. Latent Recipe\nFlow (LRF)")
    y = role("lrf", y, "Role: Property-\nConditioned Design", "#FCEBDD", "#E4B48F", CORAL)
    bh = 0.95
    by0 = y
    c.box(x + 0.05, by0 - bh, w - 0.10, bh, fc=LAT_BG, ec="#C6D2E3", lw=0.6, r=0.04, z=1.5)
    c.text(x + w / 2, by0 - 0.08, "JEPA-aligned latent\nspace (512-d)", size=5.9, color=NAVY, weight="bold", ls=1.1)
    c.text(x + w / 2, by0 - 0.27, "Flow ODE (25 steps, CFG = 2.5)", size=5.7, color=CORAL, weight="bold")
    rng = np.random.default_rng(3)
    z0 = (x + 0.30, by0 - 0.58)
    for pt in rng.normal(size=(9, 2)) * 0.075 + np.array(z0):
        c.circ(pt[0], pt[1], 0.014, SLATE, z=3, alpha=0.8)
    c.circ(z0[0], z0[1], 0.1, "none", SLATE, 0.6, z=3, ls=(0, (2, 1.5)))
    t = np.linspace(0, 1, 40)
    xe, ye = x + w - 0.33, by0 - 0.46
    cx_ = z0[0] + 0.07 + (xe - z0[0] - 0.07) * t
    cy_ = (z0[1] + 0.03) + (ye - z0[1] - 0.03) * (1 - (1 - t) ** 2.2)
    c.line(cx_, cy_, CORAL, 1.3, 4)
    c.circ(xe, ye, 0.03, CORAL, z=5)
    c.text(xe + 0.07, ye + 0.01, "$\\hat{z}$", size=7, color=INK, ha="left")
    c.text(xe + 0.02, ye - 0.11, "unseen", size=5.7, color=SLATE)
    c.text(z0[0] - 0.02, z0[1] - 0.16, "$z_0$", size=6.4, color=SLATE)
    ya_ = by0 - bh
    c.arrow((x + w / 2, ya_ - 0.005), (x + w / 2, ya_ - 0.095), NAVY, 0.9, 6)
    yb = ya_ - 0.095 - 0.2
    c.box(x + 0.06, yb, w - 0.12, 0.2, fc="white", ec=EDGE, lw=0.7, r=0.04, z=2)
    c.text(x + w / 2, yb + 0.10, "$\\bf{ARD}$ decoder, greedy $T{=}0$", size=6.0, z=6)
    yt = yb - 0.04 - 0.14
    wx = (w - 0.12) / 3
    for k, (lab, fc, ec, tc) in enumerate((("Metal", "#FCEBDD", "#E4B48F", CORAL), ("Linker", "#E8ECF3", "#9AA9C0", NAVY),
                                           ("Net", TEAL_BG, TEAL_L, TEAL))):
        c.pill(x + 0.06 + k * wx + 0.015, yt, wx - 0.03, 0.14, lab, fc, tc, 5.9, "bold", ec, 0.6)
    c.text(x + w / 2, yt - 0.14, "Deduplicate &\nremove train recipes", size=5.9, ls=1.12)
    c.pill(x + 0.06, bot + 0.05, w - 0.12, 0.27, "99.92% valid recipes\n(320k draws)", TEAL, "white", 6.0)

    # ---------------- 2. Buildability & assembly
    x, w = pan["bld"]
    y = header("bld", "2. Buildability Screen\n& 3D Assembly")
    y = role("bld", y, "Role: Screening &\nTarget Selection", TEAL_BG, TEAL_L, TEAL)
    iw = (w - 0.1 - 2 * 0.05) / 3
    for k, (lab, kind) in enumerate((("Metal", "m"), ("Linker", "l"), ("Topology", "t"))):
        bx = x + 0.05 + k * (iw + 0.05)
        ec = {"m": "#E4B48F", "l": "#9AA9C0", "t": TEAL_L}[kind]
        c.box(bx, y - 0.27, iw, 0.27, fc="white", ec=ec, lw=0.8, r=0.04, z=2)
        if kind == "m":
            c.atom(bx + iw / 2, y - 0.095, 0.048)
        elif kind == "l":
            benzene(c, bx + iw / 2, y - 0.095, 0.04, NAVY, 0.7)
        else:
            cube(c, bx + iw / 2 - 0.03, y - 0.095, 0.105, TEAL, TEAL, 0.7)
        c.text(bx + iw / 2, y - 0.222, lab, size=5.8, weight="bold")
    yf = y - 0.27 - 0.04
    fw, fh = w - 0.1, 0.70
    c.ax.add_patch(Polygon([[x + 0.05, yf], [x + 0.05 + fw, yf], [x + 0.05 + fw * 0.93, yf - fh], [x + 0.05 + fw * 0.07, yf - fh]],
                           closed=True, fc=TEAL_BG, ec=TEAL_L, lw=0.9, zorder=2))
    c.text(x + w / 2, yf - 0.115, "Deterministic Buildability\nPre-Check", size=6.1, weight="bold", ls=1.1)
    c.text(x + w / 2, yf - 0.30, "fragment consensus, coordination,\nRMSD $\\leq$ 0.50 Å", size=5.7, ls=1.12, color="#344054")
    c.pill(x + w / 2 - 0.62, yf - 0.585, 1.24, 0.13, "97.9% build (5,034 $\\rightarrow$ 2,278)", TEAL, "white", 5.8)
    c.text(x + w / 2, yf - 0.655, "$-$2,756 unbuildable", size=5.6, color=CORAL, weight="bold")
    y2 = yf - fh
    c.arrow((x + w / 2, y2 - 0.005), (x + w / 2, y2 - 0.07), NAVY, 0.9, 6)
    ya2 = y2 - 0.075
    ah = 0.40
    c.box(x + 0.05, ya2 - ah, w - 0.10, ah, fc="white", ec=EDGE, lw=0.7, r=0.04, z=2)
    c.text(x + 0.10, ya2 - 0.07, "PORMake 3D Assembly", size=6.0, weight="bold", ha="left")
    cube(c, x + 0.22, ya2 - 0.25, 0.16, GOLD, NAVY, 0.8)
    c.text(x + 0.42, ya2 - 0.245, "up to 4\nbuilds/query", size=5.8, ha="left", ls=1.1)
    c.pill(x + w - 0.68, ya2 - 0.30, 0.60, 0.12, "86.6% de novo", TEAL, "white", 5.4)
    y3 = ya2 - ah
    c.arrow((x + w / 2, y3 - 0.005), (x + w / 2, y3 - 0.065), NAVY, 0.9, 6)
    oy0 = y3 - 0.07
    oh = oy0 - (bot + 0.05)
    c.box(x + 0.05, bot + 0.05, w - 0.10, oh, fc="#F0F2F5", ec="#C9CFD8", lw=0.7, r=0.04, z=2)
    c.text(x + w / 2, oy0 - 0.07, "Disjoint-Fold OOF Surrogate", size=6.0, weight="bold")
    c.text(x + w / 2, oy0 - 0.195, "folds $\\{0,1,2\\}$ select closest to $y^{\\star}$;\nfolds $\\{3,4\\}$ held out", size=5.7, ls=1.12)
    c.pill(x + w / 2 - 0.55, bot + 0.065, 1.1, 0.12, "Selected PORMake CIF ($x_0$)", NAVY, "white", 5.6)

    # ---------------- 3. SHCF
    x, w = pan["shc"]
    y = header("shc", "3. Sequential Halo\nChunk Flow (SHCF)")
    y = role("shc", y, "Role: Physics-Informed\nGeometry Repair", "#E8ECF3", "#9AA9C0", NAVY)
    c.text(x + w / 2, y - 0.095, "$E(3)$ ChunkFlowNet | 50 ODE steps\nFixed lattice & elements", size=5.8, ls=1.12, color="#344054")
    yp = y - 0.20

    def halo_box(y_top_, h_, title, bg, tcol, kind, cap):
        c.text(x + w / 2, y_top_ - 0.06, title, size=6.1, color=tcol, weight="bold")
        by = y_top_ - h_
        bh_ = h_ - 0.24
        c.box(x + 0.05, by + 0.14, w - 0.10, bh_ - 0.02, fc=bg, ec="#E4D4C5" if kind == "m" else TEAL_L, lw=0.6, r=0.04, z=1.5)
        cx_, cy_ = x + w / 2, by + 0.14 + (bh_ - 0.02) / 2
        c.circ(cx_, cy_, 0.15, "none", SLATE, 0.8, z=3, ls=(0, (3, 2)))
        for ang in np.radians([20, 80, 140, 200, 260, 320]):
            c.circ(cx_ + 0.175 * np.cos(ang), cy_ + 0.175 * np.sin(ang), 0.015, SLATE, z=3, alpha=0.8)
        if kind == "m":
            c.atom(cx_, cy_, 0.036)
            for ang in np.radians([90, 210, 330]):
                c.line([cx_, cx_ + 0.085 * np.cos(ang)], [cy_, cy_ + 0.085 * np.sin(ang)], CORAL, 0.9, 4)
                c.circ(cx_ + 0.085 * np.cos(ang), cy_ + 0.085 * np.sin(ang), 0.016, "#6C7BD0", NAVY, 0.4, z=5)
        else:
            benzene(c, cx_, cy_, 0.038, NAVY, 0.7, bars=True)
            for ang in np.radians([45, 135, 225, 315]):
                c.atom(cx_ + 0.125 * np.cos(ang), cy_ + 0.125 * np.sin(ang), 0.02)
        c.text(x + w / 2, by + 0.055, cap, size=5.8, color="#344054")

    ph = 0.68
    halo_box(yp, ph, "Pass 1 \u2014 Metal SBU Flow", ORANGE_BG, CORAL, "m", "halo pinned ($v{=}0$); SBU moves")
    yw = yp - ph - 0.015
    c.pill(x + w / 2 - 0.58, yw - 0.13, 1.16, 0.13, "Write back & update cell", NAVY, "white", 5.7)
    yq = yw - 0.13 - 0.01
    c.arrow((x + w / 2, yq), (x + w / 2, yq - 0.045), NAVY, 0.8, 5)
    halo_box(yq - 0.04, ph, "Pass 2 \u2014 Organic Linker Flow", TEAL_BG, TEAL, "l", "close metal\u2013linker bonds")
    c.pill(x + 0.05, bot + 0.05, w - 0.10, 0.25, "Local prior + $t^2$ bond/repulsion\n+ EMA | Zero clash relief", "#4B5563", "white", 5.6)

    # ---------------- Output & audit
    x, w = pan["out"]
    y = header("out", "Output & Audit")
    c.box(x + 0.06, y - 0.52, w - 0.12, 0.52, fc="white", ec=EDGE, lw=0.7, r=0.04, z=2)
    cube(c, x + w / 2 - 0.03, y - 0.22, 0.22, GOLD, NAVY, 0.9)
    c.text(x + w / 2, y - 0.45, "De Novo MOF (.cif)", size=6.2, weight="bold")
    ya_ = y - 0.58
    c.box(x + 0.04, bot + 0.04, w - 0.08, ya_ - bot - 0.04, fc=NAVY, ec="none", r=0.045, z=2)
    xt = x + 0.09
    yy = ya_ - 0.06
    c.text(xt, yy, "Independent Audit", size=6.3, color="white", weight="bold", ha="left", va="top")
    c.text(xt, yy - LP, "(5,000 test queries)", size=5.7, color="#D6DEEA", ha="left", va="top")
    yy -= 2 * LP + 0.045
    items = [("Novelty:", ["524 strictly novel vs.", "full ARC (33.6% of queries)"]),
             ("Property:", ["OOF MAE 0.658, $r{=}0.525$", "(vs. 0.996 random)"]),
             ("Physics:", ["UMA-$s$-1p2 $F_0$: 12.34", "$\\rightarrow$ 10.30 eV/Å, 37/60 wins", "($p{=}0.0066$); +HardFlow", "96.7% conv."])]
    for head, body in items:
        c.text(xt, yy, head, size=5.8, color="white", weight="bold", ha="left", va="top")
        for j, ln in enumerate(body):
            c.text(xt, yy - (j + 1) * LP, ln, size=5.6, color="white", ha="left", va="top")
        yy -= (len(body) + 1) * LP + 0.03
    c.text(xt, bot + 0.08, "Evaluated via disjoint OOF\nsurrogates & UMA relaxation\n(no GCMC).", size=5.4, color="#C3CEDE",
           ha="left", va="bottom", style="italic", ls=1.05)
    save(c.fig, out / "graphical_abstract", pad_inches=0.03)


# ===================================================================================== Fig. 2 SHCF mechanism
def fig_method(out: Path) -> None:
    W, H = S.TXT_W, 2.25
    c = Canvas(W, H)
    gap = 0.09
    pw = (W - 0.04 - 2 * gap) / 3
    xs = [0.02 + k * (pw + gap) for k in range(3)]
    bot, top = 0.02, H - 0.02
    titles = ["(a) Periodic minimum-image halo (3.5 Å)", "(b) Two-stage sequential coupling", "(c) $t^2$-weighted physics schedule"]
    for k, x in enumerate(xs):
        c.box(x, bot, pw, top - bot, fc=PANEL_BG, ec=EDGE, lw=0.8, r=0.05, z=0)
        c.box(x + 0.05, top - 0.265, pw - 0.1, 0.225, fc=NAVY, ec="none", r=0.04, z=2)
        c.text(x + pw / 2, top - 0.152, titles[k], size=7.6, color="white", weight="bold", z=6)
    CAP = "#2B3646"
    FC = 7.0
    # ---- (a)
    x = xs[0]
    cx, cy = x + pw / 2, 1.33
    c.circ(cx, cy, 0.52, "none", SLATE, 1.0, z=3, ls=(0, (3.5, 2.5)))
    for a in np.radians([15, 70, 130, 190, 245, 310]):
        c.circ(cx + 0.4 * np.cos(a), cy + 0.4 * np.sin(a), 0.032, SLATE, z=3, alpha=0.85)
    c.atom(cx, cy, 0.1)
    for a in np.radians([60, 180, 300]):
        px, py = cx + 0.19 * np.cos(a), cy + 0.19 * np.sin(a)
        c.line([cx, px], [cy, py], NAVY, 1.1, 4)
        c.circ(px, py, 0.04, "#6C7BD0", NAVY, 0.5, z=5)
    c.text(cx + 0.58, cy - 0.60, "3.5 Å halo", size=7.2, color=NAVY, weight="bold", ha="center")
    c.arrow((cx + 0.50, cy - 0.53), (cx + 0.37, cy - 0.37), NAVY, 0.7, 5)
    c.text(x + pw / 2, 0.40, "Active chunk trainable; halo atoms pinned\n($v_{\\mathrm{halo}}{=}0$). Periodic minimum-image\nneighbours only.",
           size=FC, color=CAP, ls=1.25)
    # ---- (b)
    x = xs[1]
    bw = pw - 0.30
    bx = x + (pw - bw) / 2
    y1 = 1.44
    c.box(bx, y1, bw, 0.46, fc=ORANGE_BG, ec="#E4B48F", lw=0.8, r=0.04, z=2)
    c.text(bx + bw / 2, y1 + 0.33, "Stage 1 \u2014 Metal SBU ODE ($t{:}\\,0\\rightarrow 1$)", size=7.2, weight="bold", color=INK)
    c.text(bx + bw / 2, y1 + 0.13, "metal SBU moves inside pinned halo", size=6.9, color=CAP)
    c.arrow((x + pw / 2, y1 - 0.005), (x + pw / 2, y1 - 0.14), NAVY, 1.0, 7)
    yw = y1 - 0.14 - 0.2
    c.pill(x + pw / 2 - 0.66, yw, 1.32, 0.2, "Write back & recompute halo", "#EEF1F6", INK, 7.0, "bold", EDGE, 0.8)
    c.arrow((x + pw / 2, yw - 0.005), (x + pw / 2, yw - 0.135), NAVY, 1.0, 7)
    y2 = yw - 0.135 - 0.46
    c.box(bx, y2, bw, 0.46, fc=TEAL_BG, ec=TEAL_L, lw=0.8, r=0.04, z=2)
    c.text(bx + bw / 2, y2 + 0.33, "Stage 2 \u2014 Linker ODE ($t{:}\\,0\\rightarrow 1$)", size=7.2, weight="bold", color=INK)
    c.text(bx + bw / 2, y2 + 0.13, "close metal\u2013linker junctions; metals fixed", size=6.9, color=CAP)
    c.text(x + pw / 2, 0.30, "Fixed lattice & element types;\nzero property steering.", size=FC, color=CAP, ls=1.25)
    # ---- (c)
    x = xs[2]
    ax = c.fig.add_axes([(x + 0.32) / W, 0.86 / H, (pw - 0.50) / W, (H - 0.86 - 0.36) / H])
    t = np.linspace(0, 1, 100)
    ax.plot(t, t ** 2, color=CORAL, lw=1.8)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["0", "1"])
    ax.set_yticks([])
    ax.set_xlabel("$t$", fontsize=7.5, labelpad=-1)
    ax.set_ylabel("weight", fontsize=7.2, labelpad=2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=6.8, length=2.5, pad=1.5)
    ax.text(0.52, 0.62, "$w(t)\\propto t^2$", fontsize=8.2, color=CORAL, fontweight="bold", ha="right")
    ax.patch.set_alpha(0)
    c.text(x + pw / 2, 0.40, "Bond preservation & steric repulsion\nramp near $t\\rightarrow 1$. Local prior $\\sigma\\leq 0.12$ Å\navoids rigid-body overshoot.\nEMA + cosine LR + early stopping.",
           size=FC - 0.2, color=CAP, ls=1.22)
    save(c.fig, out / "fig_method_shcf", pad_inches=0.03)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--only", nargs="*", default=["ga", "method"])
    a = ap.parse_args()
    S.setup()
    if "ga" in a.only:
        fig_ga(a.out_dir)
    if "method" in a.only:
        fig_method(a.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
