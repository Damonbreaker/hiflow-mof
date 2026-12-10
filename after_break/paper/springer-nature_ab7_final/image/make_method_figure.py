#!/usr/bin/env python3
"""One-column-wide method diagram for the Springer draft."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).with_name("method_overview.pdf")


def box(ax, x, y, w, h, text, fc="#f7f7f7"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.04",
        linewidth=0.8, edgecolor="#222222", facecolor=fc,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color="#111111")


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>", mutation_scale=8,
        linewidth=0.7, color="#333333",
    ))


def main() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))
    titles = [
        "(a)  Code and property",
        "(b)  Source crystal",
        "(c)  Conditional flow",
    ]
    for ax, title in zip(axes, titles):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.set_title(title, fontsize=8.5, loc="left", pad=2, color="#111111")

    a, b, c = axes
    box(a, 0.08, 0.78, 0.84, 0.16, "crystal  $M=(N,A,F,L)$")
    box(a, 0.08, 0.54, 0.38, 0.16, "node field\n$h_i\\in\\mathbb{R}^{384}$")
    box(a, 0.54, 0.54, 0.38, 0.16, "total energy\n$E$")
    box(a, 0.08, 0.30, 0.38, 0.16, "code\n$z\\in\\mathbb{R}^{384}$")
    box(a, 0.54, 0.30, 0.38, 0.16, "50 Gaussians\n$\\phi(\\tilde e)$")
    box(a, 0.18, 0.06, 0.64, 0.16, "condition   $c=[z\\,\\|\\,\\phi]\\in\\mathbb{R}^{434}$", fc="#eeeeee")
    arrow(a, 0.50, 0.78, 0.27, 0.70)
    arrow(a, 0.50, 0.78, 0.73, 0.70)
    arrow(a, 0.27, 0.54, 0.27, 0.46)
    arrow(a, 0.73, 0.54, 0.73, 0.46)
    arrow(a, 0.27, 0.30, 0.40, 0.22)
    arrow(a, 0.73, 0.30, 0.60, 0.22)

    box(b, 0.12, 0.74, 0.76, 0.16, "query or target energy")
    box(b, 0.12, 0.48, 0.76, 0.18, "training crystal of\nnearest total energy")
    box(b, 0.12, 0.22, 0.76, 0.18, "copy coordinates and $N$\nblend types and lattice")
    box(b, 0.22, 0.02, 0.56, 0.14, "source at $t=0$", fc="#eeeeee")
    arrow(b, 0.50, 0.74, 0.50, 0.66)
    arrow(b, 0.50, 0.48, 0.50, 0.40)
    arrow(b, 0.50, 0.22, 0.50, 0.16)

    box(c, 0.14, 0.74, 0.72, 0.16, "source   $(F_0,L_0,a_0)$")
    box(c, 0.14, 0.46, 0.72, 0.18, "shortest step on the torus\n$F_t=F_0+t\\,\\delta F$")
    box(c, 0.14, 0.18, 0.72, 0.18, "vector field $v_\\theta(t,x_t,c)$")
    box(c, 0.22, 0.01, 0.56, 0.12, "sample at $t=1$", fc="#eeeeee")
    arrow(c, 0.50, 0.74, 0.50, 0.64)
    arrow(c, 0.50, 0.46, 0.50, 0.36)
    arrow(c, 0.50, 0.18, 0.50, 0.13)

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT, bbox_inches="tight")
    print(OUT)


if __name__ == "__main__":
    main()
