"""Shared ICML visual language for every paper figure (single source of truth).

* clean sans-serif (Liberation Sans = Arial metrics; DejaVu Sans fallback), 7-9 pt at the *final printed size*
  (figures are drawn at their exact column / text width: 3.25 in / 6.75 in);
* top/right spines hidden, 0.8 pt axes;
* palette: Navy = HiFlow-MOF/SHCF, Teal = HardFlow/secondary, Slate = PORMake/ARC-MOF, Coral = baselines/failure arms;
* never a ``fig.suptitle`` (the LaTeX caption names the figure); ``save`` uses ``bbox_inches='tight', pad_inches=0.05``.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402

NAVY = "#1B365D"
TEAL = "#00798C"
SLATE = "#7D8A99"
CORAL = "#C85A32"
# tints (same hue family, lighter) for secondary bars / backgrounds
NAVY_L = "#8FA2BE"
TEAL_L = "#8CC4CD"
SLATE_L = "#C3CAD3"
CORAL_L = "#E9B9A4"
CORAL_XL = "#F4DCCF"
INK = "#1E2733"
GRID = "#E4E8EE"
PANEL = "#F6F8FB"
EDGE = "#C9D1DC"

COL_W = 3.25  # ICML column width (in)
TXT_W = 6.75  # ICML text width (in)

FS_TITLE = 8.5
FS_LABEL = 8.0
FS_TICK = 7.5
FS_NOTE = 7.0


def _pick_font() -> str:
    have = {f.name for f in fm.fontManager.ttflist}
    for name in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"):
        if name in have:
            return name
    return "DejaVu Sans"


FONT = _pick_font()


def setup() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [FONT, "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.default": "it",
        "font.size": FS_TICK,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "bold",
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_TICK,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "legend.frameon": False,
    })


def style_axes(ax, grid: str | None = None) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.8)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)


def panel_title(ax, text: str, pad: float = 4.0) -> None:
    ax.set_title(text, loc="left", fontsize=FS_TITLE, fontweight="bold", pad=pad)


def save(fig, stem: Path, pad_inches: float = 0.05) -> None:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"[wrote] {stem.with_suffix('.pdf')}", flush=True)
