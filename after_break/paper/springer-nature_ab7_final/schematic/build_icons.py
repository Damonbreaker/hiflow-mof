#!/usr/bin/env python3
"""Download Phosphor Icons (MIT, duotone weight) as SVG and convert to vector PDF.

Source: https://github.com/phosphor-icons/core  (npm: @phosphor-icons/core@2.1.1)
All icons are fetched as published SVG vectors (no rasterisation, nothing generated).
Each SVG uses `currentColor`; we substitute one palette colour per pipeline stage and
write a vector PDF with cairosvg so LaTeX can `\\includegraphics` it losslessly.

    python build_icons.py          # needs: pip install cairosvg
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cairosvg

VERSION = "2.1.1"
BASE = f"https://cdn.jsdelivr.net/npm/@phosphor-icons/core@{VERSION}"
HERE = Path(__file__).resolve().parent
SVG_DIR = HERE / "icons" / "svg"
PDF_DIR = HERE / "icons" / "pdf"

# Stage palette (hex, no '#') -- same values as the TikZ colours in pipeline_schematic.tex
NAVY, TEAL, AMBER, PLUM, GREEN, SLATE = "1F3B63", "137A7F", "C9731C", "7B3F8C", "3C8D40", "4A5568"

# icon name -> colour
ICONS = {
    # (a) query + retrieval
    "lightning": NAVY,
    "database": NAVY,
    "magnifying-glass": NAVY,
    # (b) latent structural prior
    "share-network": TEAL,
    "arrows-in": TEAL,
    "sliders-horizontal": TEAL,
    "waveform": TEAL,
    "flask": TEAL,
    "cube": TEAL,
    "tree-structure": TEAL,
    "snowflake": TEAL,
    # (c) source construction
    "arrows-merge": AMBER,
    "lock-simple": AMBER,
    # (d) conditional flow matching
    "flow-arrow": PLUM,
    "cpu": PLUM,
    "fire": PLUM,
    "repeat": PLUM,
    "path": PLUM,
    # (e) output + evaluation
    "atom": GREEN,
    "arrows-clockwise": GREEN,
    "seal-check": GREEN,
    "chart-line": GREEN,
    "target": GREEN,
}


# Colour variants used by the second schematic: file is icons/pdf/<name>_<colour>.pdf
VARIANTS = [
    ("share-network", "navy", NAVY), ("scales", "navy", NAVY), ("arrows-out-simple", "navy", NAVY),
    ("cpu", "amber", AMBER), ("target", "amber", AMBER), ("repeat", "amber", AMBER),
    ("shield-check", "amber", AMBER), ("trend-down", "amber", AMBER), ("lightning", "amber", AMBER),
    ("trend-up", "teal", TEAL),
    ("arrows-merge", "plum", PLUM), ("lock-simple", "plum", PLUM), ("share-network", "plum", PLUM),
    ("cpu", "green", GREEN), ("sort-ascending", "green", GREEN), ("trophy", "green", GREEN),
]


def fetch(name: str) -> str:
    url = f"{BASE}/assets/duotone/{name}-duotone.svg"
    with urllib.request.urlopen(url, timeout=30) as resp:
        return resp.read().decode("utf-8")


def main() -> None:
    SVG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for name, colour in ICONS.items():
        raw_path = SVG_DIR / f"{name}-duotone.svg"
        if not raw_path.exists():
            raw_path.write_text(fetch(name), encoding="utf-8")
        svg = raw_path.read_text(encoding="utf-8")
        assert "currentColor" in svg, name
        coloured = svg.replace("currentColor", f"#{colour}")
        (SVG_DIR / f"{name}-duotone-coloured.svg").write_text(coloured, encoding="utf-8")
        cairosvg.svg2pdf(bytestring=coloured.encode("utf-8"), write_to=str(PDF_DIR / f"{name}.pdf"))
        print(f"ok  {name:20s} #{colour}")
    for name, cname, colour in VARIANTS:
        raw_path = SVG_DIR / f"{name}-duotone.svg"
        if not raw_path.exists():
            raw_path.write_text(fetch(name), encoding="utf-8")
        coloured = raw_path.read_text(encoding="utf-8").replace("currentColor", f"#{colour}")
        cairosvg.svg2pdf(bytestring=coloured.encode("utf-8"), write_to=str(PDF_DIR / f"{name}_{cname}.pdf"))
        print(f"ok  {name}_{cname}")
    print(f"{len(ICONS)} + {len(VARIANTS)} icons -> {PDF_DIR}")


if __name__ == "__main__":
    main()
