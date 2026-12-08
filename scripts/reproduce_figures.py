#!/usr/bin/env python3
"""Reproduce manuscript summary figures from ``results/`` tables and showcase CIFs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hiflow_mof.artifacts.viz_crystal import render_grid_figure  # noqa: E402


COL_KEYS = ["pre", "ab31", "ab32_v2", "final"]
COL_TITLES = [
    "As-Assembled (PORMake)",
    "Uncoupled Chunk Flow",
    "SHCF (Rigid-Noise Prior)",
    "SHCF (Ours)",
]


def _topo_from_pre(cif: Path) -> str:
    import re
    m = re.search(r"#\s*Topology\s+([A-Za-z0-9_\-]+)", cif.read_text(errors="ignore")[:1200])
    return m.group(1) if m else "net"


def make_ablation(out: Path, cif_dir: Path) -> None:
    cases = [
        ("DB0-m3_o20_o25_f0_nbo.sym.137_repeat", 0.126, "28.9", "6.6"),
        ("DB0-m29_o99_o45_f0_pts.sym.140_repeat", 0.532, "6.3", "3.7"),
        ("DB0-m3_o8_o28_f0_pcu.sym.106_repeat", 0.269, "4.6", "3.9"),
        ("DB0-m2_o1_o23_f0_nbo.sym.92_repeat", 0.192, "3.4", "2.2"),
    ]
    man_path = ROOT / "results" / "showcase_manifest.json"
    blob = json.loads(man_path.read_text()) if man_path.is_file() else {}
    rows = []
    for i, (qid, ystar, f0p, f0f) in enumerate(cases, start=1):
        panels = {k: str(cif_dir / f"{qid}_{k}.cif") for k in COL_KEYS if (cif_dir / f"{qid}_{k}.cif").is_file()}
        if "pre" not in panels or "final" not in panels:
            print(f"skip {qid}: missing CIFs", flush=True)
            continue
        item = next((it for it in blob.get("items", []) if it.get("query_id") == qid), None)
        topo = (item or {}).get("gen_topology") or _topo_from_pre(Path(panels["pre"]))
        notes = {}
        if item and item.get("uma_notes"):
            notes = {k: (item["uma_notes"].get(k, "") or "").split("\n")[0] for k in COL_KEYS}
        rows.append({
            "caption": f"MOF-{i} ({topo} net)  |  $y^*={ystar:.2f}$ mmol/g  |  $F_0$: {f0p} → {f0f} eV/Å",
            "panels": panels,
            "panel_notes": notes,
        })
    out.mkdir(parents=True, exist_ok=True)
    render_grid_figure(
        rows,
        out / "fig4_ablation_structures.png",
        out / "fig4_ablation_structures.pdf",
        dpi=300,
        col_keys=COL_KEYS,
        col_titles=COL_TITLES,
    )
    print(f"wrote {out / 'fig4_ablation_structures.pdf'}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--which", choices=["ablation", "all"], default="ablation")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "figures")
    ap.add_argument("--cif-dir", type=Path, default=ROOT / "results" / "showcase_cifs")
    args = ap.parse_args(argv)
    if args.which in ("ablation", "all"):
        make_ablation(args.out_dir, args.cif_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
