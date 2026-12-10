#!/usr/bin/env python3
"""Merge leave-one-out Ab32 ablation UMA summaries into one markdown/LaTeX table."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROWS = (
    ("no_halo", "w/o Halo"),
    ("parallel_stages", "w/o Sequential Order"),
    ("no_physics", "w/o Physics Losses"),
    ("no_strain_prior", "w/o Strain Prior"),
)


def _med(d: dict | None, key: str) -> str:
    if not d or key not in d or not isinstance(d[key], dict):
        return "—"
    m = d[key].get("median")
    return "—" if m is None else f"{m:.3g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    br = args.bridge_dir
    out = args.out or (br / "ab32_ablation_table.md")
    lines = [
        "# Ab32 leave-one-out ablations (20-epoch, same 20 UMA MOFs)",
        "",
        "| Ablation | F0 median | dE/atom median | bond_retention median | frac converged |",
        "|---|---:|---:|---:|---:|",
    ]
    tex_rows = []
    for key, label in ROWS:
        js = br / f"uma_relax_ab32_abl_{key}" / "ab32_vs_ab31_vs_pre.json"
        if not js.is_file():
            # also accept stage-only ab32 summary
            js = br / f"uma_relax_ab32_abl_{key}" / "summary.json"
        per = {}
        if js.is_file():
            blob = json.loads(js.read_text())
            per = (blob.get("per_stage") or {}).get("ab32") or {}
        f0, de, brt = _med(per, "max_force_initial"), _med(per, "dE_eV_per_atom"), _med(per, "bond_retention")
        fc = per.get("frac_converged")
        fcs = "—" if fc is None else f"{100*fc:.0f}\\%"
        lines.append(f"| {label} | {f0} | {de} | {brt} | {fcs.replace(chr(92), '')} |")
        tex_rows.append(f"{label} & {f0} & {de} & {brt} & {fcs} \\\\")
    lines += ["", "LaTeX:", "", "```latex",
              r"\begin{tabular}{lcccc}", r"\hline",
              r"Ablation & F0 & dE/atom & bond ret. & conv. \\", r"\hline",
              *tex_rows, r"\hline", r"\end{tabular}", "```", ""]
    out.write_text("\n".join(lines))
    tex = out.with_suffix(".tex")
    tex.write_text(
        "% auto-generated\n\\begin{table}[t]\\centering\n\\caption{Ab32 leave-one-out ablations.}\n"
        "\\begin{tabular}{lcccc}\\hline\nAblation & F0 & dE/atom & bond ret. & conv. \\\\\n\\hline\n"
        + "\n".join(tex_rows) + "\n\\hline\n\\end{tabular}\n\\end{table}\n"
    )
    print("wrote", out, "and", tex)


if __name__ == "__main__":
    main()
