#!/usr/bin/env python3
"""Markdown table: every evaluated ablation next to retrieval-only and Ablation 7 (flow).

    python after_break/ablation_compare/make_table.py --numbers ablation_numbers.json --out ablation_table.md

Columns are the same numbers as the paper table: UMA single-point |dE| (all candidates,
closest-energy top-1, best of 5, seen/unseen parent), SMACT structure/composition validity,
and the paired difference of the top-1 error to Ablation 7 (negative = better than Ablation 7)
with its 95% bootstrap CI. A row is marked ``(better)`` / ``(worse)`` only when the CI excludes 0.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import BY_ID  # noqa: E402


def g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def f(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def label(name: str) -> str:
    if name == "retrieval":
        return "Retrieval only (no flow)"
    if name == "flow":
        return "Ablation 7 (reference)"
    if name.startswith("abl_") and name[4:] in BY_ID:
        return BY_ID[name[4:]]["name"]
    return name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--numbers", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    nums = json.loads(Path(args.numbers).read_text())
    V = nums["variants"]
    order = [n for n in ("retrieval", "flow") if n in V]
    order += sorted(n for n in V if n.startswith("abl_"))
    order += sorted(n for n in V if n not in order)  # ab7 inference variants (steps, blend, shuffle)
    rows = ["| variant | queries | UMA all | UMA top-1 [95% CI] | best of 5 | seen | unseen | struct valid | comp valid | top-1 minus Ab7 [95% CI] |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---|"]
    for n in order:
        v = V[n]
        top = v.get("uma_top1_abs", {})
        ci = top.get("ci95")
        pr = v.get("paired_vs_flow_top1")
        if n == "flow":
            pd_txt = "reference"
        elif pr:
            lo, hi = pr["ci95"]
            tag = " (better)" if hi < 0 else " (worse)" if lo > 0 else ""
            pd_txt = f"{pr['mean_diff']:+.2f} [{lo:+.2f}, {hi:+.2f}]{tag}"
        else:
            pd_txt = "-"
        ge = g(v, "geneval_all", "smact") or {}
        rows.append(
            f"| {label(n)} | {v.get('n_queries', '-')} | {f(g(v, 'uma_all_abs', 'mean'))} | "
            f"{f(top.get('mean'))}" + (f" [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else "") +
            f" | {f(g(v, 'uma_best5_abs', 'mean'))} | {f(g(v, 'top1_seen_parent', 'mean'))} | "
            f"{f(g(v, 'top1_unseen_parent', 'mean'))} | {f(ge.get('struct_valid'), 3)} | {f(ge.get('comp_valid'), 3)} | {pd_txt} |"
        )
    text = "\n".join(rows) + "\n\nUMA columns: mean |E_UMA - query energy| in eV, unrelaxed single point; top-1 = candidate " \
        "with the closest neighbour energy to the query (no true structure used); best of 5 is an upper bound.\n"
    Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
