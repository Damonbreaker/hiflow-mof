#!/usr/bin/env python3
"""Patch sn-article.tex with measured numbers.

Reads ``paper_numbers.json`` (from ``paper_summarize_ab7.py``) and the baseline
GenEval JSON, then rewrites the blocks between ``% BEGIN AUTO:<name>`` and
``% END AUTO:<name>`` in the single .tex file. Anything without a measured value is
left as a red ``\\pending{...}`` so the PDF shows what is still open. Run without
``--numbers`` to (re)initialise every macro as pending.

    python fill_paper_tables.py --tex sn-article.tex --numbers paper_numbers.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

PEND = r"\pending{TBD}"


def f(x, nd=3):
    if x is None or x != x:
        return PEND
    from decimal import ROUND_HALF_UP, Decimal

    return str(Decimal(str(x)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def get(d, *path):
    for p in path:
        if d is None:
            return None
        d = d.get(p) if isinstance(d, dict) else None
    return d


def macros(nums: dict | None) -> dict[str, str]:
    V = (nums or {}).get("variants", {})
    out: dict[str, str] = {}

    def put(name, val, nd=3):
        out[name] = f(val, nd)

    for tag, key in (("F", "flow"), ("R", "retrieval"), ("S", "shuffle")):
        v = V.get(key)
        g = get(v, "geneval_all", "smact") or {}
        put(f"{tag}struct", g.get("struct_valid"))
        put(f"{tag}comp", g.get("comp_valid"))
        put(f"{tag}valid", g.get("valid"))
        put(f"{tag}maeAll", get(v, "uma_all_abs", "mean"), 2)
        put(f"{tag}maeTop", get(v, "uma_top1_abs", "mean"), 2)
        put(f"{tag}medTop", get(v, "uma_top1_abs", "median"), 2)
        put(f"{tag}maeBest", get(v, "uma_best5_abs", "mean"), 2)
        put(f"{tag}maeTopPA", get(v, "uma_top1_abs_per_atom", "mean"), 4)
        put(f"{tag}medSignedTop", get(v, "uma_top1_signed_median"), 2)
        put(f"{tag}moved", get(v, "uma_vs_neighbor_energy_abs", "median"), 2)
        put(f"{tag}seen", get(v, "top1_seen_parent", "mean"), 2)
        put(f"{tag}unseen", get(v, "top1_unseen_parent", "mean"), 2)
    ci = get(V.get("flow"), "uma_top1_abs", "ci95") or [None, None]
    put("FmaeTopLo", ci[0], 2)
    put("FmaeTopHi", ci[1], 2)
    pr = get(V.get("flow"), "paired_vs_retrieval_top1") or {}
    put("pairDiff", pr.get("mean_diff"), 2)
    put("pairLo", (pr.get("ci95") or [None, None])[0], 2)
    put("pairHi", (pr.get("ci95") or [None, None])[1], 2)
    put("pairBetter", pr.get("frac_better"), 2)
    for tag, key in (("F", "flow"), ("R", "retrieval")):
        v = V.get(key)
        put(f"{tag}maeRel", get(v, "uma_relaxed_top1_abs", "mean"), 2)
        put(f"{tag}medRel", get(v, "uma_relaxed_top1_abs", "median"), 2)
    rr = get(V.get("flow"), "paired_vs_retrieval_relaxed") or {}
    put("pairRelDiff", rr.get("mean_diff"), 2)
    put("pairRelLo", (rr.get("ci95") or [None, None])[0], 2)
    put("pairRelHi", (rr.get("ci95") or [None, None])[1], 2)
    put("pairRelBetter", rr.get("frac_better"), 2)
    real = get(nums, "reference_real", "geneval_all", "smact") or {}
    put("realComp", real.get("comp_valid"))
    put("realStruct", real.get("struct_valid"))
    put("realValid", real.get("valid"))
    put("realWdens", real.get("wdist_density"))
    nq = get(V.get("flow"), "n_queries")
    out["nQueries"] = str(nq) if nq else PEND
    out["nCrystals"] = f"{get(V.get('flow'), 'n_crystals'):,}".replace(",", "{,}") if get(V.get("flow"), "n_crystals") else PEND
    out["nSeen"] = str(get(V.get("flow"), "top1_seen_parent", "n") or PEND)
    out["nUnseen"] = str(get(V.get("flow"), "top1_unseen_parent", "n") or PEND)
    return out


def macro_block(m: dict[str, str]) -> str:
    return "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items())


def _bold(vals, best_high):
    nums = [(i, v) for i, v in enumerate(vals) if isinstance(v, float)]
    if len(nums) < len(vals):
        return set()  # only mark a best value once every row is measured
    target = max(v for _, v in nums) if best_high else min(v for _, v in nums)
    return {i for i, v in nums if abs(v - target) < 1e-12}


def gen_table(nums, base) -> str:
    V = (nums or {}).get("variants", {})
    rows = [
        ("Retrieval only (no flow)", get(V.get("retrieval"), "geneval_all", "smact"), f"{get(V.get('retrieval'), 'n_crystals') or ''}"),
        ("\\method{} (ours)", get(V.get("flow"), "geneval_all", "smact"), f"{get(V.get('flow'), 'n_crystals') or ''}"),
        ("CDVAE", base.get("CDVAE_1k"), "1{,}000"),
        ("CrystalFlow DNG", base.get("CrystalFlow_DNG_10k"), "10{,}000"),
    ]
    cols = [("comp_valid", True), ("struct_valid", True), ("valid", True),
            ("wdist_density", False), ("wdist_num_elems", False)]
    data = [[(r[1] or {}).get(c) for c, _ in cols] for r in rows]
    bold = [_bold([d[j] for d in data], cols[j][1]) for j in range(len(cols))]
    lines = []
    for i, (name, g, n) in enumerate(rows):
        cells = []
        for j, v in enumerate(data[i]):
            s = f(v)
            if i in bold[j] and isinstance(v, float):
                s = f"\\textbf{{{s}}}"
            cells.append(s)
        cr, cp = (g or {}).get("cov_recall"), (g or {}).get("cov_precision")
        cov = f"{f(cr)} / {f(cp)}"
        n = n if n and n != "None" else PEND
        if n.isdigit():
            n = f"{int(n):,}".replace(",", "{,}")
        lines.append(f"{name} & {n} & " + " & ".join(cells) + f" & {cov} \\\\")
    real = get(nums, "reference_real", "geneval_all", "smact")
    n_real = get(nums, "reference_real", "n_crystals")
    cells = [f(real.get(c)) if real else PEND for c, _ in cols]
    cov = f"{f(real.get('cov_recall'))} / {f(real.get('cov_precision'))}" if real else f"{PEND} / {PEND}"
    n_s = f"{int(n_real):,}".replace(",", "{,}") if n_real else PEND
    lines.append("\\midrule")
    lines.append(f"Real test crystals & {n_s} & " + " & ".join(cells) + f" & {cov} \\\\")
    return "\n".join(lines)


VARIANT_ROWS = [
    ("retrieval", "Retrieval only"),
    ("flow", "\\method{} (default)"),
    ("steps20", "\\quad 20 steps"),
    ("steps5", "\\quad 5 steps"),
    ("w0", "\\quad $w=0$"),
    ("w03", "\\quad $w=0.3$"),
    ("w10", "\\quad $w=1$"),
    ("shuffle", "\\quad shuffled energy"),
]


def inf_table(nums) -> str:
    V = (nums or {}).get("variants", {})
    lines = []
    for key, label in VARIANT_ROWS:
        v = V.get(key)
        g = get(v, "geneval_all", "smact") or {}
        ci = get(v, "uma_top1_abs", "ci95") or [None, None]
        top = get(v, "uma_top1_abs", "mean")
        top_s = f(top, 2) if top is not None else PEND
        if top is not None:
            top_s += f" [{f(ci[0], 2)}, {f(ci[1], 2)}]"
        if key in ("retrieval", "flow"):
            rm = get(v, "uma_relaxed_top1_abs", "mean")
            rci = get(v, "uma_relaxed_top1_abs", "ci95") or [None, None]
            rel_s = PEND if rm is None else f"{f(rm, 2)} [{f(rci[0], 2)}, {f(rci[1], 2)}]"
        else:
            rel_s = "--"
        lines.append(
            f"{label} & {f(g.get('struct_valid'))} & {f(g.get('valid'))} & "
            f"{f(get(v, 'uma_all_abs', 'mean'), 2)} & {top_s} & "
            f"{f(get(v, 'uma_best5_abs', 'mean'), 2)} & {rel_s} \\\\"
        )
    return "\n".join(lines)


def strat_table(nums) -> str:
    V = (nums or {}).get("variants", {})
    lines = []
    for key, label in (("retrieval", "Retrieval only"), ("flow", "\\method{}")):
        v = V.get(key)
        sn, un = get(v, "top1_seen_parent", "n"), get(v, "top1_unseen_parent", "n")
        lines.append(
            f"{label} & {sn if sn is not None else PEND} & {f(get(v, 'top1_seen_parent', 'mean'), 2)} & "
            f"{un if un is not None else PEND} & {f(get(v, 'top1_unseen_parent', 'mean'), 2)} \\\\"
        )
    return "\n".join(lines)


def method_rows(nums, base):
    V = (nums or {}).get("variants", {})
    return [
        ("Retrieval only", get(V.get("retrieval"), "geneval_all", "smact"), "#8d99ae"),
        ("RetFlow (ours)", get(V.get("flow"), "geneval_all", "smact"), "#1d4e89"),
        ("CDVAE", base.get("CDVAE_1k"), "#a3b1c2"),
        ("CrystalFlow DNG", base.get("CrystalFlow_DNG_10k"), "#c47a38"),
    ]


def make_figures(nums, base, outdir: Path) -> None:
    """Bar charts for Fig. 2/3, redrawn from the same numbers as Table 2."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in method_rows(nums, base) if r[1]]
    plt.rcParams.update({"font.size": 8})
    for fname, keys, labels, ylab, size in (
        ("geneval_bars", ["struct_valid", "comp_valid", "valid", "cov_recall", "cov_precision"],
         ["Struct.", "Comp.", "Both", "Cov. R", "Cov. P"], "Rate", (6.2, 2.8)),
        ("geneval_wdist", ["wdist_density", "wdist_num_elems"],
         ["$W_1$ density", "$W_1$ elements"], "Wasserstein distance", (3.6, 2.8)),
    ):
        fig, ax = plt.subplots(figsize=size)
        width = 0.8 / max(len(rows), 1)
        for i, (name, g, col) in enumerate(rows):
            xs = [j + (i - (len(rows) - 1) / 2) * width for j in range(len(keys))]
            vals = [g.get(k, float("nan")) for k in keys]
            ax.bar(xs, vals, width=width * 0.95, label=name, color=col)
            for x, v in zip(xs, vals):
                if v == v:
                    ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.5)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylab)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=6.5, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.22))
        fig.tight_layout()
        fig.savefig(outdir / f"{fname}.pdf", bbox_inches="tight")
        fig.savefig(outdir / f"{fname}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def patch(text: str, name: str, body: str) -> str:
    pat = re.compile(rf"(% BEGIN AUTO:{name}\n)(.*?)(\n?% END AUTO:{name})", re.S)
    if not pat.search(text):
        raise SystemExit(f"missing markers for AUTO:{name}")
    return pat.sub(lambda m: m.group(1) + body + "\n" + m.group(3).lstrip("\n"), text, count=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tex", default="sn-article.tex")
    ap.add_argument("--numbers", default="")
    ap.add_argument("--baselines", default="image/geneval_table_odac.json")
    args = ap.parse_args()
    nums = json.loads(Path(args.numbers).read_text()) if args.numbers else None
    base = json.loads(Path(args.baselines).read_text())
    tex = Path(args.tex)
    s = tex.read_text()
    s = patch(s, "macros", macro_block(macros(nums)))
    s = patch(s, "tab_gen", gen_table(nums, base))
    s = patch(s, "tab_inf", inf_table(nums))
    s = patch(s, "tab_strat", strat_table(nums))
    tex.write_text(s)
    make_figures(nums, base, Path(args.baselines).parent)
    print(f"patched {tex}" + (" with measured numbers" if nums else " (all pending)"))


if __name__ == "__main__":
    main()
