#!/usr/bin/env python3
"""Rank sweep results.

    # inference sweep (output of infer_sweep.pbs): which setting gives the lowest UMA error?
    python after_break/ablation_sweep/rank_sweep.py infer --numbers sweep_numbers.json [--out sweep_ranking.md]

    # training sweeps: validation loss at equal epoch against the reference run
    python after_break/ablation_sweep/rank_sweep.py train --jobs-root $HYDRA_JOBS/singlerun [--out train_ranking.md]

Selection rule for ``infer`` (used on the VAL split only): a variant is chosen over the
reference ``flow`` only if the 95% bootstrap interval of the paired top-1 UMA error
difference lies entirely below 0 AND composition / structure validity do not drop by more
than ``--max-valid-drop`` (default 0.02). Otherwise the reference stays. With ~25 variants
the best one is optimistically biased, so a chosen setting must be re-run once on the test
split (``SPLIT=test VARIANTS="flow <chosen>"``) before it is reported.

For ``train``, runs whose knob changes the flow's START (blend weight, k) are listed without
a loss delta: their validation loss is not comparable. Judge them with
``MODEL=sweep:<family>_<name> bash .../submit.sh infer``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_compare"))
from grid import REFERENCE, TRAIN  # noqa: E402


def _g(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _f(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


# ------------------------------------------------------------------------------ infer
def rank_infer(numbers: Path, max_drop: float) -> str:
    nums = json.loads(numbers.read_text())
    V = nums["variants"]
    ref = V.get("flow")
    if ref is None:
        raise SystemExit("no 'flow' variant in the numbers file (reference missing)")
    ref_ge = _g(ref, "geneval_all", "smact") or {}
    rows, cands = [], []
    for name, v in V.items():
        top = v.get("uma_top1_abs", {})
        ge = _g(v, "geneval_all", "smact") or {}
        pr = v.get("paired_vs_flow_top1")
        dv = [(ge.get(k), ref_ge.get(k)) for k in ("comp_valid", "struct_valid")]
        ok_valid = all(a is None or b is None or a >= b - max_drop for a, b in dv)
        sig = bool(pr and pr["ci95"][1] < 0)
        if name not in ("flow", "retrieval") and sig and ok_valid:
            cands.append((top.get("mean", float("inf")), name))
        rows.append((top.get("mean", float("inf")), name, v, ge, pr, ok_valid, sig))
    rows.sort(key=lambda r: r[0])
    out = ["| variant | top-1 UMA |dE| eV | vs Ab7 [95% CI] | comp valid | struct valid | validity ok | clearly better |",
           "|---|---:|---|---:|---:|---|---|---|"]
    for mean, name, v, ge, pr, ok_valid, sig in rows:
        if name == "flow":
            d = "reference"
        elif pr:
            d = f"{pr['mean_diff']:+.2f} [{pr['ci95'][0]:+.2f}, {pr['ci95'][1]:+.2f}]"
        else:
            d = "-"
        out.append(f"| {name} | {_f(mean, 2)} | {d} | {_f(ge.get('comp_valid'))} | {_f(ge.get('struct_valid'))} | "
                   f"{'yes' if ok_valid else 'NO'} | {'yes' if sig else ''} |")
    choice = min(cands)[1] if cands else "flow"
    out.append("")
    if choice == "flow":
        out.append("**Selection: keep the reference (no variant is clearly better with validity intact).**")
    else:
        out.append(f"**Selection: `{choice}`**. Confirm once on test: "
                   f"`SPLIT=test VARIANTS=\"flow {choice}\" bash after_break/ablation_sweep/pragya/submit.sh infer`")
    out.append("Rank is by mean top-1 UMA error on this split; 'clearly better' needs the paired CI below 0. "
               "Tuning on ~25 variants is optimistic: report only the test-split number.")
    return "\n".join(out)


# ------------------------------------------------------------------------------ train
def _curve(run: Path, key: str) -> dict[int, float]:
    from status_all import find_metrics, read_metrics  # noqa: WPS433
    m = find_metrics(run)
    ep = read_metrics(m) if m else {}
    return {e: d[key] for e, d in ep.items() if key in d}


def _best_upto(curve: dict[int, float], e: int):
    vals = [v for k, v in curve.items() if k <= e]
    return min(vals) if vals else None


def rank_train(jobs_root: Path, tag: str) -> str:
    out = ["| family | name | epochs | best val | best ep | ref best at same ep | delta | comparable | knob |",
           "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for fam, grid in TRAIN.items():
        rtag, rleaf, rkey = REFERENCE[fam]
        ref = _curve(jobs_root / rtag / rleaf, rkey)
        if not ref:
            out.append(f"| {fam} | (reference {rtag}/{rleaf} has no {rkey}) | | | | | | | |")
        for name, cfg in grid.items():
            run = jobs_root / tag / f"{fam}_{name}"
            if not run.is_dir():
                continue
            cur = _curve(run, rkey)
            if not cur:
                out.append(f"| {fam} | {name} | 0 | - | - | - | - | - | {cfg['note']} |")
                continue
            last = max(cur)
            be = min(cur, key=cur.get)
            rb = _best_upto(ref, last)
            delta = None if (rb is None or not cfg["comparable"]) else cur[be] - rb
            out.append(
                f"| {fam} | {name} | {last + 1} | {cur[be]:.4f} | {be} | {_f(rb, 4)} | "
                f"{'n/a (judge by generation)' if not cfg['comparable'] else _f(delta, 4)} | "
                f"{'yes' if cfg['comparable'] else 'no'} | {cfg['note']} |")
    out += ["", "delta = best validation flow loss of the sweep run minus the best of the reference run up to the "
            "same epoch (negative = lower loss). A lower loss is a hint, not a result: confirm with "
            "`MODEL=sweep:<family>_<name> ... submit.sh infer` on the val split."]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("infer")
    a.add_argument("--numbers", required=True)
    a.add_argument("--out", default="")
    a.add_argument("--max-valid-drop", type=float, default=0.02)
    b = sub.add_parser("train")
    b.add_argument("--jobs-root", required=True)
    b.add_argument("--tag", default="ab7_sweep")
    b.add_argument("--out", default="")
    args = ap.parse_args()
    text = (rank_infer(Path(args.numbers), args.max_valid_drop) if args.cmd == "infer"
            else rank_train(Path(args.jobs_root), args.tag))
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
