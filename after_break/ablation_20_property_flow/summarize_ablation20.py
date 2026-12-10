"""One table for the paper: retrieval-only vs flow at each guidance scale.

    python after_break/ablation_20_property_flow/summarize_ablation20.py \\
        --stage3-dir $HYDRA_JOBS/singlerun/ablation_20_co2_up_20k/stage3_flow \\
        --out after_break/ablation_20_property_flow/results_co2_up_20k.md

Reads every ``gen_g*/scores.json`` (score_generated.py) and, when present,
``gen_g*/eval_metrics_ignore_smact.json`` (compute_gen_metrics.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _g(d: dict, *path, default=float("nan")):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d if d is not None else default


def _frac(block: dict, key: str) -> float:
    if key in block and isinstance(block[key], (int, float)):
        return float(block[key])
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage3-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dirs = sorted(Path(args.stage3_dir).glob("gen_g*"), key=lambda p: float(p.name[5:].split("_")[0]))
    rows, retr = [], None
    for d in dirs:
        sc = d / "scores.json"
        if not sc.is_file():
            continue
        summary = json.loads(sc.read_text())["summary"]
        gamma = d.name[5:]
        metrics = {}
        for name in ("eval_metrics_ignore_smact.json", "eval_metrics.json"):
            if (d / name).is_file():
                metrics = json.loads((d / name).read_text())
                break
        rows.append((gamma, summary, metrics))
        if retr is None:
            retr = summary
    lines = []
    lines.append(
        "| method | gamma | queries | sur.err best-k | retr.sur best-k | "
        "frac beat neigh (sur / label) unseen | Δsur (retr−flow) | flow shift | struct/valid |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    if retr is not None:
        a = retr["all"]
        lines.append(
            f"| retrieval only (label gap) | - | {a['n_queries']} | "
            f"- | {_g(a,'retrieval_label_gap','mean'):.3f} | 0 / 0 | 0 | 0 | n/a |"
        )
        lines.append(
            f"| retrieval only (surrogate) | - | {a['n_queries']} | "
            f"{_g(a,'retrieval_sur_err_selected','mean'):.3f} | "
            f"{_g(a,'retrieval_sur_err_selected','mean'):.3f} | 0 / 0 | 0 | 0 | n/a |"
        )
    for gamma, s, m in rows:
        a = s["all"]
        u = s.get("parent_unseen", {})
        valid = "n/a"
        if m:
            valid = f"{_g(m, 'struct_valid'):.3f}/{_g(m, 'valid'):.3f}"
        beat_s = _frac(u, "frac_flow_beats_retrieval_sur")
        beat_l = _frac(u, "frac_flow_beats_retrieval_label")
        if beat_s != beat_s:  # NaN
            beat_s = _frac(a, "frac_flow_beats_retrieval_sur")
            beat_l = _frac(a, "frac_flow_beats_retrieval_label")
        beat = f"{beat_s:.2f} / {beat_l:.2f}"
        lines.append(
            f"| retrieval + flow | {gamma} | {a['n_queries']} | "
            f"{_g(a,'flow_sur_err_selected','mean'):.3f} | {_g(a,'retrieval_sur_err_selected','mean'):.3f} | "
            f"{beat} | {_g(a,'delta_sur_selected','mean'):.3f} | "
            f"{_g(a,'flow_shift_frac','mean'):.3f} | {valid} |"
        )
    lines.append("")
    lines.append(
        "Success: on **unseen parents**, `frac beat neigh (sur)` should be clearly above 0.5 "
        "(and ideally label-gap too). Otherwise the run is still retrieval."
    )
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
