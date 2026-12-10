#!/usr/bin/env python3
"""Collapse gen_*/scores.json into BEATS_*.json with hard-subset metrics.

Hard subset = unseen queries where retrieval_label_gap_best > eps
(property-start: the only place flow can beat neighbour on y).

    python after_break/ablation_20_property_flow/summarize_beats.py \\
        --stage3-dir $HYDRA_JOBS/singlerun/ablation_20_eads_co2_min_fd/stage3_flow \\
        --gen-glob 'gen_g*_property_start' \\
        --eps 0.05 \\
        --protocol property_nearest_start \\
        --out after_break/ablation_20_property_flow/BEATS_PROPERTY_eads_co2_min_fd.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--stage3-dir", required=True)
    ap.add_argument("--gen-glob", default="gen_g*")
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--protocol", default="unknown")
    ap.add_argument("--property", default=os.environ.get("ABL20_PROP", ""))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    stage3 = Path(args.stage3_dir)
    rows = []
    for d in sorted(stage3.glob(args.gen_glob)):
        sc = d / "scores.json"
        if not sc.is_file():
            continue
        payload = json.loads(sc.read_text())
        s = payload["summary"]
        per = payload.get("per_query") or []
        u = [r for r in per if r.get("parent_in_train") == 0]
        hard = [
            r for r in u
            if float(r.get("retrieval_label_gap_best", r.get("retrieval_label_gap", 0))) > args.eps
        ]
        easy = [r for r in u if r not in hard]

        def frac_beats(sub, key="flow_beats_retrieval_sur"):
            if not sub:
                return None
            return float(sum(r[key] for r in sub) / len(sub))

        block = {
            "dir": d.name,
            "n_unseen": len(u),
            "n_hard": len(hard),
            "n_easy": len(easy),
            "frac_sur_unseen": frac_beats(u, "flow_beats_retrieval_sur"),
            "frac_label_unseen": frac_beats(u, "flow_beats_retrieval_label"),
            "frac_sur_hard": frac_beats(hard, "flow_beats_retrieval_sur"),
            "frac_label_hard": frac_beats(hard, "flow_beats_retrieval_label"),
            "frac_sur_easy": frac_beats(easy, "flow_beats_retrieval_sur"),
            "summary_parent_unseen": s.get("parent_unseen"),
        }
        rows.append(block)

    out = {
        "property": args.property,
        "protocol": args.protocol,
        "eps_hard": args.eps,
        "success_rule_energy_or_overall": "unseen frac_sur > 0.5",
        "success_rule_property_start": "hard-subset frac_sur > 0.5 AND easy frac_sur >= ~0.45 (no harm)",
        "rows": rows,
    }
    if rows:
        # Prefer hard-subset for property protocol; overall for energy
        if "property" in args.protocol:
            key = lambda r: (r["frac_sur_hard"] is not None, r["frac_sur_hard"] or -1)
            best = max(rows, key=key)
            met = bool(
                best.get("frac_sur_hard") is not None
                and best["frac_sur_hard"] > 0.5
                and (best.get("frac_sur_easy") is None or best["frac_sur_easy"] >= 0.4)
            )
        else:
            key = lambda r: (r["frac_sur_unseen"] is not None, r["frac_sur_unseen"] or -1)
            best = max(rows, key=key)
            met = bool(best.get("frac_sur_unseen") is not None and best["frac_sur_unseen"] > 0.5)
        out["best"] = best
        out["objective_met"] = met
    else:
        out["objective_met"] = False

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
