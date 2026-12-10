#!/usr/bin/env python3
"""Read-only table of <bridge>/uma_relax/results.jsonl (safe to run while the UMA job is still writing it).

  python show_uma_relax.py --bridge-dir results/assemble_bridge_co2_wc_ms3all_n64
Prints one line per relaxation (stage ref = Ab31+relief CIF, pre = raw PORMake CIF), then per-stage medians and, when
both stages exist for a query, the paired pre-vs-ref comparison.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 3) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    args = ap.parse_args()
    p = args.bridge_dir / "uma_relax" / "results.jsonl"
    if not p.is_file():
        raise SystemExit(f"no results yet: {p}")
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    for r in rows:
        if "max_force_final" not in r:
            print(f"{r.get('stage', '?'):3s} | status={r.get('status')} | {r.get('recipe')}")
            continue
        print(
            f"{r['stage']:3s} | atoms={r['n_atoms']:4d} | {r['status']:9s} | steps={r['steps']:3d} | "
            f"F0={r['max_force_initial']:6.1f} -> F1={r['max_force_final']:5.2f} | dE={r['dE_eV_per_atom']:+6.3f} eV/atom | "
            f"vol x{r['volume_ratio']:.3f} | disp={r['max_disp_A']:.2f} A | bonds kept={r['bond_retention']:.3f} | "
            f"{r['sec']:6.1f}s | {r['recipe']}"
        )
    print()
    for stage in ("ref", "pre"):
        s = [r for r in rows if r.get("stage") == stage and "max_force_final" in r]
        if s:
            print(
                f"{stage}: n={len(s)} converged={sum(r['status'] == 'converged' for r in s)} "
                f"median F0={med([r['max_force_initial'] for r in s])} F1={med([r['max_force_final'] for r in s])} "
                f"dE/atom={med([r['dE_eV_per_atom'] for r in s])} bonds kept={med([r['bond_retention'] for r in s])} "
                f"sec={med([r['sec'] for r in s])}"
            )
    by = {}
    for r in rows:
        if "max_force_final" in r:
            by.setdefault(r["query_id"], {})[r["stage"]] = r
    pairs = [(v["pre"], v["ref"]) for v in by.values() if "pre" in v and "ref" in v]
    if pairs:
        print(f"\npaired pre vs ref (n={len(pairs)} queries): median (ref - pre)")
        for k in ("max_force_initial", "e_initial_eV_per_atom", "e_final_eV_per_atom", "bond_retention", "max_disp_A"):
            print(f"  {k}: {med([b[k] - a[k] for a, b in pairs])}  (ref lower in {sum(b[k] < a[k] for a, b in pairs)}/{len(pairs)})")


if __name__ == "__main__":
    main()
