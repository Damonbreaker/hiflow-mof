#!/usr/bin/env python3
"""UMA comparison on the EXACT same MOFs: pre (raw PORMake) vs ab31 (Ab31 + clash relief) vs ab32_seq_phys.

Selection is ``uma_relax_mofs.collect(bridge, dedup, seed)[:n]`` - identical to the running
``uma_relax_mofs.py --n 20`` job, so the 20 MOFs are the same. UMA settings are identical (uma-s-1p2, task
odac, FIRE on FrechetCellFilter, fmax 0.1, <= 500 steps) because ``relax_one`` is imported unchanged.

Rows for ``pre`` / ``ref`` (= ab31) that the earlier job already wrote to ``<bridge>/uma_relax/results.jsonl``
are REUSED (copied, not recomputed). Only ``ab32`` (and anything missing) is relaxed. Resumable.

  python uma_compare_stages.py --bridge-dir B --ab32-dir B/ab32_seq_phys --checkpoint $UMA_CHECKPOINT --device cpu

Reported per stage (median [IQR]) and paired per MOF: F0 (max force of the START geometry), dE/atom (E_final - E_initial,
more negative = the start was further from a UMA minimum), bond_retention, steps to fmax 0.1, converged fraction.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A30 = HERE.parent / "ablation_30_dual_enc_jepa"
sys.path.insert(0, str(A30.parent / "scripts"))
sys.path.insert(0, str(A30))
import uma_relax_mofs as U  # noqa: E402  (read-only reuse: collect, relax_one, _load_calculator, _safe)

STAGE_LABEL = {
    "pre": "pre (raw PORMake)",
    "ref": "ab31 (+clash relief)",
    "ab32": "ab32_seq_phys",
    "ab32_v2": "ab32_v2",
    "ab32_base": "ab32_base",
}
COLS = ("max_force_initial", "dE_eV_per_atom", "bond_retention", "steps")
OKST = ("converged", "max_steps")


def _load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.is_file() else []


def _q(d: pd.Series) -> str:
    d = pd.to_numeric(d, errors="coerce").dropna()
    if d.empty:
        return "n/a"
    return f"{d.median():.3g} [{d.quantile(.25):.3g}, {d.quantile(.75):.3g}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--ab32-dir", type=Path, default=None, help="default <bridge>/ab32_seq_phys (needs results.json)")
    ap.add_argument(
        "--stage-dir",
        action="append",
        default=[],
        help="STAGE=DIR mapping for extra/override CIF stages, e.g. ab32_v2=/path/to/refine (repeatable)",
    )
    ap.add_argument("--reuse-from", type=Path, default=None, help="default <bridge>/uma_relax/results.jsonl")
    ap.add_argument("--out-dir", type=Path, default=None, help="default <bridge>/uma_relax_ab32")
    ap.add_argument("--n-structures", type=int, default=20)
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stages", default="pre,ref,ab32")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--task", default="odac")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--fmax", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--max-atoms", type=int, default=1500)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--save-cifs", action="store_true")
    ap.add_argument("--dummy-lj-calc", action="store_true", help="PLUMBING TEST ONLY")
    args = ap.parse_args()

    bridge = args.bridge_dir.resolve()
    ab32_dir = (args.ab32_dir or bridge / "ab32_seq_phys").resolve()
    out = (args.out_dir or bridge / "uma_relax_ab32").resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.out_dir = out
    stages = [s for s in args.stages.split(",") if s]

    items = U.collect(bridge, not args.no_dedup, args.seed)[: args.n_structures]

    def _load_refine_map(d: Path) -> dict[str, Path]:
        m: dict[str, Path] = {}
        rj = d / "results.json"
        if not rj.is_file():
            # also accept bare CIF directory keyed by query_id_refined.cif
            for p in d.glob("*_refined.cif"):
                m[p.name.replace("_refined.cif", "")] = p
            return m
        for r in json.loads(rj.read_text()).get("rows", []):
            if "error" not in r and r.get("refined_cif"):
                m[str(r["query_id"])] = d / r["refined_cif"]
        return m

    ab32_rows = _load_refine_map(ab32_dir)
    for it in items:
        if str(it["query_id"]) in ab32_rows:
            it["ab32"] = str(ab32_rows[str(it["query_id"])])

    # optional STAGE=DIR overrides / extras (e.g. ab32_v2, ab32_base)
    for spec in args.stage_dir:
        if "=" not in spec:
            raise SystemExit(f"--stage-dir must be STAGE=DIR, got {spec!r}")
        st, d = spec.split("=", 1)
        st, d = st.strip(), Path(d.strip()).resolve()
        mp = _load_refine_map(d)
        for it in items:
            if str(it["query_id"]) in mp:
                it[st] = str(mp[str(it["query_id"])])

    res_path = out / "results.jsonl"
    rows = _load_jsonl(res_path)
    have = {r["tag"] for r in rows}
    reuse_path = args.reuse_from or bridge / "uma_relax" / "results.jsonl"
    reuse = {r["tag"]: r for r in _load_jsonl(reuse_path) if r.get("status") in OKST}
    tag = lambda it, st: f"{U._safe(it['query_id'])}__{st}"  # noqa: E731

    n_reused = 0
    with open(res_path, "a") as f:
        for it in items:
            for st in stages:
                t = tag(it, st)
                if t in have or t not in reuse or st == "ab32":
                    continue
                r = dict(reuse[t])
                r["reused_from"] = str(reuse_path)
                f.write(json.dumps(r) + "\n")
                rows.append(r)
                have.add(t)
                n_reused += 1
    todo = [(it, st) for it in items for st in stages if tag(it, st) not in have]
    missing_ab32 = [it["query_id"] for it in items if "ab32" in stages and "ab32" not in it]
    print(
        f"[ab32-compare] bridge={bridge.name} structures={len(items)} stages={stages} reused={n_reused} "
        f"todo={len(todo)} ab32_cifs_missing={len(missing_ab32)}",
        flush=True,
    )
    calc = None
    calc_name = "uma-s-1p2/odac"
    ra = SimpleNamespace(
        dummy_lj_calc=args.dummy_lj_calc, task=args.task, fmax=args.fmax, steps=args.steps, max_atoms=args.max_atoms,
        out_dir=out, save_cifs=args.save_cifs, device=args.device, checkpoint=args.checkpoint,
    )
    t0 = time.time()
    stopped = False
    n_new = 0
    with open(res_path, "a") as f:
        for it, st in todo:
            if st not in it:  # e.g. ab32 CIF missing (refine failed) - record, do not silently drop
                r = {"tag": tag(it, st), "status": "missing_input", "query_id": it["query_id"], "stage": st}
            else:
                if args.max_minutes and (time.time() - t0) / 60.0 > args.max_minutes:
                    stopped = True
                    print(f"[ab32-compare] time budget {args.max_minutes} min reached; rerun to resume", flush=True)
                    break
                if calc is None:
                    calc, calc_name = U._load_calculator(ra)
                r = U.relax_one(it[st], calc, ra, tag(it, st))
                r.update(query_id=it["query_id"], recipe=it["recipe"], stage=st)
            f.write(json.dumps(r) + "\n")
            f.flush()
            rows.append(r)
            n_new += 1
            if n_new % 3 == 0 or n_new == len(todo):
                el = time.time() - t0
                print(f"[ab32-compare] {n_new}/{len(todo)} ({el:.0f}s) last={r['status']}", flush=True)

    df = pd.DataFrame(rows)
    df["stage"] = df["tag"].str.rsplit("__", n=1).str[-1]
    df["key"] = df["tag"].str.rsplit("__", n=1).str[0]
    ok = df[df["status"].isin(OKST)]
    done_tags = {r["tag"] for r in rows}
    complete = bool(not stopped and all(tag(it, st) in done_tags for it in items for st in stages))
    summary: dict = {"n_structures": len(items), "stages": stages, "calculator": calc_name, "fmax": args.fmax,
                     "max_steps": args.steps, "ab32_cifs_missing": missing_ab32, "complete": complete}
    per = {}
    for st in stages:
        d = ok[ok["stage"] == st]
        per[st] = {
            "n": int(len(d)),
            "frac_converged": float((d["status"] == "converged").mean()) if len(d) else None,
            **{c: {"median": float(pd.to_numeric(d[c], errors="coerce").median()),
                   "q25": float(pd.to_numeric(d[c], errors="coerce").quantile(.25)),
                   "q75": float(pd.to_numeric(d[c], errors="coerce").quantile(.75))} for c in COLS if len(d)},
        }
    summary["per_stage"] = per

    # paired comparison on MOFs present in both stages
    wide = {st: ok[ok["stage"] == st].set_index("key") for st in stages}
    paired = {}
    pair_list = [("ab32", "ref"), ("ab32", "pre"), ("ref", "pre"), ("ab32_v2", "ab32"), ("ab32_v2", "pre")]
    for a, b in pair_list:
        if a in wide and b in wide:
            j = wide[a].join(wide[b], lsuffix="_a", rsuffix="_b", how="inner")
            if len(j):
                entry = {"n_pairs": int(len(j))}
                for c in COLS:
                    dlt = pd.to_numeric(j[c + "_a"]) - pd.to_numeric(j[c + "_b"])
                    entry[c] = {"median_a_minus_b": float(dlt.median()), "frac_a_lower": float((dlt < 0).mean())}
                paired[f"{a}_minus_{b}"] = entry
    summary["paired"] = paired
    (out / "ab32_vs_ab31_vs_pre.json").write_text(json.dumps(summary, indent=2))

    lines = [
        "# UMA comparison: pre vs ab31 vs ab32_seq_phys (same MOFs)",
        "",
        f"{len(items)} MOFs selected exactly as `uma_relax_mofs.py` (seeded recipe-dedup prefix). UMA `{calc_name}`, FIRE+FrechetCellFilter, fmax {args.fmax}, <= {args.steps} steps.",
        "F0 = max force on the START geometry (lower = closer to a UMA minimum). dE/atom = E_final - E_initial (closer to 0 = start was already near the minimum).",
        "",
        "| stage | n | F0 eV/A median [IQR] | dE/atom eV median [IQR] | bond_retention median [IQR] | steps median [IQR] | frac converged |",
        "|---|---:|---|---|---|---|---:|",
    ]
    for st in stages:
        d = ok[ok["stage"] == st]
        fc = f"{(d['status'] == 'converged').mean():.2f}" if len(d) else "n/a"
        lines.append(
            f"| {STAGE_LABEL.get(st, st)} | {len(d)} | {_q(d['max_force_initial']) if len(d) else 'n/a'} | "
            f"{_q(d['dE_eV_per_atom']) if len(d) else 'n/a'} | {_q(d['bond_retention']) if len(d) else 'n/a'} | "
            f"{_q(d['steps']) if len(d) else 'n/a'} | {fc} |"
        )
    lines += ["", "## Paired (per MOF), a - b", "", "| a - b | n | dF0 median | frac a lower F0 | ddE/atom median | dbond_retention median | dsteps median |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, e in paired.items():
        lines.append(
            f"| {k} | {e['n_pairs']} | {e['max_force_initial']['median_a_minus_b']:+.3g} | {e['max_force_initial']['frac_a_lower']:.2f} | "
            f"{e['dE_eV_per_atom']['median_a_minus_b']:+.3g} | {e['bond_retention']['median_a_minus_b']:+.3g} | {e['steps']['median_a_minus_b']:+.3g} |"
        )
    if missing_ab32:
        lines += ["", f"ab32 CIF missing for {len(missing_ab32)} queries (refine failed or not run): {missing_ab32[:5]}..."]
    lines += ["", "UMA odac is a learned DFT surrogate; this is a geometry-quality check, not a CO2 working-capacity or stability claim.", ""]
    (out / "ab32_vs_ab31_vs_pre.md").write_text("\n".join(lines))
    print("\n".join(lines), flush=True)
    sys.exit(0 if summary["complete"] else 2)


if __name__ == "__main__":
    main()
