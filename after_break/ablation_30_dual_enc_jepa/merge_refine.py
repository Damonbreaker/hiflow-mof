#!/usr/bin/env python3
"""Build <bridge>/ab31_refine/ (the table eval_e2e_cifs.py reads) from a de novo-only Ab31 refine run.

Ab31 is run ONLY on de novo PORMake structures (``assemble_and_refine.py --refine-only-denovo`` ->
``<bridge>/ab31_refine_denovo``). Template structures are verbatim, already-relaxed ARC train CIFs; running a
noise_scale=0.3 flow on them only perturbs equilibrium crystals, so they are handled by ``--template-policy``:

  reuse-old     (needs --old-bridge-dir) rows whose template CIF is unchanged reuse the refined CIF of a
                finished earlier Ab31 run on the identical template (GPU-free recovery path; same ckpt).
  passthrough   the assembled template CIF is the final structure, copied unchanged as ``*_refined.cif`` and
                tagged ``refine_source = template_unrefined`` / ``refined_cif_source = template_unrefined``.
                Never counted as a refinement success; eval_e2e_cifs.py reports refine_effect on
                refined rows only next to the all-rows number.

Every row records ``refined_cif_source``: which file is the final structure that gets scored:
  clash_relieved       Ab31 output after soft-sphere clash relief (``*_refined.cif``; raw kept in ``*_refined_raw.cif``)
  raw                  Ab31 output, relief not needed / not run
  template_unrefined   assembled template, not refined

  python merge_refine.py --bridge-dir results/assemble_bridge_X [--old-bridge-dir results/assemble_bridge_Y]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def _clean(x) -> str:
    s = "" if x is None else str(x)
    return "" if s in ("nan", "None") else s


def _rows(refine_dir: Path) -> tuple[dict, dict[str, dict]]:
    rj = refine_dir / "results.json"
    if not rj.is_file():
        return {}, {}
    blob = json.loads(rj.read_text())
    rows = {
        str(r["query_id"]): r
        for r in blob.get("rows", [])
        if "error" not in r and r.get("refined_cif") and (refine_dir / r["refined_cif"]).is_file()
    }
    return blob.get("summary", {}), rows


def _src_kind(row: dict) -> str:
    return "clash_relieved" if bool(row.get("relief_applied")) else "raw"


def merge_bridge(
    bridge_dir: Path,
    old_bridge_dir: Path | None = None,
    *,
    policy: str | None = None,
    out: Path | None = None,
) -> dict:
    policy = policy or ("reuse-old" if old_bridge_dir is not None else "passthrough")
    if policy == "reuse-old" and old_bridge_dir is None:
        raise SystemExit("FATAL: --template-policy reuse-old needs --old-bridge-dir")
    new_log = pd.read_csv(bridge_dir / "assembly_log.csv")
    dn_dir = bridge_dir / "ab31_refine_denovo"
    dn_sum, dn_rows = _rows(dn_dir)

    old_sum, old_rows, old_by_q, old_dir = {}, {}, None, None
    if policy == "reuse-old":
        old_log_p = old_bridge_dir / "assembly_log.csv"
        if not old_log_p.is_file():
            raise SystemExit(f"FATAL: {old_log_p} missing")
        old_log = pd.read_csv(old_log_p)
        old_dir = old_bridge_dir / "ab31_refine"
        old_sum, old_rows = _rows(old_dir)
        if not old_rows:
            raise SystemExit(f"FATAL: no finished rows in {old_dir}/results.json")
        old_by_q = old_log.set_index(old_log["query_id"].astype(str))

    out = out or (bridge_dir / "ab31_refine")
    out.mkdir(parents=True, exist_ok=True)

    rows, n_new, n_reuse, n_pass, n_mismatch, n_missing = [], 0, 0, 0, 0, 0
    for _, q in new_log.iterrows():
        qid = str(q["query_id"])
        if int(q.get("assembly_ok", 0) or 0) != 1:
            n_missing += 1
            continue
        stem = qid.replace("/", "_")
        match = _clean(q.get("match"))
        if match == "denovo":
            r = dn_rows.get(qid)
            if r is None:
                n_missing += 1
                continue
            name = r["refined_cif"]
            shutil.copyfile(dn_dir / name, out / name)
            raw = dn_dir / name.replace("_refined.cif", "_refined_raw.cif")
            if raw.is_file():
                shutil.copyfile(raw, out / raw.name)
            rows.append({**r, "refine_source": "new_denovo", "refined_cif_source": _src_kind(r)})
            n_new += 1
        elif policy == "reuse-old":
            r = old_rows.get(qid)
            o = old_by_q.loc[qid] if qid in old_by_q.index else None
            if r is None or o is None:
                n_missing += 1
                continue
            same = (
                _clean(o.get("match")) != "denovo"
                and _clean(o.get("assemble_id")) == _clean(q.get("assemble_id"))
                and _clean(o.get("pred_mofid")) == _clean(q.get("pred_mofid"))
            )
            if not same:
                n_mismatch += 1
                continue
            name = r["refined_cif"]
            shutil.copyfile(old_dir / name, out / name)
            raw = old_dir / name.replace("_refined.cif", "_refined_raw.cif")
            if raw.is_file():
                shutil.copyfile(raw, out / raw.name)
            rows.append({**r, "refine_source": "reused_old", "refined_cif_source": _src_kind(r)})
            n_reuse += 1
        else:  # passthrough
            src = Path(_clean(q.get("cif_path")))
            if not src.is_file():
                n_missing += 1
                continue
            name = f"{stem}_refined.cif"
            shutil.copyfile(src, out / name)
            rows.append(
                {
                    "query_id": qid,
                    "query_y": float(q["y"]) if pd.notna(q.get("y")) else None,
                    "refined_cif": name,
                    "refined_raw_cif": "",
                    "relief_applied": False,
                    "refine_source": "template_unrefined",
                    "refined_cif_source": "template_unrefined",
                }
            )
            n_pass += 1

    summary = dict(old_sum or dn_sum)
    for k in ("clash_relief", "clash_trigger", "clash_target", "clash_steps", "n_relief_applied",
              "mean_min_dist_raw", "mean_min_dist_after", "frac_min_dist_lt_0p6_raw", "frac_min_dist_lt_0p6_after"):
        if policy == "passthrough" and k in dn_sum:  # relief stats describe the refined (de novo) rows only
            summary[k] = dn_sum[k]
    if dn_sum.get("ckpt"):
        summary["ckpt"] = dn_sum["ckpt"]
    src_counts: dict[str, int] = {}
    for r in rows:
        src_counts[r["refined_cif_source"]] = src_counts.get(r["refined_cif_source"], 0) + 1
    summary.update(
        n_queries=int(len(new_log)),
        n_ok=int(len(rows)),
        n_fail=0,
        refined_cif_source_counts=src_counts,
        merge={
            "template_policy": policy,
            "old_bridge": str(old_bridge_dir) if old_bridge_dir else None,
            "n_new_denovo_refined": n_new,
            "n_reused_template_refined": n_reuse,
            "n_template_unrefined_passthrough": n_pass,
            "n_template_changed_not_reused": n_mismatch,
            "n_without_refined_cif": n_missing,
            "note": (
                "Ab31 refine ran ONLY on de novo PORMake rows. "
                + (
                    "template rows reuse the finished Ab31 refine of the identical template CIF (same checkpoint)."
                    if policy == "reuse-old"
                    else "template rows are passed through UNREFINED (verbatim relaxed ARC CIFs; not corrupted by noise_scale=0.3)."
                )
            ),
        },
    )
    (out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--old-bridge-dir", type=Path, default=None)
    ap.add_argument("--template-policy", choices=("reuse-old", "passthrough"), default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    summary = merge_bridge(args.bridge_dir, args.old_bridge_dir, policy=args.template_policy, out=args.out)
    print(json.dumps(summary["merge"], indent=2))
    print(f"wrote {args.out or args.bridge_dir / 'ab31_refine'} ({summary['n_ok']} rows); ckpt={summary.get('ckpt')}")


if __name__ == "__main__":
    main()
