#!/usr/bin/env python3
"""Reviewer check: are the de novo recipes of a bridge really novel w.r.t. ALL of ARC-MOF, not only the 40k train split?

Counts (all on the de novo rows of ``<bridge>/e2e_eval.csv``, i.e. ``pormake_denovo == True``):

  n_denovo_rows                  query rows whose selected structure is a de novo PORMake build
  distinct_denovo_recipes_raw    distinct ``metal;;linkers;;topo`` strings as the pipeline wrote them
  distinct_denovo_recipes        distinct CANONICAL recipes (linker parts sorted: ``o28|o2`` == ``o2|o28``)
  novel_vs_train_40k             canonical recipes none of whose spellings is in the 40k train split (the pipeline's
                                 own ``is_novel`` definition: exact, order-sensitive string match)
  novel_vs_full_arc              same exact/order-sensitive test against every ARC recipe we can see:
                                 train + val + test (+ every other ``mofid_arc_*.csv``) and recipes parsed from the
                                 names of all CIFs in the ARC zip
  novel_vs_full_arc_strict       linker-order-insensitive (canonical vs canonical) test against the same ARC set
(+ the same fractions on query rows, and an overlap breakdown: which split/source each non-novel recipe hits.)

Recipe tokens exist only in the ARC ``DB0`` family (``DB0-m3_o24_o25_f0_pcu.sym.108_repeat`` -> ``m3;;o24|o25;;pcu``);
CIFs of other families (DB1, DB5, ... use a different naming scheme) cannot be mapped to tokens and are counted as
``zip_unparsed`` - they are reported, not silently ignored. The parser is validated against the labelled CSVs.

NOT checked: novelty vs MOFs outside ARC-MOF (CoRE, hMOF, ...), vs. other nets/linker spellings, or structural
(3D) novelty. "Novel recipe" = a new (metal, linker set, net) combination only.

  python check_full_arc_novelty.py --bridge-dir results/assemble_bridge_co2_wc_ms3all_n64 --arc-zip $ABL30_ARC_ZIP
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_LABELS = HERE.parent / "ablation_29_arc_moformer_jepa" / "labels"

# DB0 family: DB0-m12_o10_o22_f0_bcu_repeat | DB0-m3_o24_o25_f0_pcu.sym.108_repeat | DB0-m2_o27_mot-e_repeat
# | DB0-m15_o157_o118_fsc_0.142857_COOH_repeat  (functional-group suffix, ignored)
NAME = re.compile(
    r"^DB\d+-(m\d+)((?:_o\d+)+)(?:_f\d+)?_([A-Za-z0-9\-]+?)(?:\.sym\.\d+)?(?:_\d+(?:\.\d+)?_[A-Za-z0-9\-]+)?_repeat$"
)

Recipe = tuple[str, str, str]


def canon(r: Recipe) -> Recipe:
    """Linker-order-insensitive key; identical to generate_combined_ar._canon_key (checked in the unit test)."""
    return (r[0], "|".join(sorted(p for p in r[1].split("|") if p)), r[2])


def split_recipe(s: str) -> Recipe | None:
    p = str(s).split(";;")
    return (p[0], p[1], p[2]) if len(p) == 3 and all(p) else None


def parse_stem(stem: str) -> list[Recipe]:
    """ARC CIF stem -> recipe(s). The labelled CSVs sometimes drop '-' in the net name (mot-e -> mote) and
    sometimes keep it (shp-a), so both spellings are returned (only makes the novelty test stricter)."""
    m = NAME.match(stem)
    if not m:
        return []
    metal, linkers, topo = m.group(1), "|".join(t for t in m.group(2).split("_") if t), m.group(3)
    out = [(metal, linkers, topo)]
    if "-" in topo:
        out.append((metal, linkers, topo.replace("-", "")))
    return out


def load_label_recipes(path: Path) -> tuple[set[Recipe], int]:
    d = pd.read_csv(path, usecols=lambda c: c in {"metal_key", "linker_set", "topology", "mofid"})
    if {"metal_key", "linker_set", "topology"} <= set(d.columns):
        d = d.dropna(subset=["metal_key", "linker_set", "topology"])
        rs = set(zip(d["metal_key"].astype(str), d["linker_set"].astype(str), d["topology"].astype(str)))
    else:
        rs = {r for r in (split_recipe(x) for x in d.get("mofid", [])) if r}
    return rs, int(len(d))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--labels-dir", type=Path, default=DEFAULT_LABELS)
    ap.add_argument("--prop", default="co2_wc")
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None, help="default <bridge>")
    args = ap.parse_args()
    out_dir = args.out_dir or args.bridge_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- de novo rows ----
    ev = args.bridge_dir / "e2e_eval.csv"
    if not ev.is_file():
        raise SystemExit(f"FATAL: {ev} missing (run the e2e eval first)")
    e = pd.read_csv(ev)
    dn = e[e["pormake_denovo"].astype(bool)].copy()
    rows = [split_recipe(x) for x in dn["pred_mofid"].astype(str)]
    bad = sum(r is None for r in rows)
    if bad:
        print(f"WARN: {bad} de novo rows have an unparsable pred_mofid; dropped", file=sys.stderr)
    dn = dn[[r is not None for r in rows]].copy()
    dn["_raw"] = [r for r in rows if r is not None]
    dn["_can"] = dn["_raw"].map(canon)
    raw_set, can_set = set(dn["_raw"]), set(dn["_can"])

    # ---- ARC recipe sets ----
    L = args.labels_dir
    sources: dict[str, set[Recipe]] = {}
    sizes: dict[str, int] = {}
    for split in ("train", "val", "test"):
        p = L / f"mofid_arc_{args.prop}_{split}.csv"
        if not p.is_file():
            raise SystemExit(f"FATAL: missing {p} (need train+val+test labels)")
        sources[split], sizes[split] = load_label_recipes(p)
    own = {f"mofid_arc_{args.prop}_{x}.csv" for x in ("train", "val", "test")}
    extra_files = sorted(p for p in L.glob("mofid_arc_*.csv") if p.name not in own)
    for p in extra_files:  # full labelled csv(s) and other properties' labels: all are ARC structures
        sources[p.stem], sizes[p.stem] = load_label_recipes(p)

    zip_info: dict = {"used": False}
    zip_recipes: set[Recipe] = set()
    if args.arc_zip is not None and Path(args.arc_zip).is_file():
        with zipfile.ZipFile(args.arc_zip) as zf:
            stems = [n.rsplit("/", 1)[-1][:-4] for n in zf.namelist() if n.endswith(".cif")]
        fam_unparsed: Counter = Counter()
        n_parsed = 0
        for s in stems:
            rs = parse_stem(s)
            if rs:
                n_parsed += 1
                zip_recipes.update(rs)
            else:
                fam_unparsed[s.split("-")[0]] += 1
        sources["arc_zip_names"] = zip_recipes
        zip_info = {
            "used": True,
            "n_cifs": len(stems),
            "n_parsed_to_recipe": n_parsed,
            "zip_unparsed": len(stems) - n_parsed,
            "zip_unparsed_by_family_top": dict(fam_unparsed.most_common(8)),
            "n_distinct_recipes_from_names": len(zip_recipes),
        }
        # parser validation on labelled rows (material_id == CIF stem)
        lab = pd.read_csv(L / f"mofid_arc_{args.prop}.csv") if (L / f"mofid_arc_{args.prop}.csv").is_file() else None
        if lab is not None and "material_id" in lab.columns:
            ok = tot = 0
            for mid, m_, l_, t_ in zip(lab["material_id"], lab["metal_key"], lab["linker_set"], lab["topology"]):
                rs = parse_stem(str(mid))
                if rs:
                    tot += 1
                    ok += (str(m_), str(l_), str(t_)) in rs
            zip_info["parser_agrees_with_label_csv"] = {"n_parseable": tot, "n_agree": ok, "frac": ok / max(tot, 1)}
    else:
        print("WARN: --arc-zip not given/found: 'full ARC' = labelled splits only (zip_used=false)", file=sys.stderr)

    train = sources["train"]
    full_arc: set[Recipe] = set().union(*sources.values())
    train_can, full_can = {canon(r) for r in train}, {canon(r) for r in full_arc}
    split_can = {k: {canon(r) for r in v} for k, v in sources.items()}

    def novel_exact(c: Recipe, ref: set[Recipe]) -> bool:  # no raw spelling of canonical recipe c is in ref
        return not any(r in ref for r in spellings[c])

    spellings: dict[Recipe, set[Recipe]] = {}
    for r in raw_set:
        spellings.setdefault(canon(r), set()).add(r)

    per = []
    for c in sorted(can_set):
        in_train_exact = not novel_exact(c, train)
        in_full_exact = not novel_exact(c, full_arc)
        in_full_strict = c in full_can
        hits = sorted(k for k, v in split_can.items() if c in v)
        per.append(
            {
                "recipe_canonical": ";;".join(c),
                "spellings": "  ".join(";;".join(r) for r in sorted(spellings[c])),
                "in_train40k_exact": in_train_exact,
                "in_full_arc_exact": in_full_exact,
                "in_full_arc_strict": in_full_strict,
                "in_train40k_strict": c in train_can,
                "n_query_rows": int((dn["_can"] == c).sum()),
                "arc_sources_strict": ",".join(hits),
            }
        )
    pdf = pd.DataFrame(per)
    n_c = len(pdf)
    n_rows = len(dn)

    def cnt(col: str, neg: bool = True) -> dict:
        m = ~pdf[col] if neg else pdf[col]
        return {
            "n": int(m.sum()),
            "frac_of_distinct": float(m.sum() / max(n_c, 1)),
            "n_query_rows": int(pdf.loc[m, "n_query_rows"].sum()),
            "frac_of_denovo_rows": float(pdf.loc[m, "n_query_rows"].sum() / max(n_rows, 1)),
        }

    breakdown = {
        "exact_in_train40k_only_by_reordering": int((pdf["in_train40k_strict"] & ~pdf["in_train40k_exact"]).sum()),
        "strict_in_val_not_train": int(
            sum(1 for c in can_set if c in split_can["val"] and c not in split_can["train"])
        ),
        "strict_in_test_not_train": int(
            sum(1 for c in can_set if c in split_can["test"] and c not in split_can["train"])
        ),
        "strict_in_arc_zip_names_not_labelled": int(
            sum(1 for c in can_set if c in split_can.get("arc_zip_names", set()) and not any(
                c in v for k, v in split_can.items() if k != "arc_zip_names"))
        ),
        "strict_in_full_arc_but_not_train40k": int((pdf["in_full_arc_strict"] & ~pdf["in_train40k_strict"]).sum()),
    }
    res = {
        "bridge": str(args.bridge_dir),
        "n_denovo_rows": int(n_rows),
        "distinct_denovo_recipes_raw": int(len(raw_set)),
        "distinct_denovo_recipes": int(n_c),
        "novel_vs_train_40k": cnt("in_train40k_exact"),
        "novel_vs_full_arc": cnt("in_full_arc_exact"),
        "novel_vs_full_arc_strict": cnt("in_full_arc_strict"),
        "novel_vs_train_40k_strict": cnt("in_train40k_strict"),
        "overlap_breakdown_distinct_recipes": breakdown,
        "consistency": {
            "note": "every selected de novo recipe was chosen as 'not in the train recipe set' (exact match), so "
            "novel_vs_train_40k must equal distinct_denovo_recipes",
            "ok": bool(cnt("in_train40k_exact")["n"] == n_c),
        },
        "arc_reference": {
            "n_recipes_train40k": len(train),
            "n_recipes_train40k_canonical": len(train_can),
            "n_recipes_full_arc_seen": len(full_arc),
            "n_recipes_full_arc_seen_canonical": len(full_can),
            "sources_n_distinct_recipes": {k: len(v) for k, v in sources.items()},
            "label_rows": sizes,
            "zip": zip_info,
        },
        "not_checked": [
            "MOFs outside ARC-MOF (CoRE, hMOF, ...)",
            "ARC CIFs of families other than DB0 (different naming scheme; counted in zip_unparsed)",
            "structural (3D) novelty - only the (metal, linker set, net) recipe",
        ],
        "tokens_note": "metal/linker/topology tokens are ARC's own vocabulary (m#, o#, net name)",
    }
    pdf.to_csv(out_dir / "full_arc_novelty_recipes.csv", index=False)
    (out_dir / "full_arc_novelty.json").write_text(json.dumps(res, indent=2))

    def pc(d: dict) -> str:
        return f"{d['n']} ({100 * d['frac_of_distinct']:.1f}% of distinct; {d['n_query_rows']} rows = {100 * d['frac_of_denovo_rows']:.1f}% of de novo rows)"

    md = [
        f"# Full-ARC recipe novelty: `{args.bridge_dir.name}`",
        "",
        f"- de novo query rows: **{n_rows}**",
        f"- distinct recipes as written (order-sensitive): {len(raw_set)}",
        f"- **distinct canonical recipes** (linker order ignored): **{n_c}**",
        f"- `novel_vs_train_40k` (exact string, pipeline definition): {pc(res['novel_vs_train_40k'])}",
        f"- `novel_vs_full_arc` (exact string vs train+val+test{'+zip names' if zip_info['used'] else ''}): {pc(res['novel_vs_full_arc'])}",
        f"- **`novel_vs_full_arc_strict`** (linker-order-insensitive): {pc(res['novel_vs_full_arc_strict'])}",
        f"- consistency check (novel_vs_train_40k == distinct): **{res['consistency']['ok']}**",
        "",
        f"ARC reference: train recipes {len(train)} ({len(train_can)} canonical); all ARC recipes seen {len(full_arc)} "
        f"({len(full_can)} canonical); sources: " + ", ".join(f"{k}={len(v)}" for k, v in sources.items()),
        f"Zip: {json.dumps(zip_info)}",
        f"Overlap breakdown (distinct de novo recipes): {json.dumps(breakdown)}",
        "",
        "Not checked: " + "; ".join(res["not_checked"]) + ".",
    ]
    (out_dir / "full_arc_novelty.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {out_dir}/full_arc_novelty.json|.md|_recipes.csv")


if __name__ == "__main__":
    main()
