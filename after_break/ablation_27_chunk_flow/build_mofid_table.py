#!/usr/bin/env python3
"""Build MOFid-like training rows: prop_y (CO2) + reticular recipe.

Uses Ab26 ``build_recipe_table`` logic (SBU topology/metal/linker) — the ODAC
MOFid stand-in — joined with property CSVs.

    python build_mofid_table.py \\
      --csv data/odac_nle150_prop_co2_up_mean_fd/train.csv \\
      --out labels/mofid_train_co2.csv --prop-col prop_y --max-rows 0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "after_break" / "ablation_26_recipe_retflow"))
sys.path.insert(0, str(HERE))

from mofid_model import recipe_to_mofid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True, help="property CSV with cif + prop")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prop-col", default="prop_y", help="CO2 uptake column (prop_y on Ab20 CSVs)")
    ap.add_argument("--labels", type=Path, default=None, help="optional mof_labels_ext.csv")
    ap.add_argument("--label-prop", default="co2_up_mean")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--labeled-only", action="store_true", default=True)
    ap.add_argument("--keep-unlabeled", action="store_true")
    args = ap.parse_args()

    # Reuse Ab26 recipe builder via subprocess-like import of worker
    sys.path.insert(0, str(ROOT / "after_break" / "ablation_21_cg_gnn"))
    sys.path.insert(0, str(ROOT / "after_break" / "ablation_23_block_energy"))
    from build_recipe_table import _one_cif  # noqa: E402

    table = pd.read_csv(args.csv, dtype={"material_id": str})
    if args.labeled_only and not args.keep_unlabeled and "has_label" in table.columns:
        table = table[table["has_label"] == 1].copy()

    # property column
    if args.prop_col in table.columns:
        table["_y"] = table[args.prop_col].astype(float)
    elif args.labels and Path(args.labels).is_file():
        lab = pd.read_csv(args.labels)
        key = "mof_name" if "mof_name" in lab.columns else "material_id"
        amap = {
            str(r[key]): float(r[args.label_prop])
            for _, r in lab.iterrows()
            if pd.notna(r.get(args.label_prop))
        }
        table["_y"] = [
            amap.get(str(r.get("mof_name", "")), amap.get(str(r.get("material_id", "")), float("nan")))
            for _, r in table.iterrows()
        ]
    else:
        raise SystemExit(f"need --prop-col {args.prop_col} on CSV or --labels")

    table = table[table["_y"].notna()].copy()
    if args.max_rows:
        table = table.head(args.max_rows)

    jobs = list(zip(table["material_id"].astype(str), table["cif"].astype(str)))
    if args.workers <= 1:
        recipes = [_one_cif(j) for j in jobs]
    else:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            recipes = list(ex.map(_one_cif, jobs))

    rdf = pd.DataFrame(recipes)
    out = table[["material_id"]].copy()
    if "mof_name" in table.columns:
        out["mof_name"] = table["mof_name"].astype(str).values
    if "natoms" in table.columns:
        out["natoms"] = table["natoms"].astype(int).values
    if "parent" in table.columns:
        out["parent"] = table["parent"].astype(str).values
    out["y"] = table["_y"].astype(float).values
    out["prop"] = args.label_prop if args.labels else args.prop_col
    out = out.merge(
        rdf[["material_id", "topology", "metal_key", "linker_set", "ok", "error"]],
        on="material_id",
        how="left",
    )
    out["ok"] = out["ok"].fillna(0).astype(int)
    ok = out["ok"] == 1
    out.loc[ok, "mofid"] = [
        recipe_to_mofid(str(m), str(l), str(t))
        for m, l, t in zip(
            out.loc[ok, "metal_key"], out.loc[ok, "linker_set"], out.loc[ok, "topology"]
        )
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    n_ok = int(ok.sum())
    n_mofid = out["mofid"].nunique(dropna=True) if n_ok else 0
    print(
        f"wrote {args.out}  rows={len(out)} ok={n_ok} "
        f"unique_mofid={n_mofid} y_mean={out.loc[ok, 'y'].mean():.4f}"
    )


if __name__ == "__main__":
    main()
