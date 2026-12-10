#!/usr/bin/env python3
"""Build ARC-MOF MOFid table + CO2 labels (no full CIF extract required).

Recipe from ARC filename (``m*`` / ``o*`` / topology) + ``all_topology_lists.csv``.
Property default: post-combustion VSA ``mmol/g_working_capacity`` (CO2).

    python build_arc_mofid_table.py \\
      --arc-root /path/to/obj1 \\
      --out labels/mofid_arc_co2_wc.csv \\
      --max-rows 50000
"""
from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
import sys

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from mofid_model import recipe_to_mofid  # noqa: E402
from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402

_SYM_RE = re.compile(r"\.sym\.\d+$", re.I)
_REPEAT_RE = re.compile(r"_repeat$", re.I)
_M_RE = re.compile(r"^m\d+$", re.I)
_O_RE = re.compile(r"^o\d+$", re.I)
_F_RE = re.compile(r"^f\d+$", re.I)


def parse_arc_stem(stem: str) -> dict:
    s = str(stem).strip()
    s = _REPEAT_RE.sub("", s)
    s = _SYM_RE.sub("", s)
    if "-" in s:
        db, rest = s.split("-", 1)
    else:
        db, rest = "NA", s
    metals, orgs, flags = [], [], []
    topo = "unk"
    for p in rest.split("_"):
        if _M_RE.fullmatch(p):
            metals.append(p.lower())
        elif _O_RE.fullmatch(p):
            orgs.append(p.lower())
        elif _F_RE.fullmatch(p):
            flags.append(p.lower())
        elif p:
            topo = p.lower()
    metal_key = ";".join(metals) if metals else "none"
    linker_set = "|".join(orgs) if orgs else "none"
    return {
        "db": db,
        "metal_key": metal_key,
        "linker_set": linker_set,
        "topology_fn": topo,
        "flags": "|".join(flags),
    }


def _norm_topo_name(name: str) -> str:
    """Map topology CSV Name → ARC stem-ish key without .cif."""
    n = str(name).replace(".cif", "")
    n = _REPEAT_RE.sub("", n)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--arc-root",
        type=Path,
        default=HERE / "data_arc",
        help="Folder with ARCMOF zip + overall_process.csv (+ optional topo/geo)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--process",
        default="post-combustion-vsa",
        help="overall_process.csv process filter",
    )
    ap.add_argument(
        "--prop-col",
        default="mmol/g_working_capacity",
        help="CO2 working capacity (preferred) or mmol/g_uptake",
    )
    ap.add_argument("--max-rows", type=int, default=0, help="0 = all")
    ap.add_argument(
        "--geo-order",
        action="store_true",
        help="Prefer farthest-point geo order (order_geo) when available",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--test-frac", type=float, default=0.1)
    args = ap.parse_args()

    root = args.arc_root
    labels_path = root / "overall_process.csv"
    if not labels_path.is_file():
        raise SystemExit(f"missing {labels_path}")

    print(f"loading labels {labels_path} …")
    op = pd.read_csv(
        labels_path,
        usecols=["filename", "process", args.prop_col, "mmol/g_uptake", "selectivity"],
    )
    op = op[op["process"] == args.process].copy()
    op["stem"] = op["filename"].astype(str)
    op["y"] = op[args.prop_col].astype(float)
    op = op.dropna(subset=["y"]).drop_duplicates("stem")
    print(f"  process={args.process} n={len(op)} y_mean={op.y.mean():.4f}")

    # topology overrides (vectorized)
    topo_map: dict[str, str] = {}
    topo_csv = root / "all_topology_lists.csv"
    if topo_csv.is_file():
        topo = pd.read_csv(topo_csv, dtype=str, low_memory=False)
        name_col = "Name" if "Name" in topo.columns else topo.columns[0]
        lik = "likely topology" if "likely topology" in topo.columns else None
        crystal = "Crystalnet" if "Crystalnet" in topo.columns else None
        keys = topo[name_col].map(_norm_topo_name)
        if lik:
            vals = topo[lik].fillna("").astype(str).str.strip().str.lower()
        else:
            vals = pd.Series([""] * len(topo))
        if crystal:
            alt = topo[crystal].fillna("").astype(str).str.strip().str.lower()
            vals = vals.where(vals.astype(bool), alt)
        for k, t in zip(keys.tolist(), vals.tolist()):
            if t:
                topo_map[k] = t
                topo_map[k + "_repeat"] = t
        print(f"  topology map entries={len(topo_map)}")

    # optional geo order / volume (vectorized)
    geo_order: dict[str, int] = {}
    geo_vol: dict[str, float] = {}
    geo_csv = root / "geometric_properties.csv"
    if geo_csv.is_file():
        usecols = [c for c in ("filename", "UC_volume", "order_geo") if True]
        geo = pd.read_csv(geo_csv, usecols=lambda c: c in {"filename", "UC_volume", "order_geo"})
        fn = geo["filename"].astype(str).str.replace(".cif", "", regex=False)
        if "order_geo" in geo.columns:
            og = geo["order_geo"]
            for f, v in zip(fn.tolist(), og.tolist()):
                if pd.notna(v):
                    iv = int(v)
                    geo_order[f] = iv
                    geo_order[f + "_repeat"] = iv
        if "UC_volume" in geo.columns:
            uv = geo["UC_volume"]
            for f, v in zip(fn.tolist(), uv.tolist()):
                if pd.notna(v):
                    fv = float(v)
                    geo_vol[f] = fv
                    geo_vol[f + "_repeat"] = fv
        print(f"  geo order keys={len(geo_order)}")

    # which stems exist in zip (optional)
    zip_path = root / "ARCMOF_20230516.zip"
    zip_stems: set[str] | None = None
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path) as zf:
            zip_stems = {
                Path(n).stem for n in zf.namelist() if n.endswith(".cif")
            }
        print(f"  zip cif stems={len(zip_stems)}")

    stems = op["stem"].astype(str).tolist()
    ys = op["y"].astype(float).tolist()
    uptakes = op["mmol/g_uptake"].astype(float).tolist()
    selects = op["selectivity"].astype(float).tolist()
    parsed_list = [parse_arc_stem(s) for s in stems]
    rows = []
    for stem, y, uptake, sel, parsed in zip(stems, ys, uptakes, selects, parsed_list):
        key = _SYM_RE.sub("", _REPEAT_RE.sub("", stem))
        base = _REPEAT_RE.sub("", re.sub(r"\.sym\.\d+", "", stem))
        topo = (
            topo_map.get(stem)
            or topo_map.get(key)
            or topo_map.get(key + ".cif")
            or topo_map.get(base)
            or topo_map.get(base + ".cif")
            or parsed["topology_fn"]
        )
        if re.fullmatch(r"\d+", str(topo)) or topo in {"clean", "unk", ""}:
            tfn = parsed["topology_fn"]
            if re.fullmatch(r"[a-z]{2,}[a-z0-9\-]*", tfn):
                topo = tfn
            else:
                continue
        metal = parsed["metal_key"]
        linker = parsed["linker_set"]
        if metal == "none":
            continue
        topo_l = str(topo).lower()
        rows.append(
            {
                "material_id": stem,
                "mof_name": stem,
                "parent": stem.split(".sym")[0] if ".sym" in stem else stem,
                "stem": stem,
                "y": float(y),
                "uptake": float(uptake),
                "selectivity": float(sel),
                "prop": args.prop_col,
                "process": args.process,
                "metal_key": metal,
                "linker_set": linker,
                "topology": topo_l,
                "mofid": recipe_to_mofid(metal, linker, topo_l),
                "moformer_mofid": recipe_to_moformer_mofid(metal, linker, topo_l),
                "order_geo": geo_order.get(stem, geo_order.get(_REPEAT_RE.sub("", stem), 10**9)),
                "uc_volume": geo_vol.get(stem, geo_vol.get(_REPEAT_RE.sub("", stem), float("nan"))),
                "in_zip": int(zip_stems is None or stem in zip_stems),
                "ok": 1,
                "error": "",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no rows parsed — check labels/topo")

    if args.geo_order:
        df = df.sort_values("order_geo").reset_index(drop=True)
    else:
        df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    if args.max_rows and args.max_rows > 0:
        df = df.head(int(args.max_rows)).copy()

    # split
    n = len(df)
    n_test = int(round(n * args.test_frac))
    n_val = int(round(n * args.val_frac))
    splits = np.array(["train"] * n, dtype=object)
    if n_test:
        splits[-n_test:] = "test"
    if n_val:
        splits[-(n_test + n_val) : -n_test if n_test else None] = "val"
    df["split"] = splits

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # also write split files
    for sp in ("train", "val", "test"):
        p = args.out.with_name(args.out.stem.replace("mofid_", f"mofid_{sp}_") if "mofid_" in args.out.stem else f"{args.out.stem}_{sp}.csv")
        # simpler: mofid_arc_co2_wc_train.csv alongside
        p = args.out.parent / f"{args.out.stem}_{sp}.csv"
        df[df.split == sp].to_csv(p, index=False)

    print(
        f"wrote {args.out} rows={len(df)} "
        f"train={(df.split=='train').sum()} val={(df.split=='val').sum()} "
        f"test={(df.split=='test').sum()} "
        f"unique_mofid={df.mofid.nunique()} metals={df.metal_key.nunique()} "
        f"linkers={df.linker_set.nunique()} topos={df.topology.nunique()} "
        f"y_mean={df.y.mean():.4f}"
    )


if __name__ == "__main__":
    main()
