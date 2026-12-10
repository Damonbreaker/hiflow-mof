#!/usr/bin/env python3
"""Turn the N>150 frame index into CDVAE-style train/val/test.csv.

Reads after_break/ablation_8_gt150/frame_index/{train,val,test}.csv.
XYZ paths are <data-root>/<xyz_rel>. Writes data/odac_gt150/{split}.csv
with the same columns as data/odac_nle150. A split is skipped when
{split}.csv.done already records the expected row count.
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from ase.io import read as ase_read
from pymatgen.io.ase import AseAtomsAdaptor

FIELDS = [
    "material_id",
    "formation_energy_per_atom",
    "pretty_formula",
    "elements",
    "cif",
    "natoms",
    "energy_total",
    "mof_name",
    "gen_split",
]


def _one(payload: tuple) -> dict:
    row, data_root = payload
    xyz = Path(data_root) / row["xyz_rel"]
    if not xyz.is_file():
        return {"error": f"missing_xyz:{row['select_key']}:{xyz}"}
    try:
        atoms = ase_read(str(xyz))
        struct = AseAtomsAdaptor.get_structure(atoms)
        n = len(struct)
        expected = int(row["natoms"])
        if n != expected:
            return {"error": f"natoms:{row['select_key']}:xyz={n}:index={expected}"}
        energy = float(row["energy"])
        elements = str(str(row.get("elements") or "").split())
        formula = str(row.get("formula") or "").strip()
        if not formula or formula.lower() == "nan":
            formula = struct.composition.reduced_formula
        return {
            "material_id": row["select_key"],
            "formation_energy_per_atom": energy / n,
            "pretty_formula": formula,
            "elements": elements,
            "cif": struct.to(fmt="cif"),
            "natoms": n,
            "energy_total": energy,
            "mof_name": row["mof_name"],
            "gen_split": row["gen_split"],
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{row['select_key']}:{exc}"}


def _expected_rows(index_csv: Path) -> int:
    with index_csv.open(newline="", encoding="utf-8") as handle:
        return sum(1 for _ in csv.DictReader(handle))


def convert_split(index_csv: Path, dst: Path, data_root: Path, workers: int) -> None:
    done = Path(str(dst) + ".done")
    expect = _expected_rows(index_csv)
    if done.is_file():
        recorded = json.loads(done.read_text())
        if int(recorded.get("n", -1)) == expect and dst.is_file():
            print(f"skip {dst.name}: {expect} rows already written", flush=True)
            return
    with index_csv.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    out_rows: list[dict] = []
    failed = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_one, (row, str(data_root))) for row in rows]
        for i, fut in enumerate(as_completed(futs), 1):
            rec = fut.result()
            if not rec or rec.get("error"):
                failed += 1
                if failed <= 12:
                    print("FAIL", rec, flush=True)
            else:
                out_rows.append(rec)
            if i % 2000 == 0 or i == len(futs):
                print(
                    f"  {index_csv.name}: {i}/{len(futs)} ok={len(out_rows)} fail={failed}",
                    flush=True,
                )
    if failed or len(out_rows) != expect:
        raise SystemExit(f"{index_csv.name}: ok={len(out_rows)} fail={failed} expected={expect}")
    out_rows.sort(key=lambda rec: rec["material_id"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(out_rows)
    done.write_text(json.dumps({"n": len(out_rows), "src": str(index_csv)}))
    print(f"wrote {len(out_rows)} → {dst}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--index-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, required=True, help="Root that contains xyz_rel")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = p.parse_args()
    data_root = args.data_root.expanduser().resolve()
    out = args.out_dir.expanduser().resolve()
    for split in args.splits:
        src = args.index_dir.expanduser().resolve() / f"{split}.csv"
        if not src.is_file():
            raise SystemExit(f"missing {src}")
        print(f"=== {split} ===", flush=True)
        convert_split(src, out / f"{split}.csv", data_root, args.workers)


if __name__ == "__main__":
    main()
