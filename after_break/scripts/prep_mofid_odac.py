"""Ablation 19d Phase 1: MOFid (or fallback) BB tags for ODAC CSV splits.

Writes ``bb_index_{train,val,test}.jsonl`` with one JSON object per row:

    material_id, energy_total, natoms, nodes[], linkers[], mofid_ok, fallback

When ``mofid`` is missing or fails, ``fallback`` records element-set tags so
downstream BB Jaccard still runs (weaker than true linkers).

    python after_break/scripts/prep_mofid_odac.py \\
        --train-csv data/odac_nle150/train.csv \\
        --val-csv data/odac_nle150/val.csv \\
        --test-csv data/odac_nle150/test.csv \\
        --out-dir after_break/ablation_19d_atomflow/results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _mofid_sets(cif_text: str) -> tuple[list[str], list[str]] | None:
    try:
        from mofid.run_mofid import cif2mofid  # type: ignore
    except Exception:
        return None
    try:
        out = cif2mofid(cif_text)
        if not isinstance(out, dict):
            return None
        nodes = [str(x) for x in (out.get("nodes") or out.get("node_smiles") or [])]
        linkers = [
            str(x) for x in (out.get("linkers") or out.get("linker_smiles") or [])
        ]
        return nodes, linkers
    except Exception:
        return None


def _element_fallback(cif_text: str) -> list[str]:
    """Composition tags when MOFid is unavailable."""
    try:
        from pymatgen.core import Structure

        st = Structure.from_str(cif_text, fmt="cif")
        return sorted({str(sp.symbol) for sp in st.composition})
    except Exception:
        return []


def _process_split(csv_path: Path, out_path: Path, max_rows: int) -> dict:
    table = pd.read_csv(csv_path)
    if "material_id" not in table.columns:
        raise SystemExit(f"{csv_path} needs material_id")
    if "cif" not in table.columns:
        raise SystemExit(f"{csv_path} needs cif column for MOFid / fallback")

    energy_col = next(
        (c for c in ("energy_total", "energy", "total_energy") if c in table.columns),
        None,
    )
    n_ok = 0
    n_fb = 0
    n_fail = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for i, row in enumerate(table.itertuples(index=False)):
            if max_rows > 0 and i >= max_rows:
                break
            mid = str(row.material_id)
            cif = str(getattr(row, "cif", "") or "")
            e = float(getattr(row, energy_col)) if energy_col else float("nan")
            n_atoms = int(getattr(row, "natoms", 0) or 0)
            rec = {
                "material_id": mid,
                "energy_total": e,
                "natoms": n_atoms,
                "nodes": [],
                "linkers": [],
                "mofid_ok": False,
                "fallback": [],
            }
            if cif and cif != "nan":
                parsed = _mofid_sets(cif)
                if parsed is not None:
                    rec["nodes"], rec["linkers"] = parsed
                    rec["mofid_ok"] = True
                    n_ok += 1
                else:
                    rec["fallback"] = _element_fallback(cif)
                    n_fb += 1
            else:
                n_fail += 1
            fh.write(json.dumps(rec) + "\n")
    return {
        "split": out_path.name,
        "n_rows": n_ok + n_fb + n_fail,
        "mofid_ok": n_ok,
        "fallback": n_fb,
        "fail": n_fail,
        "path": str(out_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--train-csv", required=True)
    parser.add_argument("--val-csv", default="")
    parser.add_argument("--test-csv", default="")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="0 = all rows; use e.g. 50 for smoke tests",
    )
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    summaries = []
    for name, path in (
        ("train", args.train_csv),
        ("val", args.val_csv),
        ("test", args.test_csv),
    ):
        if not path:
            continue
        csv_path = Path(path)
        if not csv_path.is_file():
            print(f"skip missing {csv_path}", flush=True)
            continue
        summary = _process_split(
            csv_path, out_dir / f"bb_index_{name}.jsonl", int(args.max_rows)
        )
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    (out_dir / "prep_summary.json").write_text(json.dumps(summaries, indent=2))
    if not summaries:
        raise SystemExit("no splits processed")


if __name__ == "__main__":
    main()
