"""Verify that the joint and canonical baseline CSV splits use identical IDs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def read_ids(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        if "material_id" not in (rows.fieldnames or []):
            raise ValueError(f"{path} has no material_id column")
        return [row["material_id"] for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["perov_5", "mp_20"],
    )
    args = parser.parse_args()

    roots = {
        "joint": REPO_ROOT / "data",
        "cdvae": REPO_ROOT / "baselines" / "cdvae" / "data",
        "crystalflow": REPO_ROOT / "baselines" / "crystalflow" / "data",
    }
    for dataset in args.datasets:
        print(f"dataset={dataset}")
        for split in ("train", "val", "test"):
            expected = read_ids(roots["joint"] / dataset / f"{split}.csv")
            for name in ("cdvae", "crystalflow"):
                actual = read_ids(roots[name] / dataset / f"{split}.csv")
                if actual != expected:
                    raise SystemExit(
                        f"MISMATCH {dataset}/{split}: joint has {len(expected)} "
                        f"IDs, {name} has {len(actual)} IDs"
                    )
            print(f"  {split:5s} {len(expected):6d} IDs: identical")
    print("All requested split memberships and order match.")


if __name__ == "__main__":
    main()
