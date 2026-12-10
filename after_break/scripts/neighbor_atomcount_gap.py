"""Signed atom-count gap of property-chosen neighbors against the query crystal.

For every neighbor retrieved by total energy,

    delta = neighbor atom count - true atom count.

Zero means the neighbor has the same count. A negative value means the
neighbor is smaller. A positive value means it is larger. The printed
range is the minimum and maximum of that difference.

    python after_break/scripts/neighbor_atomcount_gap.py \
        --queries path/to/queries.json \
        --query-csv data/odac_nle150/test.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def _true_counts(csv_path: Path, wanted: set[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    with csv_path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or "material_id" not in reader.fieldnames or "natoms" not in reader.fieldnames:
            raise SystemExit(f"{csv_path} needs material_id and natoms columns")
        for row in reader:
            material_id = str(row["material_id"])
            if material_id in wanted:
                counts[material_id] = int(float(row["natoms"]))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--queries", required=True, help="queries.json from generate_property_cloud.py")
    parser.add_argument("--query-csv", required=True, help="Test CSV with material_id and natoms")
    parser.add_argument("--output", default="", help="Optional JSON summary path")
    args = parser.parse_args()

    jobs = json.loads(Path(args.queries).read_text())
    wanted = {str(job["query_id"]) for job in jobs}
    true_n = _true_counts(Path(args.query_csv), wanted)
    missing = sorted(wanted - set(true_n))
    if missing:
        raise SystemExit(f"{len(missing)} query ids are absent from {args.query_csv}, e.g. {missing[:3]}")

    deltas = []
    by_query: dict[str, list[int]] = {}
    for job in jobs:
        query_id = str(job["query_id"])
        delta = int(job["neighbor_n"]) - true_n[query_id]
        deltas.append(delta)
        by_query.setdefault(query_id, []).append(delta)

    ordered = sorted(deltas)
    counts = Counter(ordered)
    n = len(ordered)
    n_zero = counts[0]
    n_neg = sum(value for key, value in counts.items() if key < 0)
    n_pos = sum(value for key, value in counts.items() if key > 0)
    queries_with_exact = sum(any(delta == 0 for delta in values) for values in by_query.values())
    summary = {
        "n_neighbors": n,
        "n_queries": len(by_query),
        "delta": "neighbor_N - true_N",
        "min": int(ordered[0]),
        "max": int(ordered[-1]),
        "median": int(ordered[n // 2]),
        "n_equal": n_zero,
        "n_smaller": n_neg,
        "n_larger": n_pos,
        "queries_with_an_equal_neighbor": queries_with_exact,
        "counts": {str(key): counts[key] for key in sorted(counts)},
    }
    print(
        f"neighbors {n}  queries {len(by_query)}  "
        f"range {summary['min']} to {summary['max']}  median {summary['median']}"
    )
    print(
        f"equal {n_zero}  smaller {n_neg}  larger {n_pos}  "
        f"queries_with_an_equal_neighbor {queries_with_exact}/{len(by_query)}"
    )
    print("delta  count")
    for key in sorted(counts):
        print(f"{key:6d}  {counts[key]}")
    if args.output:
        Path(args.output).write_text(json.dumps(summary, indent=2))
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
