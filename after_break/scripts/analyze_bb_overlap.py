"""Ablation 19a: energy-neighbor vs true chemistry overlap.

For each test query, take the k energy-nearest *training* crystals (excluding
self) and compare to the true test crystal:

- atom-count gap
- composition Jaccard (element multiset / fraction vector)
- lattice length + angle gaps
- optional MOFid node/linker SMILES overlap when ``mofid`` is installed

True CIF is used only for this diagnostic (not for generation ranking).

    python after_break/scripts/analyze_bb_overlap.py \\
        --cloud $ODAC_DATA_ROOT/property_cloud.pt \\
        --query-csv $ODAC_DATA_ROOT/test.csv \\
        --train-csv $ODAC_DATA_ROOT/train.csv \\
        --out after_break/ablation_19_atommof_bb/results/bb_overlap.json \\
        --k 5 --max-queries 500
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from after_break.property_cloud import PropertyCloud


def _frac_comp(atom_types: np.ndarray) -> dict[int, float]:
    counts: dict[int, float] = defaultdict(float)
    for z in atom_types.tolist():
        counts[int(z)] += 1.0
    total = sum(counts.values()) or 1.0
    return {z: c / total for z, c in counts.items()}


def _jaccard_frac(a: dict[int, float], b: dict[int, float]) -> float:
    keys = set(a) | set(b)
    if not keys:
        return 1.0
    num = sum(min(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    den = sum(max(a.get(k, 0.0), b.get(k, 0.0)) for k in keys)
    return float(num / den) if den > 0 else 1.0


def _lattice_gap(len_a, ang_a, len_b, ang_b) -> tuple[float, float]:
    la = np.asarray(len_a, dtype=np.float64)
    lb = np.asarray(len_b, dtype=np.float64)
    aa = np.asarray(ang_a, dtype=np.float64)
    ab = np.asarray(ang_b, dtype=np.float64)
    length = float(np.mean(np.abs(la - lb) / np.maximum(la, 1e-6)))
    angle = float(np.mean(np.abs(aa - ab)) / 180.0)
    return length, angle


def _mofid_sets(cif_text: str) -> tuple[set[str], set[str]] | None:
    try:
        from mofid.run_mofid import cif2mofid  # type: ignore
    except Exception:
        return None
    try:
        # API varies by mofid version; tolerate failures per crystal.
        out = cif2mofid(cif_text)
        if isinstance(out, dict):
            nodes = set(out.get("nodes") or out.get("node_smiles") or [])
            linkers = set(out.get("linkers") or out.get("linker_smiles") or [])
            return nodes, linkers
    except Exception:
        return None
    return None


def _smiles_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter / union) if union else 1.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cloud", required=True, help="property_cloud.pt (train)")
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--train-csv", default="", help="optional; enables MOFid if cif col present")
    parser.add_argument("--out", required=True)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=500)
    parser.add_argument("--same-n", action="store_true", help="restrict neighbors to same N")
    args = parser.parse_args()

    cloud = PropertyCloud.load(args.cloud)
    queries = pd.read_csv(args.query_csv)
    if "material_id" not in queries.columns:
        raise SystemExit("query CSV needs material_id")
    energy_col = next(
        (c for c in ("energy_total", "energy", "total_energy") if c in queries.columns),
        None,
    )
    if energy_col is None:
        raise SystemExit("query CSV needs energy_total")

    # Optional CIF lookup for MOFid.
    cif_by_id: dict[str, str] = {}
    for path in filter(None, [args.query_csv, args.train_csv]):
        table = pd.read_csv(path)
        if "cif" not in table.columns or "material_id" not in table.columns:
            continue
        for row in table.itertuples(index=False):
            cif_by_id[str(row.material_id)] = str(row.cif)

    # Index train cloud by id for geometry of neighbors; true geometry from query CSV if possible.
    # Prefer cloud geometry when query id is in cloud; else skip atom-level for true.
    id_to_cloud = {mid: i for i, mid in enumerate(cloud.material_ids)}

    rows = []
    use_mofid = False
    n_queries = 0
    for row in queries.itertuples(index=False):
        if n_queries >= int(args.max_queries):
            break
        qid = str(row.material_id)
        e_query = float(getattr(row, energy_col))
        true_n = int(getattr(row, "natoms", 0) or 0)
        # Resolve true geometry: cloud if present, else skip detailed comps.
        true_geo = None
        if qid in id_to_cloud:
            true_geo = cloud.geometry(id_to_cloud[qid])
            true_n = int(true_geo["num_atoms"])
        elif "cif" in queries.columns:
            cif_text = str(getattr(row, "cif", "") or "")
            if cif_text and cif_text != "nan":
                try:
                    from pymatgen.core import Structure

                    st = Structure.from_str(cif_text, fmt="cif")
                    true_n = len(st)
                    true_types_arr = np.array(
                        [int(site.specie.Z) for site in st], dtype=np.int64
                    )
                    true_geo = {
                        "atom_types": torch.as_tensor(true_types_arr),
                        "lengths": torch.as_tensor(st.lattice.abc, dtype=torch.float32),
                        "angles": torch.as_tensor(
                            st.lattice.angles, dtype=torch.float32
                        ),
                        "num_atoms": torch.tensor(true_n),
                    }
                except Exception:
                    true_geo = None

        same_n = int(true_n) if args.same_n and true_n > 0 else None
        neighbors = cloud.nearest(
            e_query, k=int(args.k), num_atoms=same_n, exclude_id=qid
        )
        if not neighbors:
            continue
        n_queries += 1

        true_types = (
            true_geo["atom_types"].numpy()
            if true_geo is not None
            else None
        )
        true_comp = _frac_comp(true_types) if true_types is not None else None
        true_mofid = None
        if qid in cif_by_id:
            true_mofid = _mofid_sets(cif_by_id[qid])
            if true_mofid is not None:
                use_mofid = True

        for rank, nidx in enumerate(neighbors):
            geo = cloud.geometry(nidx)
            n_types = geo["atom_types"].numpy()
            jacc = (
                _jaccard_frac(true_comp, _frac_comp(n_types))
                if true_comp is not None
                else float("nan")
            )
            dn = int(geo["num_atoms"]) - int(true_n) if true_n > 0 else None
            if true_geo is not None:
                lg, ag = _lattice_gap(
                    true_geo["lengths"].numpy(),
                    true_geo["angles"].numpy(),
                    geo["lengths"].numpy(),
                    geo["angles"].numpy(),
                )
            else:
                lg, ag = float("nan"), float("nan")
            node_j = linker_j = float("nan")
            if true_mofid is not None and geo["material_id"] in cif_by_id:
                nb = _mofid_sets(cif_by_id[str(geo["material_id"])])
                if nb is not None:
                    node_j = _smiles_jaccard(true_mofid[0], nb[0])
                    linker_j = _smiles_jaccard(true_mofid[1], nb[1])
            rows.append(
                {
                    "query_id": qid,
                    "e_query": e_query,
                    "neighbor_rank": rank,
                    "neighbor_id": geo["material_id"],
                    "e_neighbor": float(geo["energy_total"]),
                    "abs_de": abs(float(geo["energy_total"]) - e_query),
                    "true_n": true_n if true_n > 0 else None,
                    "neighbor_n": int(geo["num_atoms"]),
                    "delta_n": dn,
                    "comp_jaccard": jacc,
                    "lattice_length_gap": lg,
                    "lattice_angle_gap": ag,
                    "mofid_node_jaccard": node_j,
                    "mofid_linker_jaccard": linker_j,
                }
            )

    if not rows:
        raise SystemExit("no query/neighbor pairs scored")

    df = pd.DataFrame(rows)
    top1 = df[df["neighbor_rank"] == 0]
    summary = {
        "n_queries": int(n_queries),
        "k": int(args.k),
        "same_n": bool(args.same_n),
        "mofid_used": bool(use_mofid),
        "top1_mean_abs_de": float(top1["abs_de"].mean()),
        "top1_mean_abs_delta_n": float(np.nanmean(np.abs(top1["delta_n"].astype(float)))),
        "top1_mean_comp_jaccard": float(np.nanmean(top1["comp_jaccard"].astype(float))),
        "top1_mean_lattice_length_gap": float(np.nanmean(top1["lattice_length_gap"].astype(float))),
        "top1_mean_mofid_linker_jaccard": float(
            np.nanmean(top1["mofid_linker_jaccard"].astype(float))
        ),
        "any_rank_mean_comp_jaccard": float(np.nanmean(df["comp_jaccard"].astype(float))),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "pairs": rows}
    out.write_text(json.dumps(payload, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
