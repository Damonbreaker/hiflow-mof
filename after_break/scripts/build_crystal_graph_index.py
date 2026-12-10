"""Build the MPNN Crystal-Graph Index + run pool/true differentiation diagnostics.

Replaces the saturated MOFid element-set index (``mean_bb_jaccard = 1.0``) and
collapsed whole-crystal mean-pool UMA (``cosine ~ 0.987``) with a block-balanced
crystal-graph representation combining:
  1. Role-resolved UMA ``l0_l1_l2`` node moments (metal SBU, heteroatoms,
     organic scaffold, per-channel site std) [1540-d]
  2. Periodic radial-chemical edge histograms (M-X, X-X, M-M) + exact
     stoichiometry fractions + permutation-invariant cell scalars [154-d]

Outputs:
  - ``crystal_graph_index.pt`` (train index for retrieval + latent ascent)
  - ``val_crystal_graph_cache.pt`` (held-out val split for training/gating ascent)
  - ``crystal_graph_diagnostics.json`` (saturation proof + spread metrics)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from after_break.crystal_graph_utils import (
    GraphWhitener,
    select_diverse_crystal_graphs,
    structural_graph_descriptor,
    uma_role_graph_descriptor,
)
from after_break.property_cloud import PropertyCloud


def _load_uma_map(path: str | Path) -> dict[str, torch.Tensor]:
    p = Path(path)
    if not p.is_file():
        return {}
    payload = torch.load(p, map_location="cpu", weights_only=False)
    mids = payload.get("material_ids")
    embs = payload.get("node_embeddings")
    if mids is None or embs is None:
        raise SystemExit(f"{p} missing material_ids or node_embeddings")
    return {
        str(m): torch.as_tensor(e, dtype=torch.float32)
        for m, e in zip(mids, embs)
    }


def _load_split_geometries(
    *,
    cache_pt: str = "",
    csv_path: str = "",
    max_rows: int = 0,
) -> list[dict]:
    """Load crystal geometries from CrystalFlow ``{split}.pt`` cache or CSV CIFs."""
    records: list[dict] = []
    if cache_pt and Path(cache_pt).is_file():
        cached = torch.load(cache_pt, map_location="cpu", weights_only=False)
        for i, row in enumerate(cached):
            if max_rows > 0 and i >= max_rows:
                break
            frac, atom_types, lengths, angles, _, _, num_atoms, _ = row["graph_arrays"]
            n = int(num_atoms)
            e_pa = float(row.get("formation_energy_per_atom", 0.0))
            records.append(
                {
                    "material_id": str(row["mp_id"]),
                    "energy_total": e_pa * n,
                    "num_atoms": n,
                    "atom_types": np.asarray(atom_types, dtype=np.int64).reshape(-1),
                    "frac_coords": np.asarray(frac, dtype=np.float64).reshape(n, 3),
                    "lengths": np.asarray(lengths, dtype=np.float64).reshape(3),
                    "angles": np.asarray(angles, dtype=np.float64).reshape(3),
                }
            )
        return records

    if not csv_path or not Path(csv_path).is_file():
        return records
    from pymatgen.core import Structure

    df = pd.read_csv(csv_path)
    if max_rows > 0:
        df = df.head(max_rows)
    energy_col = next(
        (c for c in ("energy_total", "energy", "total_energy") if c in df.columns),
        None,
    )
    for row in df.itertuples(index=False):
        cif_text = str(getattr(row, "cif", "") or "")
        if not cif_text or cif_text == "nan":
            continue
        try:
            st = Structure.from_str(cif_text, fmt="cif")
        except Exception:
            continue
        n = len(st)
        e_tot = (
            float(getattr(row, energy_col))
            if energy_col is not None
            else float(getattr(row, "formation_energy_per_atom", 0.0)) * n
        )
        records.append(
            {
                "material_id": str(row.material_id),
                "energy_total": e_tot,
                "num_atoms": n,
                "atom_types": np.array([int(s.specie.Z) for s in st], dtype=np.int64),
                "frac_coords": np.asarray(st.frac_coords, dtype=np.float64),
                "lengths": np.asarray(st.lattice.abc, dtype=np.float64),
                "angles": np.asarray(st.lattice.angles, dtype=np.float64),
            }
        )
    return records


def _featurize_records(
    records: list[dict],
    uma_map: dict[str, torch.Tensor],
    label: str,
) -> dict:
    mids: list[str] = []
    energies: list[float] = []
    natoms: list[int] = []
    struct_rows: list[np.ndarray] = []
    uma_role_rows: list[np.ndarray] = []
    uma_mean_rows: list[np.ndarray] = []
    has_uma = bool(uma_map)
    n_uma_miss = 0
    t0 = time.time()

    for idx, rec in enumerate(records):
        mid = str(rec["material_id"])
        z = rec["atom_types"]
        s_desc = structural_graph_descriptor(
            z, rec["frac_coords"], rec["lengths"], rec["angles"]
        )
        if has_uma:
            nodes = uma_map.get(mid)
            if nodes is None or int(nodes.shape[0]) != int(rec["num_atoms"]):
                n_uma_miss += 1
                continue
            u_desc = uma_role_graph_descriptor(nodes, z)
            u_mean = nodes.mean(dim=0).numpy().astype(np.float32)
            uma_role_rows.append(u_desc)
            uma_mean_rows.append(u_mean)
        mids.append(mid)
        energies.append(float(rec["energy_total"]))
        natoms.append(int(rec["num_atoms"]))
        struct_rows.append(s_desc)
        if (idx + 1) % 5000 == 0:
            print(
                f"[{label}] featurized {idx + 1}/{len(records)} ({time.time() - t0:.1f}s)",
                flush=True,
            )

    out = {
        "material_ids": mids,
        "energy": torch.tensor(energies, dtype=torch.float32),
        "num_atoms": torch.tensor(natoms, dtype=torch.long),
        "struct_desc": torch.from_numpy(np.stack(struct_rows, axis=0)),
        "uma_role_desc": (
            torch.from_numpy(np.stack(uma_role_rows, axis=0))
            if uma_role_rows
            else None
        ),
        "mean_pool_uma": (
            torch.from_numpy(np.stack(uma_mean_rows, axis=0))
            if uma_mean_rows
            else None
        ),
        "n_uma_miss": n_uma_miss,
    }
    print(
        f"[{label}] done n={len(mids)} uma_miss={n_uma_miss} in {time.time() - t0:.1f}s",
        flush=True,
    )
    return out


def _inspect_old_bb_index(bb_index_path: str) -> dict:
    if not bb_index_path or not Path(bb_index_path).is_file():
        return {"present": False}
    d = torch.load(bb_index_path, map_location="cpu", weights_only=False)
    n = len(d.get("energy", []))
    mofid_ok = int(d.get("n_mofid_ok", 0))
    sample_fb = d.get("fallback", [])[:3]
    return {
        "present": True,
        "path": str(Path(bb_index_path).resolve()),
        "n": int(n),
        "n_mofid_ok": mofid_ok,
        "mofid_ok_fraction": float(mofid_ok / max(n, 1)),
        "sample_fallback_sets": sample_fb,
        "diagnosis": (
            "mofid_ok == 0 -> BB tags fell back to element-symbol sets, causing "
            "top-k Jaccard = 1.0 saturation in 32-neighbor energy pools."
            if mofid_ok == 0
            else "MOFid active; top-k similarity selection still favoured near-clones."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cloud", required=True, help="property_cloud_train.pt")
    parser.add_argument("--uma-train", default="", help="train_uma_l012.pt")
    parser.add_argument("--uma-val", default="", help="val_uma_l012.pt")
    parser.add_argument("--uma-test", default="", help="test_uma_l012.pt")
    parser.add_argument("--val-pt", default="", help="data/odac_nle150/val.pt")
    parser.add_argument("--val-csv", default="", help="data/odac_nle150/val.csv")
    parser.add_argument("--test-pt", default="", help="data/odac_nle150/test.pt")
    parser.add_argument("--test-csv", default="", help="data/odac_nle150/test.csv")
    parser.add_argument("--old-bb-index", default="", help="Optional bb_energy_index.pt to audit")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--diag-queries", type=int, default=200)
    parser.add_argument("--pool", type=int, default=48)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bb_audit = _inspect_old_bb_index(args.old_bb_index)
    print(f"[bb_audit] {json.dumps(bb_audit)}", flush=True)

    cloud = PropertyCloud.load(args.cloud)
    train_records = []
    for i in range(len(cloud)):
        geo = cloud.geometry(i)
        train_records.append(
            {
                "material_id": str(geo["material_id"]),
                "energy_total": float(geo["energy_total"]),
                "num_atoms": int(geo["num_atoms"]),
                "atom_types": geo["atom_types"].numpy().astype(np.int64),
                "frac_coords": geo["frac_coords"].numpy().astype(np.float64),
                "lengths": geo["lengths"].numpy().astype(np.float64),
                "angles": geo["angles"].numpy().astype(np.float64),
            }
        )

    uma_train = _load_uma_map(args.uma_train) if args.uma_train else {}
    if uma_train and len(uma_train) != len(train_records):
        print(
            f"NOTE: uma_train has {len(uma_train)} entries vs cloud {len(train_records)}",
            flush=True,
        )
    train_feat = _featurize_records(train_records, uma_train, "train")
    if len(train_feat["material_ids"]) != len(cloud):
        raise SystemExit(
            f"train crystal-graph index count {len(train_feat['material_ids'])} != "
            f"cloud {len(cloud)}; ensure train_uma_l012.pt matches property_cloud_train.pt"
        )

    whitener = GraphWhitener.fit(train_feat["struct_desc"], train_feat["uma_role_desc"])
    graph_unit = whitener.transform(
        train_feat["struct_desc"], train_feat["uma_role_desc"]
    )
    train_payload = {
        **train_feat,
        "graph_unit": graph_unit,
        "whitener": whitener.state_dict(),
        "cloud_path": str(Path(args.cloud).resolve()),
    }
    index_path = out_dir / "crystal_graph_index.pt"
    torch.save(train_payload, index_path)
    print(
        f"wrote {index_path}  n={len(graph_unit)}  dim={graph_unit.shape[1]}",
        flush=True,
    )

    # Held-out validation cache for training/gating latent energy ascent
    val_records = _load_split_geometries(cache_pt=args.val_pt, csv_path=args.val_csv)
    if val_records:
        uma_val = _load_uma_map(args.uma_val) if args.uma_val else {}
        val_feat = _featurize_records(
            val_records, uma_val if uma_train else {}, "val"
        )
        val_feat["graph_unit"] = whitener.transform(
            val_feat["struct_desc"], val_feat["uma_role_desc"]
        )
        val_path = out_dir / "val_crystal_graph_cache.pt"
        torch.save(val_feat, val_path)
        print(f"wrote {val_path}  n={len(val_feat['material_ids'])}", flush=True)

    # Offline diagnostic on test (or val fallback) queries — NEVER stored in index!
    diag_records = _load_split_geometries(
        cache_pt=args.test_pt,
        csv_path=args.test_csv,
        max_rows=int(args.diag_queries),
    )
    diag_uma = _load_uma_map(args.uma_test) if args.uma_test else {}
    if not diag_records and val_records:
        diag_records = val_records[: int(args.diag_queries)]
        diag_uma = _load_uma_map(args.uma_val) if args.uma_val else {}

    diag_summary: dict = {"bb_index_audit": bb_audit}
    if diag_records:
        q_feat = _featurize_records(
            diag_records, diag_uma if uma_train else {}, "diag_queries"
        )
        q_unit = whitener.transform(q_feat["struct_desc"], q_feat["uma_role_desc"])
        q_mean_uma = q_feat["mean_pool_uma"]
        tr_mean_uma = train_feat["mean_pool_uma"]

        elem_sets_train = [
            set(int(z) for z in r["atom_types"].tolist()) for r in train_records
        ]

        old_elem_jacc_top5 = []
        mean_pool_cos_anchor = []
        graph_dist_true_anchor = []
        pool_pairwise_graph_dist = []
        oracle_best_nearest5 = []
        oracle_best_diverse5 = []
        diverse_picked_dist_to_anchor = []

        for qi in range(len(q_feat["material_ids"])):
            qid = q_feat["material_ids"][qi]
            eq = float(q_feat["energy"][qi].item())
            nq = int(q_feat["num_atoms"][qi].item())
            pool = cloud.nearest(eq, k=int(args.pool), num_atoms=nq, exclude_id=qid)
            if not pool:
                pool = cloud.nearest(eq, k=int(args.pool), exclude_id=qid)
            if len(pool) < int(args.k):
                continue

            # 1) Old element-set Jaccard saturation in pool
            anchor_el = elem_sets_train[pool[0]]
            el_jaccs = sorted(
                [
                    len(anchor_el & elem_sets_train[p])
                    / max(len(anchor_el | elem_sets_train[p]), 1)
                    for p in pool
                ],
                reverse=True,
            )[: int(args.k)]
            old_elem_jacc_top5.extend(el_jaccs)

            # 2) Collapsed mean-pool UMA cosine (true vs anchor)
            if q_mean_uma is not None and tr_mean_uma is not None:
                u_q = q_mean_uma[qi]
                u_a = tr_mean_uma[pool[0]]
                cos_mp = float(
                    torch.dot(u_q, u_a)
                    / (u_q.norm().clamp_min(1e-8) * u_a.norm().clamp_min(1e-8))
                )
                mean_pool_cos_anchor.append(cos_mp)

            # 3) Crystal-graph spread across pool & true-vs-anchor distance
            psi_q = q_unit[qi]
            psi_pool = graph_unit[torch.tensor(pool, dtype=torch.long)]
            d_q_pool = 1.0 - (psi_pool @ psi_q).clamp(-1.0, 1.0)
            graph_dist_true_anchor.append(float(d_q_pool[0].item()))

            if len(pool) > 1:
                sim_p = (psi_pool @ psi_pool.T).clamp(-1.0, 1.0)
                iu, ju = torch.triu_indices(len(pool), len(pool), offset=1)
                pool_pairwise_graph_dist.append(float((1.0 - sim_p[iu, ju]).mean().item()))

            # 4) Oracle diagnostic ONLY: nearest-5 energy clones vs diverse-5 crystal graphs
            oracle_best_nearest5.append(float(d_q_pool[: int(args.k)].min().item()))
            div_picks = select_diverse_crystal_graphs(
                pool, graph_unit, train_feat["energy"], eq, k=int(args.k)
            )
            div_indices = [p["neighbor_index"] for p in div_picks]
            psi_div = graph_unit[torch.tensor(div_indices, dtype=torch.long)]
            d_q_div = 1.0 - (psi_div @ psi_q).clamp(-1.0, 1.0)
            oracle_best_diverse5.append(float(d_q_div.min().item()))
            for p in div_picks[1:]:
                diverse_picked_dist_to_anchor.append(float(p["graph_dist_to_anchor"]))

        diag_summary["differentiation"] = {
            "n_queries_scored": len(graph_dist_true_anchor),
            "pool_size": int(args.pool),
            "k": int(args.k),
            "old_element_fallback_top5_jaccard_mean": float(np.mean(old_elem_jacc_top5)),
            "old_mean_pool_uma_true_anchor_cosine": (
                float(np.mean(mean_pool_cos_anchor)) if mean_pool_cos_anchor else None
            ),
            "crystal_graph_pool_pairwise_cosine_dist_mean": float(
                np.mean(pool_pairwise_graph_dist)
            ),
            "crystal_graph_true_vs_anchor_cosine_dist_mean": float(
                np.mean(graph_dist_true_anchor)
            ),
            "diverse_top5_non_anchor_dist_to_anchor_mean": float(
                np.mean(diverse_picked_dist_to_anchor)
            ),
            "oracle_closest_of_5_to_true_nearest_energy": float(
                np.mean(oracle_best_nearest5)
            ),
            "oracle_closest_of_5_to_true_diverse_graph": float(
                np.mean(oracle_best_diverse5)
            ),
        }

    diag_path = out_dir / "crystal_graph_diagnostics.json"
    diag_path.write_text(json.dumps(diag_summary, indent=2))
    print(json.dumps(diag_summary, indent=2), flush=True)
    print(f"wrote {diag_path}", flush=True)


if __name__ == "__main__":
    main()
