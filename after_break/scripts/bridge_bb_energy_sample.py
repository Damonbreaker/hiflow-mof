"""Ablation 19d Phase 3a: BB+energy bridge sampler (no AtomMOF DiT).

For each query energy ``e``:

1. Take a large energy-neighbor pool from the property cloud.
2. Re-rank by BB Jaccard (MOFid linkers/nodes, else element fallback) against
   the closest-energy neighbor's BB set (proxy for "same chemistry class").
3. Keep top-``k``, steer lattices toward ``e`` (critic or N+volume proxy).

This is the runnable AtomMOF-inspired path before wiring their DiT.

    python after_break/scripts/bridge_bb_energy_sample.py \\
        --cloud after_break/ablation_7_energy_cond/property_cloud_train.pt \\
        --bb-energy-index after_break/ablation_19d_atomflow/results/bb_energy_index.pt \\
        --query-csv data/odac_nle150/test.csv \\
        --output-dir after_break/ablation_19d_atomflow/results/bridge_k5_q200 \\
        --k 5 --max-queries 200 --same-n
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from after_break.property_cloud import PropertyCloud


def _load_steer_helpers():
    """Import steer helpers without requiring scripts/ as a package."""
    import importlib.util

    path = Path(__file__).resolve().parent / "steer_neighbor_to_energy.py"
    spec = importlib.util.spec_from_file_location("steer_neighbor_to_energy", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod._ProxyEnergy, mod._CriticEnergy, mod._steer_one


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def _bb_set(nodes: list[str], linkers: list[str], fallback: list[str]) -> set[str]:
    if nodes or linkers:
        return set(nodes) | set(linkers)
    return set(fallback)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cloud", required=True)
    parser.add_argument("--bb-energy-index", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--critic-run-dir", default="")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--pool", type=int, default=32, help="energy pool before BB re-rank")
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--steer-steps", type=int, default=40)
    parser.add_argument("--same-n", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cloud = PropertyCloud.load(args.cloud)
    index = torch.load(args.bb_energy_index, map_location="cpu", weights_only=False)
    cloud_idx = index["cloud_indices"].tolist()
    id_to_bb = {}
    for i, mid in enumerate(index["material_ids"]):
        id_to_bb[str(mid)] = {
            "nodes": index["nodes"][i],
            "linkers": index["linkers"][i],
            "fallback": index["fallback"][i],
            "cloud_index": int(cloud_idx[i]),
        }

    queries = pd.read_csv(args.query_csv)
    energy_col = next(
        (c for c in ("energy_total", "energy", "total_energy") if c in queries.columns),
        None,
    )
    if energy_col is None or "material_id" not in queries.columns:
        raise SystemExit("query CSV needs material_id and energy_total")

    device = torch.device(args.device)
    ProxyEnergy, CriticEnergy, steer_one = _load_steer_helpers()
    critic = None
    proxy = None
    if args.critic_run_dir:
        critic = CriticEnergy(args.critic_run_dir, device)
        print(f"critic: {critic.checkpoint}", flush=True)
    else:
        proxy = ProxyEnergy(cloud)
        print(f"proxy energy: E ≈ {proxy.a:.4f}*N + {proxy.b:.4f} (+vol)", flush=True)

    frac_out, types_out, lengths_out, angles_out, num_atoms_out = [], [], [], [], []
    jobs = []
    n_q = 0
    for row in queries.itertuples(index=False):
        if n_q >= int(args.max_queries):
            break
        qid = str(row.material_id)
        e_query = float(getattr(row, energy_col))
        true_n = int(getattr(row, "natoms", 0) or 0)
        same_n = true_n if args.same_n and true_n > 0 else None
        pool = cloud.nearest(
            e_query, k=int(args.pool), num_atoms=same_n, exclude_id=qid
        )
        if not pool and same_n is not None:
            pool = cloud.nearest(e_query, k=int(args.pool), exclude_id=qid)
        if not pool:
            continue

        # Anchor BB = closest energy neighbor that has an index entry.
        anchor_bb = None
        ranked = []
        for nidx in pool:
            geo = cloud.geometry(nidx)
            mid = str(geo["material_id"])
            bb = id_to_bb.get(mid)
            if bb is None:
                continue
            tags = _bb_set(bb["nodes"], bb["linkers"], bb["fallback"])
            if anchor_bb is None:
                anchor_bb = tags
            jac = _jaccard(anchor_bb, tags) if anchor_bb is not None else 0.0
            de = abs(float(geo["energy_total"]) - e_query)
            # Prefer chemistry match, then energy proximity.
            ranked.append((jac, -de, nidx, mid, jac, de))
        if not ranked:
            # Fall back to pure energy neighbors (no BB index hit).
            ranked = [
                (0.0, 0.0, nidx, cloud.geometry(nidx)["material_id"], 0.0, 0.0)
                for nidx in pool[: int(args.k)]
            ]
        ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
        chosen = ranked[: int(args.k)]

        n_q += 1
        for rank, (_jac_key, _de_key, nidx, mid, jac, de) in enumerate(chosen):
            geo = cloud.geometry(int(nidx))
            frac = geo["frac_coords"].numpy()
            types = geo["atom_types"].numpy()
            lengths = geo["lengths"].numpy()
            angles = geo["angles"].numpy()
            frac_s, len_s, ang_s, e0, e1 = steer_one(
                frac,
                types,
                lengths,
                angles,
                e_query,
                critic=critic,
                proxy=proxy,
                steps=int(args.steer_steps),
                lr_len=0.05,
                lr_ang=0.1,
                lr_frac=0.0,
                device=device,
            )
            frac_out.append(frac_s)
            types_out.append(types)
            lengths_out.append(len_s)
            angles_out.append(ang_s)
            num_atoms_out.append(int(geo["num_atoms"]))
            jobs.append(
                {
                    "query_id": qid,
                    "e_query": e_query,
                    "neighbor_id": mid,
                    "neighbor_rank": rank,
                    "bb_jaccard_to_anchor": float(jac),
                    "abs_de_neighbor": float(de),
                    "e_hat_start": e0,
                    "e_hat_end": e1,
                    "abs_err_start": abs(e0 - e_query),
                    "abs_err_end": abs(e1 - e_query),
                    "rule": "bb_energy_bridge_steer",
                }
            )
        if n_q % 20 == 0:
            print(f"bridge queries {n_q}/{args.max_queries}", flush=True)

    if not jobs:
        raise SystemExit("no bridge crystals")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "eval_setting": {
            "selection": {
                "rule": "bb_energy_bridge_steer",
                "k": int(args.k),
                "pool": int(args.pool),
                "steer_steps": int(args.steer_steps),
                "same_n": bool(args.same_n),
                "critic_run_dir": args.critic_run_dir or None,
                "n_queries": n_q,
                "n_crystals": len(jobs),
                "mean_abs_err_start": float(np.mean([j["abs_err_start"] for j in jobs])),
                "mean_abs_err_end": float(np.mean([j["abs_err_end"] for j in jobs])),
                "mean_bb_jaccard": float(
                    np.mean([j["bb_jaccard_to_anchor"] for j in jobs])
                ),
            }
        },
        "frac_coords": torch.as_tensor(np.concatenate(frac_out, axis=0), dtype=torch.float32),
        "num_atoms": torch.as_tensor(num_atoms_out, dtype=torch.long),
        "atom_types": torch.as_tensor(np.concatenate(types_out, axis=0), dtype=torch.long),
        "lengths": torch.as_tensor(np.stack(lengths_out, axis=0), dtype=torch.float32),
        "angles": torch.as_tensor(np.stack(angles_out, axis=0), dtype=torch.float32),
    }
    torch.save(payload, out_dir / "eval_gen.pt")
    (out_dir / "queries.json").write_text(json.dumps(jobs, indent=2))
    (out_dir / "bridge_summary.json").write_text(
        json.dumps(payload["eval_setting"]["selection"], indent=2)
    )
    sel = payload["eval_setting"]["selection"]
    print(
        f"wrote {len(jobs)} crystals  "
        f"mae |f-e| {sel['mean_abs_err_start']:.3f} → {sel['mean_abs_err_end']:.3f}  "
        f"mean BB Jaccard {sel['mean_bb_jaccard']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
