"""Ablation 19d climax (runnable): BB+energy neighbors → Stage-3 atomistic flow.

Same decoder path as ``generate_property_cloud.py``, but neighbor starts are
chosen like the bridge: energy pool → re-rank by BB Jaccard (MOFid nodes/linkers,
else composition fallback). This is the AtomMOF-inspired story on *our* trained
atom flow (Ablation-7 Stage 3), without requiring their DiT yet.

    python after_break/scripts/generate_bb_energy_flow.py \\
        --run-dir $ABL7_STAGE3_DIR \\
        --cloud $ABL7_CLOUD \\
        --bb-energy-index after_break/ablation_19d_atomflow/results/bb_energy_index.pt \\
        --query-csv data/odac_nle150/test.csv \\
        --num-queries 200 --neighbors 5 --same-n \\
        --output-dir after_break/ablation_19d_atomflow/results/bb_flow_k5_q200
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hydra
import pandas as pd
import torch

from after_break.checkpoints import load_seq_flow_run
from after_break.property_cloud import PropertyCloud
from diffcsp.common.data_utils import lattices_to_params_shape


def _load_decode_chunk():
    import importlib.util

    path = Path(__file__).resolve().parent / "generate_property_cloud.py"
    spec = importlib.util.spec_from_file_location("generate_property_cloud", path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decode_chunk


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(len(a & b) / len(a | b))


def _bb_set(nodes, linkers, fallback) -> set[str]:
    if nodes or linkers:
        return set(nodes) | set(linkers)
    return set(fallback or [])


def _pick_bb_neighbors(
    cloud: PropertyCloud,
    id_to_bb: dict,
    e_query: float,
    query_id: str,
    k: int,
    pool: int,
    same_n: int | None,
) -> list[dict]:
    hits = cloud.nearest(e_query, k=pool, num_atoms=same_n, exclude_id=query_id)
    if not hits and same_n is not None:
        hits = cloud.nearest(e_query, k=pool, exclude_id=query_id)
    if not hits:
        return []

    anchor_bb = None
    ranked = []
    for nidx in hits:
        geo = cloud.geometry(nidx)
        mid = str(geo["material_id"])
        bb = id_to_bb.get(mid)
        if bb is None:
            continue
        tags = _bb_set(bb["nodes"], bb["linkers"], bb["fallback"])
        if anchor_bb is None:
            anchor_bb = tags
        jac = _jaccard(anchor_bb, tags)
        de = abs(float(geo["energy_total"]) - e_query)
        ranked.append((jac, -de, int(nidx), mid, jac, de, int(geo["num_atoms"])))
    if not ranked:
        for nidx in hits[:k]:
            geo = cloud.geometry(nidx)
            ranked.append(
                (
                    0.0,
                    0.0,
                    int(nidx),
                    str(geo["material_id"]),
                    0.0,
                    abs(float(geo["energy_total"]) - e_query),
                    int(geo["num_atoms"]),
                )
            )
    ranked.sort(key=lambda t: (t[0], t[1]), reverse=True)
    out = []
    for rank, (_jk, _dk, nidx, mid, jac, de, n_atoms) in enumerate(ranked[:k]):
        out.append(
            {
                "query_id": query_id,
                "query_energy": e_query,
                "source": "cloud",
                "neighbor_index": nidx,
                "neighbor_id": mid,
                "neighbor_energy": float(cloud.geometry(nidx)["energy_total"]),
                "neighbor_n": n_atoms,
                "neighbor_rank": rank,
                "bb_jaccard_to_anchor": float(jac),
                "abs_de_neighbor": float(de),
                "is_true": False,
                "rule": "bb_energy_flow",
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True, help="Ablation-7 Stage-3 run dir")
    parser.add_argument("--cloud", required=True)
    parser.add_argument("--bb-energy-index", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--pool", type=int, default=32)
    parser.add_argument("--neighbor-weight", type=float, default=0.6)
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--same-n", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(int(args.seed))

    decode_chunk = _load_decode_chunk()
    run_dir = Path(args.run_dir).resolve()
    model, cfg, ckpt = load_seq_flow_run(run_dir, device)
    print(f"Stage-3 checkpoint: {ckpt}", flush=True)

    cloud = PropertyCloud.load(args.cloud)
    index = torch.load(args.bb_energy_index, map_location="cpu", weights_only=False)
    n_index = len(index["energy"])
    if n_index < 100:
        raise SystemExit(
            f"bb_energy_index looks empty/broken (n={n_index}). Rebuild with "
            "build_bb_energy_index.py before BB-flow."
        )
    id_to_bb = {}
    for i, mid in enumerate(index["material_ids"]):
        id_to_bb[str(mid)] = {
            "nodes": index["nodes"][i],
            "linkers": index["linkers"][i],
            "fallback": index["fallback"][i],
        }
    print(f"bb index n={n_index}  mofid_ok={index.get('n_mofid_ok')}", flush=True)

    header = pd.read_csv(args.query_csv, nrows=0).columns.tolist()
    cols = ["material_id", "energy_total"]
    if "natoms" in header:
        cols.append("natoms")
    queries = pd.read_csv(args.query_csv, usecols=cols).head(args.num_queries)
    if len(queries) < args.num_queries:
        raise SystemExit(f"{args.query_csv} has {len(queries)} rows, need {args.num_queries}")

    cfg.data.datamodule.batch_size.train = args.batch_size
    dm = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    dm.setup("fit")
    train_dataset = dm.train_dataset

    jobs: list[dict] = []
    for row in queries.itertuples(index=False):
        qid = str(row.material_id)
        e_query = float(row.energy_total)
        true_n = int(getattr(row, "natoms", 0) or 0)
        same_n = true_n if args.same_n and true_n > 0 else None
        picks = _pick_bb_neighbors(
            cloud, id_to_bb, e_query, qid, args.neighbors, args.pool, same_n
        )
        if len(picks) < args.neighbors:
            print(f"WARN {qid}: only {len(picks)} BB neighbors", flush=True)
        jobs.extend(picks)
    if not jobs:
        raise SystemExit("no BB-flow jobs")
    mean_jac = sum(j["bb_jaccard_to_anchor"] for j in jobs) / len(jobs)
    print(
        f"queries={args.num_queries} crystals={len(jobs)} mean_bb_jaccard={mean_jac:.3f}",
        flush=True,
    )

    # Hard gate: cloud index must address the same train cache Stage-3 was built on.
    n_train = len(train_dataset)
    if len(cloud) != n_train:
        raise SystemExit(
            f"cloud len={len(cloud)} != train_dataset len={n_train}; "
            "rebuild property_cloud_train.pt from this Stage-3 datamodule"
        )
    probe = train_dataset[0]
    probe_id = getattr(probe, "material_id", None)
    if probe_id is not None and str(probe_id) != str(cloud.material_ids[0]):
        raise SystemExit(
            f"train[0]={probe_id} != cloud[0]={cloud.material_ids[0]}; "
            "index/cloud/cache order mismatch — aborting to avoid wrong starts"
        )

    finals = []
    start = time.time()
    done = 0
    n_id_mismatch = 0
    while done < len(jobs):
        chunk = jobs[done : done + args.batch_size]
        data_list = []
        for item in chunk:
            idx = int(item["neighbor_index"])
            if idx < 0 or idx >= n_train:
                raise SystemExit(f"neighbor_index {idx} out of range [0,{n_train})")
            data = train_dataset[idx]
            mid = getattr(data, "material_id", None)
            if mid is not None and str(mid) != str(item["neighbor_id"]):
                n_id_mismatch += 1
                raise SystemExit(
                    f"ID mismatch at index {idx}: dataset={mid} "
                    f"expected neighbor_id={item['neighbor_id']}"
                )
            data_list.append(data)
        energies = torch.tensor(
            [item["query_energy"] for item in chunk], dtype=torch.float32
        )
        final, ids, counts = decode_chunk(
            model,
            data_list,
            args.neighbor_weight,
            args.ode_steps,
            query_energy=energies,
        )
        finals.append({key: value.detach().cpu() for key, value in final.items()})
        for item, material_id, count in zip(chunk, ids, counts.tolist()):
            item["loaded_id"] = material_id
            item["decoded_n"] = int(count)
            # Batch material_id can be flaky; hard gate is the pre-load check above.
            if material_id and str(material_id) != str(item["neighbor_id"]):
                n_id_mismatch += 1
        done += len(chunk)
        print(f"decoded {done}/{len(jobs)}", flush=True)
    if n_id_mismatch:
        print(
            f"WARN: {n_id_mismatch} decode-time material_id mismatches "
            "(pre-load checks passed; continuing)",
            flush=True,
        )
    elapsed = time.time() - start

    final = {
        key: torch.cat([item[key] for item in finals], dim=0)
        for key in ("num_atoms", "atom_types", "frac_coords", "lattices")
    }
    lengths, angles = lattices_to_params_shape(final["lattices"])
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "eval_setting": {
                "rule": "bb_energy_flow",
                "neighbors": args.neighbors,
                "pool": args.pool,
                "neighbor_weight": args.neighbor_weight,
                "ode_steps": args.ode_steps,
                "num_queries": args.num_queries,
                "same_n": bool(args.same_n),
                "checkpoint": str(ckpt),
                "bb_energy_index": str(Path(args.bb_energy_index).resolve()),
                "mean_bb_jaccard": float(mean_jac),
                "energy_condition": (
                    "query_energy_total"
                    if getattr(model.prior, "energy_cond", None) is not None
                    else "none"
                ),
            },
            "frac_coords": final["frac_coords"],
            "num_atoms": final["num_atoms"],
            "atom_types": final["atom_types"],
            "lengths": lengths,
            "angles": angles,
            "time": elapsed,
        },
        out_dir / "eval_gen.pt",
    )
    (out_dir / "queries.json").write_text(json.dumps(jobs, indent=2))
    (out_dir / "bb_flow_summary.json").write_text(
        json.dumps(
            {
                "n_crystals": len(jobs),
                "mean_bb_jaccard": float(mean_jac),
                "checkpoint": str(ckpt),
            },
            indent=2,
        )
    )
    print(f"wrote {len(jobs)} crystals to {out_dir} in {elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    main()
