"""Generate crystals from a total-energy query via the property cloud.

Default: each query energy returns the k nearest training crystals.
``--pool-random``: build a same-N energy pool of size ``--pool-size``, then
draw ``k`` uniform samples (the true crystal can sit in that pool when
``--include-true`` is set and ``--true-cache`` provides its UMA graph).
Stage 2 reads the start crystal's UMA embedding; the flow blends its geometry
with the Stage 2 prediction. Query total energy conditions the prior/flow.

    python after_break/scripts/generate_property_cloud.py \
        --run-dir $ABL6_STAGE3_DIR --num-queries 8 --neighbors 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import hydra
import pandas as pd
import torch
from torch_geometric.data import Batch

from after_break.checkpoints import load_seq_flow_run
from after_break.property_cloud import PropertyCloud, blend_start
from diffcsp.common.data_utils import lattices_to_params_shape


def _ids(batch) -> list[str]:
    raw = getattr(batch, "material_id", None)
    n = int(batch.num_graphs)
    if raw is None:
        return [""] * n
    if isinstance(raw, str):
        return [raw]
    return [str(item) for item in raw]


@torch.no_grad()
def decode_chunk(
    model,
    data_list,
    neighbor_weight: float,
    ode_steps: int,
    query_energy: torch.Tensor | None = None,
    guidance_scale: float | None = None,
    type_weight: float | None = None,
    lattice_weight: float | None = None,
):
    batch = Batch.from_data_list(data_list).to(model.device)
    _, mu, _ = model.prior.encode(batch)
    cond = getattr(model.prior, "energy_cond", None)
    prop_emb = None
    if cond is not None:
        if query_energy is None:
            raise RuntimeError(
                "This prior conditions on total energy; pass query_energy"
            )
        prop_emb = cond(query_energy.to(model.device))
    predicted = model.prior.predict_sources(
        mu, num_atoms=batch.num_atoms, posterior=True, prop_emb=prop_emb
    )
    cemb = (
        mu
        if prop_emb is None
        else torch.cat([mu, prop_emb.to(dtype=mu.dtype, device=mu.device)], dim=-1)
    )
    cemb_null = None
    if guidance_scale is not None and prop_emb is not None:
        # Classifier-free null: same z, property slice zeroed (matches
        # seq_flow._cfg_keep_mask during training with cond_dropout > 0).
        cemb_null = torch.cat([mu, torch.zeros_like(prop_emb).to(mu)], dim=-1)
    pred_types = predicted["atom_types"]
    pred_lattice = predicted["lattice"]
    frac_rows, feat_rows, polar_rows, mat_rows = [], [], [], []
    offset = 0
    for i, n_tensor in enumerate(batch.num_atoms):
        n = int(n_tensor.item())
        blended = blend_start(
            model.flow,
            pred_types[offset : offset + n],
            pred_lattice.lengths[i],
            pred_lattice.angles[i],
            batch.atom_types[offset : offset + n],
            batch.lengths[i],
            batch.angles[i],
            batch.frac_coords[offset : offset + n],
            neighbor_weight,
            type_weight=type_weight,
            lattice_weight=lattice_weight,
        )
        frac_rows.append(blended["frac_coords"])
        feat_rows.append(blended["type_features"])
        polar_rows.append(blended["lattice_polar"])
        mat_rows.append(blended["lattice_mat"])
        offset += n
    lattice_rep = (
        torch.stack(polar_rows, dim=0)
        if model.flow.lattice_polar
        else torch.stack(mat_rows, dim=0)
    )
    final, _ = model.flow.sample(
        batch,
        N=ode_steps,
        init_lattice_rep=lattice_rep,
        init_atom_type_features=torch.cat(feat_rows, dim=0),
        init_frac_coords=torch.cat(frac_rows, dim=0),
        source_cemb=cemb,
        guide_factor=guidance_scale,
        source_cemb_null=cemb_null,
    )
    return final, _ids(batch), batch.num_atoms.detach().cpu()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--cloud", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--num-queries", type=int, default=8)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument(
        "--exclude-same-mof",
        action="store_true",
        help="The k neighbors are k different MOFs, never another frame of the query.",
    )
    parser.add_argument("--train-csv", default="", help="Train CSV with material_id and mof_name")
    parser.add_argument("--neighbor-weight", type=float, default=0.6)
    parser.add_argument(
        "--type-weight",
        type=float,
        default=-1.0,
        help="Blending sweep: neighbour weight for the composition only (-1 = --neighbor-weight).",
    )
    parser.add_argument(
        "--lattice-weight",
        type=float,
        default=-1.0,
        help="Blending sweep: neighbour weight for the lattice only (-1 = --neighbor-weight).",
    )
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--pool-random",
        action="store_true",
        help="Draw k starts uniformly from a same-N energy pool instead of top-k nearest.",
    )
    parser.add_argument(
        "--pool-size",
        type=int,
        default=50,
        help="Energy-pool size before random draw (pool-random mode).",
    )
    parser.add_argument(
        "--include-true",
        action="store_true",
        help="Insert the true query crystal into the pool (needs --true-cache).",
    )
    parser.add_argument(
        "--true-cache",
        default="",
        help="test.pt (or val.pt) with UMA-backed graphs for --include-true",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance gamma on the property slice (Ablation 20). "
        "1.0 = plain conditional sampling (Ablation 7 behaviour). The flow must "
        "have been trained with model.cond_dropout > 0.",
    )
    parser.add_argument(
        "--n-tol",
        type=int,
        default=-1,
        help="Ablation 20: restrict neighbours to |N - query natoms| <= n_tol "
        "(query CSV needs natoms). -1 = no atom-count filter (energy queries).",
    )
    parser.add_argument(
        "--exclude-same-parent",
        action="store_true",
        help="Like --exclude-same-mof, but also drops every variant of the "
        "query's parent MOF (families.parent_id) from the neighbours.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Baseline: write the retrieved neighbours themselves (no prior, no flow). "
        "Same queries, same neighbours, same files as a flow run.",
    )
    parser.add_argument(
        "--shuffle-condition",
        action="store_true",
        help="Ablation: retrieve with the true query energy but condition the prior and "
        "flow on another query's energy (permuted). Tests whether the flow reads the energy.",
    )
    parser.add_argument(
        "--retrieve-by",
        choices=("energy", "recipe"),
        default="energy",
        help="Ablation 26: recipe = topology/metal/linker match (needs recipe fields "
        "on the cloud and topology/metal_key/linker_set on the query CSV).",
    )
    parser.add_argument(
        "--require-same-topo",
        action="store_true",
        help="With --retrieve-by recipe, only keep same-topology neighbours.",
    )
    args = parser.parse_args()
    if args.exclude_same_parent:
        args.exclude_same_mof = True
    if args.retrieve_by == "recipe" and not args.exclude_same_mof:
        raise SystemExit("--retrieve-by recipe requires --exclude-same-mof or --exclude-same-parent")
    guidance = None if abs(float(args.guidance_scale) - 1.0) < 1e-6 else float(args.guidance_scale)
    group_fn = None
    if args.exclude_same_parent:
        from after_break.families import parent_id as group_fn
    if args.n_tol >= 0 and args.pool_random:
        raise SystemExit("--n-tol is for the nearest/--exclude-same-mof paths")
    if args.num_queries < 1 or args.neighbors < 1:
        raise SystemExit("--num-queries and --neighbors must be positive")
    if args.pool_random and args.pool_size < args.neighbors:
        raise SystemExit("--pool-size must be >= --neighbors")
    if args.include_true and not args.pool_random:
        raise SystemExit("--include-true requires --pool-random")
    if args.include_true and not args.true_cache:
        raise SystemExit("--include-true requires --true-cache")
    if args.exclude_same_mof and args.pool_random:
        raise SystemExit("--exclude-same-mof is not supported with --pool-random")

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    run_dir = Path(args.run_dir).resolve()
    model, cfg, ckpt = load_seq_flow_run(run_dir, device)
    print(f"Part B checkpoint: {ckpt}")
    cloud = PropertyCloud.load(args.cloud)
    header = pd.read_csv(args.query_csv, nrows=0).columns.tolist()
    query_cols = ["material_id", "energy_total"]
    if "natoms" in header:
        query_cols.append("natoms")
    # Optional: retrieve by DFT energy (or any other scalar) while conditioning on energy_total.
    # Used by Ablation 20 "beats neighbour" runs: energy-nearest start + uptake condition.
    if "retrieval_energy" in header:
        query_cols.append("retrieval_energy")
    if args.exclude_same_mof:
        query_cols.append("mof_name")
        if not args.train_csv:
            raise SystemExit("--exclude-same-mof needs --train-csv")
        train_frame = pd.read_csv(args.train_csv, usecols=["material_id", "mof_name"])
        train_mof = {
            str(material_id): str(name)
            for material_id, name in zip(train_frame["material_id"], train_frame["mof_name"])
        }
        cloud.mof_names = [train_mof.get(material_id, "") for material_id in cloud.material_ids]
        missing = [mid for mid, name in zip(cloud.material_ids, cloud.mof_names) if not name]
        if missing:
            raise SystemExit(f"{args.train_csv} has no mof_name for {missing[:3]}")
    if args.retrieve_by == "recipe":
        for col in ("topology", "metal_key", "linker_set"):
            if col not in header:
                raise SystemExit(
                    f"--retrieve-by recipe needs '{col}' on the query CSV "
                    "(run attach_query_recipes.py)"
                )
            query_cols.append(col)
        if not cloud.has_recipe:
            raise SystemExit(
                f"cloud {args.cloud} has no recipe fields; rebuild with build_recipe_cloud.py"
            )
    queries = pd.read_csv(args.query_csv, usecols=query_cols).head(args.num_queries)
    if len(queries) < args.num_queries:
        raise SystemExit(
            f"{args.query_csv} has {len(queries)} rows, need {args.num_queries}"
        )

    cfg.data.datamodule.batch_size.train = args.batch_size
    dm = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    dm.setup("fit")
    train_dataset = dm.train_dataset
    true_dataset = None
    true_by_id: dict[str, int] = {}
    true_n_by_id: dict[str, int] = {}
    if args.include_true:
        true_path = Path(args.true_cache).resolve()
        if not true_path.is_file():
            raise SystemExit(f"missing --true-cache {true_path}")
        from omegaconf import OmegaConf

        test_cfg = OmegaConf.create(
            OmegaConf.to_container(cfg.data.datamodule.datasets.test[0], resolve=True)
        )
        test_cfg.save_path = str(true_path)
        # Keep the CSV path if present; embeddings come from JOINT_UMA_EMBED_TEST.
        true_dataset = hydra.utils.instantiate(test_cfg, _recursive_=False)
        for index, row in enumerate(true_dataset.cached_data):
            material_id = str(row["mp_id"])
            true_by_id[material_id] = index
            true_n_by_id[material_id] = int(row["graph_arrays"][6])

    rng = torch.Generator().manual_seed(int(args.seed))
    jobs = []
    for row in queries.itertuples(index=False):
        query_id = str(row.material_id)
        query_energy = float(row.energy_total)  # flow / prior condition
        retrieval_key = float(getattr(row, "retrieval_energy", query_energy))
        if args.pool_random:
            num_atoms = true_n_by_id.get(query_id)
            if num_atoms is None and hasattr(row, "natoms"):
                num_atoms = int(row.natoms)
            if num_atoms is None:
                raise SystemExit(
                    f"pool-random needs same-N: put natoms on {args.query_csv} "
                    "or pass --include-true --true-cache"
                )
            pool = cloud.energy_pool(
                retrieval_key,
                args.pool_size,
                num_atoms=int(num_atoms),
                exclude_id=None,
            )
            # Mixed pool: cloud indices as ("cloud", idx) and optional true.
            slots: list[tuple[str, int]] = [("cloud", index) for index in pool]
            if args.include_true:
                if query_id not in true_by_id:
                    raise SystemExit(f"true cache has no {query_id}")
                slots.append(("true", true_by_id[query_id]))
            if len(slots) < args.neighbors:
                raise SystemExit(
                    f"pool for {query_id} has {len(slots)} slots, need {args.neighbors}"
                )
            order = torch.randperm(len(slots), generator=rng).tolist()
            picks = [slots[i] for i in order[: args.neighbors]]
            for kind, index in picks:
                if kind == "cloud":
                    geo = cloud.geometry(index)
                    jobs.append(
                        {
                            "query_id": query_id,
                            "query_energy": query_energy,
                            "source": "cloud",
                            "neighbor_index": index,
                            "neighbor_id": geo["material_id"],
                            "neighbor_energy": float(geo["energy_total"]),
                            "neighbor_n": int(geo["num_atoms"]),
                            "is_true": geo["material_id"] == query_id,
                        }
                    )
                else:
                    jobs.append(
                        {
                            "query_id": query_id,
                            "query_energy": query_energy,
                            "source": "true",
                            "neighbor_index": index,
                            "neighbor_id": query_id,
                            "neighbor_energy": query_energy,
                            "neighbor_n": int(true_n_by_id[query_id]),
                            "is_true": True,
                        }
                    )
        elif args.exclude_same_mof:
            if args.retrieve_by == "recipe":
                hits = cloud.nearest_recipe_diverse(
                    str(row.topology),
                    str(row.metal_key),
                    str(row.linker_set),
                    args.neighbors,
                    str(row.mof_name),
                    energy=retrieval_key,
                    num_atoms=int(row.natoms) if args.n_tol >= 0 else None,
                    n_tol=max(args.n_tol, 0),
                    group_fn=group_fn,
                    require_same_topo=bool(args.require_same_topo),
                )
            else:
                hits = cloud.nearest_diverse(
                    retrieval_key,
                    args.neighbors,
                    str(row.mof_name),
                    num_atoms=int(row.natoms) if args.n_tol >= 0 else None,
                    n_tol=max(args.n_tol, 0),
                    group_fn=group_fn,
                )
            if len(hits) < args.neighbors:
                raise SystemExit(
                    f"cloud returned {len(hits)} crystals for {query_id}"
                )
            for index in hits:
                geo = cloud.geometry(index)
                jobs.append(
                    {
                        "query_id": query_id,
                        "query_energy": query_energy,
                        "source": "cloud",
                        "neighbor_index": index,
                        "neighbor_id": geo["material_id"],
                        "neighbor_energy": float(geo["energy_total"]),
                        "neighbor_n": int(geo["num_atoms"]),
                        "is_true": False,
                        "query_mof": str(row.mof_name),
                        "query_natoms": (
                            int(row.natoms) if hasattr(row, "natoms") else None
                        ),
                        "retrieve_by": args.retrieve_by,
                    }
                )
        else:
            hits = cloud.nearest(retrieval_key, args.neighbors)
            if len(hits) < args.neighbors:
                raise SystemExit(
                    f"cloud returned {len(hits)} crystals for {query_id}"
                )
            for index in hits:
                geo = cloud.geometry(index)
                jobs.append(
                    {
                        "query_id": query_id,
                        "query_energy": query_energy,
                        "source": "cloud",
                        "neighbor_index": index,
                        "neighbor_id": geo["material_id"],
                        "neighbor_energy": float(geo["energy_total"]),
                        "neighbor_n": int(geo["num_atoms"]),
                        "is_true": False,
                    }
                )
    print(f"queries={args.num_queries}  crystals={len(jobs)}")
    if args.pool_random:
        n_true = sum(1 for item in jobs if item.get("is_true"))
        print(
            f"pool_random pool_size={args.pool_size}  "
            f"include_true={args.include_true}  true_starts={n_true}/{len(jobs)}"
        )

    if args.shuffle_condition:
        perm_rng = torch.Generator().manual_seed(int(args.seed) + 17)
        qids = list(dict.fromkeys(item["query_id"] for item in jobs))
        energy_of = {item["query_id"]: item["query_energy"] for item in jobs}
        order = torch.randperm(len(qids), generator=perm_rng).tolist()
        cond_of = {q: energy_of[qids[order[i]]] for i, q in enumerate(qids)}
        for item in jobs:
            item["cond_energy"] = cond_of[item["query_id"]]

    train_row_by_id = {
        str(row["mp_id"]): i for i, row in enumerate(train_dataset.cached_data)
    }

    def _load_start(item: dict):
        if item["source"] == "true":
            assert true_dataset is not None
            return true_dataset[int(item["neighbor_index"])]
        # Cloud index != dataset index when the cloud is label-filtered (Ablation 20).
        index = train_row_by_id.get(str(item["neighbor_id"]), int(item["neighbor_index"]))
        return train_dataset[index]

    finals = []
    start = time.time()
    done = 0
    ret_params: list[tuple[torch.Tensor, torch.Tensor]] = []
    while done < len(jobs):
        chunk = jobs[done : done + args.batch_size]
        if args.retrieval_only:
            rows = []
            for item in chunk:
                if item["source"] != "cloud":
                    raise SystemExit("--retrieval-only supports cloud neighbours only")
                geo = cloud.geometry(int(item["neighbor_index"]))
                n = int(geo["num_atoms"])
                rows.append(
                    {
                        "num_atoms": torch.tensor([n]),
                        "atom_types": geo["atom_types"].view(-1).long(),
                        "frac_coords": geo["frac_coords"].view(-1, 3).float(),
                    }
                )
                ret_params.append(
                    (geo["lengths"].view(1, 3).float(), geo["angles"].view(1, 3).float())
                )
                item["loaded_id"] = item["neighbor_id"]
                item["decoded_n"] = n
            finals.append(
                {key: torch.cat([r[key] for r in rows], dim=0) for key in rows[0]}
            )
            done += len(chunk)
            continue
        data_list = [_load_start(item) for item in chunk]
        energies = torch.tensor(
            [item.get("cond_energy", item["query_energy"]) for item in chunk],
            dtype=torch.float32,
        )
        final, ids, counts = decode_chunk(
            model,
            data_list,
            args.neighbor_weight,
            args.ode_steps,
            query_energy=energies,
            guidance_scale=guidance,
            type_weight=None if args.type_weight < 0 else float(args.type_weight),
            lattice_weight=None if args.lattice_weight < 0 else float(args.lattice_weight),
        )
        finals.append({key: value.detach().cpu() for key, value in final.items()})
        for item, material_id, count in zip(chunk, ids, counts.tolist()):
            item["loaded_id"] = material_id
            item["decoded_n"] = int(count)
        done += len(chunk)
        print(f"decoded {done}/{len(jobs)}", flush=True)
    elapsed = time.time() - start

    if args.retrieval_only:
        final = {
            key: torch.cat([item[key] for item in finals], dim=0)
            for key in ("num_atoms", "atom_types", "frac_coords")
        }
        lengths = torch.cat([p[0] for p in ret_params], dim=0)
        angles = torch.cat([p[1] for p in ret_params], dim=0)
    else:
        final = {
            key: torch.cat([item[key] for item in finals], dim=0)
            for key in ("num_atoms", "atom_types", "frac_coords", "lattices")
        }
        lengths, angles = lattices_to_params_shape(final["lattices"])
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else run_dir / f"generated_property_k{args.neighbors}_q{args.num_queries}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "eval_setting": {
                "neighbors": args.neighbors,
                "neighbor_weight": args.neighbor_weight,
                "type_weight": None if args.type_weight < 0 else float(args.type_weight),
                "lattice_weight": None if args.lattice_weight < 0 else float(args.lattice_weight),
                "ode_steps": args.ode_steps,
                "num_queries": args.num_queries,
                "checkpoint": str(ckpt),
                "pool_random": bool(args.pool_random),
                "pool_size": int(args.pool_size) if args.pool_random else None,
                "include_true": bool(args.include_true),
                "guidance_scale": float(args.guidance_scale),
                "n_tol": int(args.n_tol),
                "exclude_same_parent": bool(args.exclude_same_parent),
                "retrieval_only": bool(args.retrieval_only),
                "shuffle_condition": bool(args.shuffle_condition),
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
    print(f"wrote {len(jobs)} crystals to {out_dir} in {elapsed:.0f}s")


if __name__ == "__main__":
    main()
