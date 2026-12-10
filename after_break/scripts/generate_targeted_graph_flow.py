"""Ablation 19 Climax v2: Crystal-Graph Differentiation + Energy-Gradient Targeting → Atom Flow.

End-to-end honest inverse-design pipeline (zero true-CIF access):
  1. Diverse + compatibility-scored crystal-graph retrieval from the same-N
     energy pool using ``crystal_graph_index.pt`` (fixes ``mean_bb_jaccard=1.0``
     clone collapse).
  2. Live ``uma-s-1p2`` crystal-graph energy gradient ascent / targeting on
     ``-0.5 * (E_UMA(G) - e_query)^2`` (barrier-protected damped Gauss-Newton /
     Polyak steps on coordinates + cell strain) + live ``[N, 384]`` ``l0_l1_l2``
     UMA node re-extraction on the targeted crystal graph ``G_target``.
  3. Stage-3 atomistic conditional flow (``UMASequentialFlow``, 100 ODE steps)
     from ``G_target`` (+ optional val-gated latent energy ascent).
  4. Live ``uma-s-1p2`` energy fidelity evaluation on every generated crystal
     ``G_hat`` and honest top-1 per-query selection by ``|E_UMA(G_hat) - e_query|``.

Writes three ``eval_gen.pt`` directories under ``--results-root``:
  - ``targeted_pre_flow_k{K}_q{Q}/``          (1000 targeted crystal graphs pre-ODE)
  - ``graph_target_flow_k{K}_q{Q}/``          (1000 targeted + Stage-3 flowed crystals)
  - ``graph_target_flow_top1_uma_q{Q}/``      (200 honest UMA-ranked top-1 crystals)
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections import defaultdict
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch

from after_break.checkpoints import load_seq_flow_run
from after_break.crystal_graph_utils import (
    GraphWhitener,
    UMACrystalGraphTargeter,
    cellpar_to_matrix,
    select_diverse_crystal_graphs,
    structural_graph_descriptor,
    uma_role_graph_descriptor,
)
from after_break.graph_energy_ascent import load_graph_energy_ascent_bundle
from after_break.property_cloud import PropertyCloud, blend_start
from after_break.type_align import align_types_to_target
from aligned_pipeline.lattice_bridge import physical_lattice_to_flow_polar
from diffcsp.common.data_utils import lattices_to_params_shape


def _blend_start_split_weights(
    flow,
    pred_types: torch.Tensor,
    pred_lengths: torch.Tensor,
    pred_angles: torch.Tensor,
    true_types: torch.Tensor,
    true_lengths: torch.Tensor,
    true_angles: torch.Tensor,
    true_frac: torch.Tensor,
    coord_lattice_weight: float,
    type_neighbor_weight: float,
) -> dict[str, torch.Tensor]:
    if abs(coord_lattice_weight - type_neighbor_weight) < 1e-6:
        return blend_start(
            flow,
            pred_types,
            pred_lengths,
            pred_angles,
            true_types,
            true_lengths,
            true_angles,
            true_frac,
            coord_lattice_weight,
        )
    base = blend_start(
        flow,
        pred_types,
        pred_lengths,
        pred_angles,
        true_types,
        true_lengths,
        true_angles,
        true_frac,
        coord_lattice_weight,
    )
    n = int(true_types.numel())
    counts = torch.tensor([n], device=pred_types.device, dtype=torch.long)
    aligned = align_types_to_target(pred_types, true_types.to(pred_types.device), counts)
    wt = float(type_neighbor_weight)
    base["type_features"] = (
        wt * flow.type_encoding(true_types.to(pred_types.device)).float()
        + (1.0 - wt) * flow.type_encoding(aligned).float()
    )
    return base


@torch.no_grad()
def _decode_targeted_chunk(
    model,
    data_list: list,
    *,
    coord_lattice_weight: float,
    type_neighbor_weight: float,
    ode_steps: int,
    query_energy: torch.Tensor,
    nbr_energy: torch.Tensor,
    psi_chunk: torch.Tensor | None,
    ascent_bundle: dict | None,
):
    batch = Batch.from_data_list(data_list).to(model.device)
    _, mu, _ = model.prior.encode(batch)
    if (
        ascent_bundle is not None
        and ascent_bundle.get("use_latent_ascent")
        and psi_chunk is not None
    ):
        mu = ascent_bundle["ascent"].ascend(
            mu,
            psi_chunk.to(mu.device),
            query_energy.to(mu.device),
            nbr_energy.to(mu.device),
            batch.num_atoms,
            create_graph=False,
        )

    cond = getattr(model.prior, "energy_cond", None)
    prop_emb = None
    if cond is not None:
        prop_emb = cond(query_energy.to(model.device))
    predicted = model.prior.predict_sources(
        mu, num_atoms=batch.num_atoms, posterior=True, prop_emb=prop_emb
    )
    cemb = (
        mu
        if prop_emb is None
        else torch.cat([mu, prop_emb.to(dtype=mu.dtype, device=mu.device)], dim=-1)
    )
    pred_types = predicted["atom_types"]
    pred_lattice = predicted["lattice"]
    frac_rows, feat_rows, polar_rows, mat_rows = [], [], [], []
    offset = 0
    for i, n_tensor in enumerate(batch.num_atoms):
        n = int(n_tensor.item())
        blended = _blend_start_split_weights(
            model.flow,
            pred_types[offset : offset + n],
            pred_lattice.lengths[i],
            pred_lattice.angles[i],
            batch.atom_types[offset : offset + n],
            batch.lengths[i],
            batch.angles[i],
            batch.frac_coords[offset : offset + n],
            coord_lattice_weight=coord_lattice_weight,
            type_neighbor_weight=type_neighbor_weight,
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
    )
    return final, batch.num_atoms.detach().cpu()


def _parse_sweep(spec: str, cw: float, tw: float) -> list[tuple[float, float]]:
    """``"1.0:1.0,0.8:1.0,0.6:0.6"`` -> [(coord/lattice weight, type weight), ...]."""
    if not spec.strip():
        return [(float(cw), float(tw))]
    out: list[tuple[float, float]] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        a, b = tok.split(":", 1) if ":" in tok else (tok, tok)
        pair = (float(a), float(b))
        for v in pair:
            if not 0.0 <= v <= 1.0:
                raise SystemExit(f"--sweep weight {v} outside [0, 1] in '{tok}'")
        out.append(pair)
    if not out:
        raise SystemExit(f"--sweep '{spec}' contains no configs")
    return out


def _spans(counts: np.ndarray) -> list[tuple[int, int]]:
    out, off = [], 0
    for c in counts.tolist():
        out.append((off, off + int(c)))
        off += int(c)
    return out


def _min_image_rms_A(frac_a: np.ndarray, frac_b: np.ndarray, cell: np.ndarray) -> float:
    d = np.asarray(frac_a, dtype=np.float64) - np.asarray(frac_b, dtype=np.float64)
    d -= np.round(d)
    cart = d @ np.asarray(cell, dtype=np.float64)
    return float(np.sqrt(np.mean(np.sum(cart * cart, axis=1))))


def _finite_stats(values) -> tuple[float, float]:
    arr = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(np.median(arr))


def _best_per_query(jobs: list[dict], key: str) -> list[int]:
    """Index of the smallest ``jobs[j][key]`` per query (honest: no true structure)."""
    by_q: dict[str, list[int]] = defaultdict(list)
    order: list[str] = []
    for j, item in enumerate(jobs):
        qid = str(item["query_id"])
        if qid not in by_q:
            order.append(qid)
        by_q[qid].append(j)
    return [min(by_q[q], key=lambda j: jobs[j][key]) for q in order]


def _save_crystals(path: Path, setting: dict, crystals: list[dict], time_s: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "eval_setting": setting,
            "frac_coords": torch.as_tensor(
                np.concatenate([np.asarray(c["frac"]) for c in crystals], axis=0),
                dtype=torch.float32,
            ),
            "num_atoms": torch.as_tensor(
                [int(np.asarray(c["types"]).shape[0]) for c in crystals], dtype=torch.long
            ),
            "atom_types": torch.as_tensor(
                np.concatenate([np.asarray(c["types"]).reshape(-1) for c in crystals], axis=0),
                dtype=torch.long,
            ),
            "lengths": torch.as_tensor(
                np.stack([np.asarray(c["lengths"]) for c in crystals], axis=0),
                dtype=torch.float32,
            ),
            "angles": torch.as_tensor(
                np.stack([np.asarray(c["angles"]) for c in crystals], axis=0),
                dtype=torch.float32,
            ),
            "time": float(time_s),
        },
        path,
    )


def _save_top1(
    out_dir: Path,
    jobs: list[dict],
    crystals: list[dict],
    err_key: str,
    setting: dict,
    time_s: float,
) -> tuple[float, float, float]:
    """Honest per-query top-1 by ``jobs[j][err_key]``. Returns (mae, median, mae/atom)."""
    chosen = _best_per_query(jobs, err_key)
    recs = []
    for j in chosen:
        rec = dict(jobs[j])
        rec["selected_from_k"] = sum(
            1 for it in jobs if it["query_id"] == jobs[j]["query_id"]
        )
        rec["selection_rule"] = "min_abs_uma_energy_error"
        recs.append(rec)
    errs = [r[err_key] for r in recs if np.isfinite(r[err_key])]
    per_atom = [
        r[err_key] / max(int(len(crystals[chosen[i]]["types"])), 1)
        for i, r in enumerate(recs)
        if np.isfinite(r[err_key])
    ]
    mae = float(np.mean(errs)) if errs else float("nan")
    med = float(np.median(errs)) if errs else float("nan")
    mae_pa = float(np.mean(per_atom)) if per_atom else float("nan")
    _save_crystals(
        out_dir / "eval_gen.pt",
        {**setting, "n_crystals": len(chosen), "top1_error_key": err_key},
        [crystals[j] for j in chosen],
        time_s,
    )
    (out_dir / "queries.json").write_text(json.dumps(recs, indent=2))
    return mae, med, mae_pa


def _psi_row(whitener, types_np: np.ndarray, st: dict) -> torch.Tensor:
    s_t = torch.from_numpy(
        structural_graph_descriptor(types_np, st["frac_coords"], st["lengths"], st["angles"])
    ).unsqueeze(0)
    u_t = (
        torch.from_numpy(
            uma_role_graph_descriptor(st["uma_node_features"], types_np)
        ).unsqueeze(0)
        if whitener.uma_mean is not None
        else None
    )
    return whitener.transform(s_t, u_t).squeeze(0)


def _apply_target_fields(item: dict, res: dict) -> None:
    item["e_uma_nbr"] = res["e_uma_start"]
    item["e_uma_targeted"] = res["e_uma_end"]
    item["abs_err_uma_nbr"] = res["abs_err_start"]
    item["abs_err_uma_targeted"] = res["abs_err_end"]
    item["dmin_targeted"] = res["dmin_end"]
    item["target_accepted_steps"] = res["n_accepted_steps"]


def _states_from_pre_flow(pre_dir: Path, jobs: list[dict], targeter) -> list[dict]:
    """Rebuild targeted states from a finished run's ``targeted_pre_flow_*`` dir.

    Skips the slow live targeting. Node features are re-extracted with the same
    frozen backbone. Every (query_id, neighbor_id) of ``jobs`` must be present.
    """
    d = torch.load(Path(pre_dir) / "eval_gen.pt", map_location="cpu", weights_only=False)
    items = json.loads((Path(pre_dir) / "queries.json").read_text())
    n_at = d["num_atoms"].long().view(-1).numpy()
    if len(items) != n_at.shape[0]:
        raise SystemExit(
            f"reuse: queries.json has {len(items)} rows but eval_gen.pt has {n_at.shape[0]}"
        )
    offs = np.concatenate([[0], np.cumsum(n_at)])
    index = {(str(it["query_id"]), str(it["neighbor_id"])): i for i, it in enumerate(items)}
    frac = d["frac_coords"].numpy().astype(np.float64)
    types = d["atom_types"].numpy().astype(np.int64)
    lengths = d["lengths"].numpy().astype(np.float64)
    angles = d["angles"].numpy().astype(np.float64)
    states: list[dict] = []
    for job in jobs:
        key = (str(job["query_id"]), str(job["neighbor_id"]))
        if key not in index:
            raise SystemExit(
                f"reuse: {key} not in {pre_dir}; retrieval settings differ from that run "
                "(pool / k / diversity / --same-n / ascent checkpoint must match)"
            )
        i = index[key]
        it = items[i]
        if int(it["neighbor_n"]) != int(job["neighbor_n"]) or abs(
            float(it["query_energy"]) - float(job["query_energy"])
        ) > 1e-6:
            raise SystemExit(f"reuse: row mismatch for {key}")
        s0, s1 = int(offs[i]), int(offs[i + 1])
        fr, ty = frac[s0:s1], types[s0:s1]
        nodes = targeter.encode_l012_nodes(fr, ty, lengths[i], angles[i])
        states.append(
            {
                "frac_coords": fr.astype(np.float32),
                "types": ty,
                "lengths": lengths[i].astype(np.float32),
                "angles": angles[i].astype(np.float32),
                "uma_node_features": nodes,
                "e_uma_start": float(it["e_uma_nbr"]),
                "e_uma_end": float(it["e_uma_targeted"]),
                "abs_err_start": float(it["abs_err_uma_nbr"]),
                "abs_err_end": float(it["abs_err_uma_targeted"]),
                "dmin_start": float("nan"),
                "dmin_end": float(it.get("dmin_targeted", float("nan"))),
                "n_accepted_steps": int(it["target_accepted_steps"]),
            }
        )
    return states


@torch.no_grad()
def _flow_one_config(
    *,
    cw: float,
    tw: float,
    jobs: list[dict],
    states: list[dict],
    psi_all: torch.Tensor,
    model,
    train_dataset,
    args,
    ascent_bundle,
) -> tuple[list[dict], float]:
    finals: list[dict] = []
    t0 = time.time()
    done = 0
    while done < len(jobs):
        stop = min(done + int(args.batch_size), len(jobs))
        data_list = []
        for item, st in zip(jobs[done:stop], states[done:stop]):
            idx = int(item["neighbor_index"])
            base_data = train_dataset[idx]
            mid = getattr(base_data, "material_id", None)
            if mid is not None and str(mid) != str(item["neighbor_id"]):
                raise SystemExit(
                    f"ID mismatch at {idx}: dataset={mid} expected={item['neighbor_id']}"
                )
            data = base_data.clone()
            n_at = int(item["neighbor_n"])
            len_t = torch.as_tensor(st["lengths"], dtype=torch.float32).view(1, 3)
            ang_t = torch.as_tensor(st["angles"], dtype=torch.float32).view(1, 3)
            data.frac_coords = torch.as_tensor(st["frac_coords"], dtype=torch.float32).view(n_at, 3)
            data.lengths = len_t
            data.angles = ang_t
            data.lattice_polar = physical_lattice_to_flow_polar(len_t, ang_t).lattice_polar.view(1, 6)
            if st["uma_node_features"] is not None:
                data.uma_node_features = st["uma_node_features"].to(dtype=torch.float32).view(n_at, 384)
            data_list.append(data)
        q_energies = torch.tensor([it["query_energy"] for it in jobs[done:stop]], dtype=torch.float32)
        n_energies = torch.tensor([it["e_uma_targeted"] for it in jobs[done:stop]], dtype=torch.float32)
        final_chunk, _ = _decode_targeted_chunk(
            model,
            data_list,
            coord_lattice_weight=float(cw),
            type_neighbor_weight=float(tw),
            ode_steps=int(args.ode_steps),
            query_energy=q_energies,
            nbr_energy=n_energies,
            psi_chunk=psi_all[done:stop],
            ascent_bundle=ascent_bundle,
        )
        finals.append({k: v.detach().cpu() for k, v in final_chunk.items()})
        done = stop
        print(f"  flow decoded {done}/{len(jobs)}", flush=True)
    return finals, time.time() - t0


def _run_one_config(
    *,
    cw: float,
    tw: float,
    suffix: str,
    jobs: list[dict],
    states: list[dict],
    psi_all: torch.Tensor,
    model,
    train_dataset,
    args,
    ascent_bundle,
    targeter,
    results_root: Path,
    k_tag: str,
    ckpt,
    mean_non_anchor_cos: float,
    t_steer: float,
) -> dict:
    print(f"\n=== blend config: coord/lattice w={cw:g}  type w={tw:g}"
          f"{'  freeze_types' if args.freeze_types else ''} ===", flush=True)
    jobs_c = copy.deepcopy(jobs)
    finals, t_flow = _flow_one_config(
        cw=cw, tw=tw, jobs=jobs_c, states=states, psi_all=psi_all, model=model,
        train_dataset=train_dataset, args=args, ascent_bundle=ascent_bundle,
    )
    flow_cat = {
        key: torch.cat([item[key] for item in finals], dim=0)
        for key in ("num_atoms", "atom_types", "frac_coords", "lattices")
    }
    flow_lengths, flow_angles = lattices_to_params_shape(flow_cat["lattices"])
    frac_all = np.mod(flow_cat["frac_coords"].numpy().astype(np.float64), 1.0)
    types_all = flow_cat["atom_types"].numpy().astype(np.int64).reshape(-1)
    len_all = flow_lengths.numpy().astype(np.float64)
    ang_all = flow_angles.numpy().astype(np.float64)
    n_all = flow_cat["num_atoms"].numpy().astype(np.int64).reshape(-1)
    spans = _spans(n_all)

    crystals: list[dict] = []
    for j, item in enumerate(jobs_c):
        s0, s1 = spans[j]
        st = states[j]
        fr = frac_all[s0:s1]
        ty = types_all[s0:s1]
        tgt_ty = np.asarray(st["types"]).reshape(-1)
        same_len = ty.shape[0] == tgt_ty.shape[0]
        item["decoded_n"] = int(n_all[j])
        item["type_change_frac"] = float(np.mean(ty != tgt_ty)) if same_len else float("nan")
        if args.freeze_types and same_len:
            ty = tgt_ty.copy()
        cell_hat = cellpar_to_matrix(len_all[j], ang_all[j])
        cell_tgt = cellpar_to_matrix(st["lengths"], st["angles"])
        item["vol_ratio_flow_over_targeted"] = float(
            abs(np.linalg.det(cell_hat)) / max(abs(np.linalg.det(cell_tgt)), 1e-9)
        )
        item["rms_disp_A"] = (
            _min_image_rms_A(fr, st["frac_coords"], cell_tgt) if same_len else float("nan")
        )
        try:
            e_hat, _, _ = targeter.evaluate(fr, ty, cell_hat, need_grads=False)
        except Exception:
            e_hat = float("nan")
        item["e_uma_flow"] = float(e_hat)
        item["abs_err_uma_flow"] = (
            abs(float(e_hat) - float(item["query_energy"]))
            if np.isfinite(e_hat)
            else float("inf")
        )
        crystals.append(
            {"frac": fr.astype(np.float32), "types": ty, "lengths": len_all[j], "angles": ang_all[j]}
        )

    # Optional energy polish: a few more UMA-gradient steps on the flowed crystal.
    pol_crystals: list[dict] | None = None
    if int(args.polish_steps) > 0:
        pol_crystals = []
        t_pol0 = time.time()
        for j, item in enumerate(jobs_c):
            c = crystals[j]
            try:
                res = targeter.target_crystal_graph(
                    frac=np.asarray(c["frac"], dtype=np.float64),
                    types=np.asarray(c["types"], dtype=np.int64),
                    lengths=c["lengths"],
                    angles=c["angles"],
                    e_query=float(item["query_energy"]),
                    steps=int(args.polish_steps),
                    tol_eV=float(args.target_tol_eV),
                    reencode_nodes=False,
                )
                pol_crystals.append(
                    {"frac": res["frac_coords"], "types": c["types"],
                     "lengths": res["lengths"], "angles": res["angles"]}
                )
                item["e_uma_polished"] = res["e_uma_end"]
                item["abs_err_uma_polished"] = res["abs_err_end"]
                item["polish_accepted_steps"] = res["n_accepted_steps"]
            except Exception:
                pol_crystals.append(c)
                item["e_uma_polished"] = item["e_uma_flow"]
                item["abs_err_uma_polished"] = item["abs_err_uma_flow"]
                item["polish_accepted_steps"] = 0
        print(f"  polish done in {time.time() - t_pol0:.0f}s", flush=True)

    # ---- outputs
    flow_dir = results_root / f"graph_target_flow_{k_tag}{suffix}"
    top1_dir = results_root / f"graph_target_flow_top1_uma_q{args.num_queries}{suffix}"
    flow_dir.mkdir(parents=True, exist_ok=True)
    top1_dir.mkdir(parents=True, exist_ok=True)

    mae_nbr, _ = _finite_stats(j["abs_err_uma_nbr"] for j in jobs_c)
    mae_pre, med_pre = _finite_stats(j["abs_err_uma_targeted"] for j in jobs_c)
    bestk_pre = _best_per_query(jobs_c, "abs_err_uma_targeted")
    mae_bestk_pre, _ = _finite_stats(jobs_c[j]["abs_err_uma_targeted"] for j in bestk_pre)
    mae_flow, med_flow = _finite_stats(j["abs_err_uma_flow"] for j in jobs_c)
    _, med_tc = _finite_stats(j["type_change_frac"] for j in jobs_c)
    _, med_vol = _finite_stats(j["vol_ratio_flow_over_targeted"] for j in jobs_c)
    _, med_disp = _finite_stats(j["rms_disp_A"] for j in jobs_c)

    summary = {
        "rule": "crystal_graph_energy_target_flow",
        "n_crystals": len(jobs_c),
        "n_queries": int(args.num_queries),
        "neighbors": int(args.neighbors),
        "pool": int(args.pool),
        "diversity_weight": float(args.diversity_weight),
        "target_steps": int(args.target_steps),
        "neighbor_weight": float(cw),
        "type_neighbor_weight": float(tw),
        "freeze_types": bool(args.freeze_types),
        "polish_steps": int(args.polish_steps),
        "ode_steps": int(args.ode_steps),
        "checkpoint": str(ckpt),
        "uma_checkpoint": targeter.checkpoint_used,
        "use_graph_scorer": bool(ascent_bundle and ascent_bundle.get("use_graph_scorer")),
        "use_latent_ascent": bool(ascent_bundle and ascent_bundle.get("use_latent_ascent")),
        "reused_pre_flow": str(args.reuse_pre_flow) if args.reuse_pre_flow else "",
        "non_anchor_graph_cos": mean_non_anchor_cos,
        "mae_uma_nbr_eV": mae_nbr,
        "mae_uma_targeted_pre_flow_eV": mae_pre,
        "median_uma_targeted_pre_flow_eV": med_pre,
        "mae_uma_best_of_k_pre_flow_eV": mae_bestk_pre,
        "mae_uma_post_flow_all_k5_eV": mae_flow,
        "median_uma_post_flow_all_k5_eV": med_flow,
        "median_type_change_frac": med_tc,
        "median_vol_ratio_flow_over_targeted": med_vol,
        "median_rms_disp_A": med_disp,
        "time_target_s": t_steer,
        "time_flow_s": t_flow,
    }
    _save_crystals(
        flow_dir / "eval_gen.pt",
        summary,
        crystals,
        t_steer + t_flow,
    )
    (flow_dir / "queries.json").write_text(json.dumps(jobs_c, indent=2))

    mae_t1, med_t1, mae_t1_pa = _save_top1(
        top1_dir, jobs_c, crystals, "abs_err_uma_flow",
        {**summary, "rule": "crystal_graph_energy_target_flow_top1_uma"}, t_steer + t_flow,
    )
    summary["mae_uma_top1_eV"] = mae_t1
    summary["median_uma_top1_eV"] = med_t1
    summary["mae_uma_top1_eV_per_atom"] = mae_t1_pa

    if pol_crystals is not None:
        pol_dir = results_root / f"graph_target_flow_polished_{k_tag}{suffix}"
        pol_top1_dir = results_root / f"graph_target_flow_polished_top1_q{args.num_queries}{suffix}"
        pol_dir.mkdir(parents=True, exist_ok=True)
        pol_top1_dir.mkdir(parents=True, exist_ok=True)
        mae_pol, med_pol = _finite_stats(j["abs_err_uma_polished"] for j in jobs_c)
        summary["mae_uma_polished_all_eV"] = mae_pol
        summary["median_uma_polished_all_eV"] = med_pol
        _save_crystals(
            pol_dir / "eval_gen.pt",
            {**summary, "rule": "crystal_graph_energy_target_flow_polished"},
            pol_crystals,
            t_steer + t_flow,
        )
        (pol_dir / "queries.json").write_text(json.dumps(jobs_c, indent=2))
        mae_p1, med_p1, mae_p1_pa = _save_top1(
            pol_top1_dir, jobs_c, pol_crystals, "abs_err_uma_polished",
            {**summary, "rule": "crystal_graph_energy_target_flow_polished_top1_uma"},
            t_steer + t_flow,
        )
        summary["mae_uma_polished_top1_eV"] = mae_p1
        summary["median_uma_polished_top1_eV"] = med_p1
        summary["mae_uma_polished_top1_eV_per_atom"] = mae_p1_pa
        (pol_dir / "graph_target_flow_summary.json").write_text(json.dumps(summary, indent=2))
        (pol_top1_dir / "top1_uma_summary.json").write_text(json.dumps(summary, indent=2))

    (flow_dir / "graph_target_flow_summary.json").write_text(json.dumps(summary, indent=2))
    (top1_dir / "top1_uma_summary.json").write_text(json.dumps(summary, indent=2))
    line = (
        f"  w=({cw:g},{tw:g})  pre {mae_pre:.2f} (best-of-k {mae_bestk_pre:.2f})  "
        f"post-flow {mae_flow:.2f} (med {med_flow:.2f})  top1 {mae_t1:.2f}"
    )
    if pol_crystals is not None:
        line += f"  polished {summary['mae_uma_polished_all_eV']:.2f}  polished-top1 {summary['mae_uma_polished_top1_eV']:.2f}"
    line += f"  | med type-change {med_tc:.3f}  vol-ratio {med_vol:.3f}  rms-disp {med_disp:.2f} A"
    print(line, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True, help="Ablation-7 Stage-3 run dir")
    parser.add_argument("--cloud", required=True, help="property_cloud_train.pt")
    parser.add_argument("--graph-index", required=True, help="crystal_graph_index.pt")
    parser.add_argument("--ascent-ckpt", default="", help="Optional graph_energy_ascent.pt")
    parser.add_argument("--uma-checkpoint", default="", help="Optional explicit uma-s-1p2.pt")
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--neighbors", type=int, default=5)
    parser.add_argument("--pool", type=int, default=48)
    parser.add_argument("--diversity-weight", type=float, default=0.65)
    parser.add_argument("--target-steps", type=int, default=12)
    parser.add_argument("--target-tol-eV", type=float, default=0.20)
    parser.add_argument("--neighbor-weight", type=float, default=0.60)
    parser.add_argument("--type-neighbor-weight", type=float, default=0.60)
    parser.add_argument("--ode-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--same-n", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--sweep",
        default="",
        help='Blend sweep "cw:tw,cw:tw,..." (coord+lattice weight : type weight on the '
        'targeted graph; 1.0 keeps it exactly). Empty = single config from '
        "--neighbor-weight/--type-neighbor-weight with legacy output names.",
    )
    parser.add_argument(
        "--polish-steps",
        type=int,
        default=0,
        help="Extra UMA energy-gradient steps on every flowed crystal (0 = off).",
    )
    parser.add_argument(
        "--freeze-types",
        action="store_true",
        help="Keep the targeted graph's atom types; the flow only moves coords/lattice.",
    )
    parser.add_argument(
        "--reuse-pre-flow",
        default="",
        help="Existing targeted_pre_flow_k*_q* dir: skip live targeting, reuse its graphs.",
    )
    parser.add_argument(
        "--skip-flow",
        action="store_true",
        help="Stop after targeting + flow-free best-of-k baseline.",
    )
    args = parser.parse_args()

    device = torch.device(
        args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu"
    )
    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))

    results_root = Path(args.results_root).resolve()
    results_root.mkdir(parents=True, exist_ok=True)

    cloud = PropertyCloud.load(args.cloud)
    g_index = torch.load(args.graph_index, map_location="cpu", weights_only=False)
    n_idx = len(g_index["energy"])
    if n_idx != len(cloud) or n_idx < 1000:
        raise SystemExit(
            f"crystal_graph_index count {n_idx} invalid vs cloud {len(cloud)}"
        )
    graph_unit = g_index["graph_unit"].float()
    whitener = GraphWhitener.from_state_dict(g_index["whitener"])
    print(f"loaded crystal_graph_index: n={n_idx} dim={graph_unit.shape[1]}", flush=True)

    ascent_bundle = (
        load_graph_energy_ascent_bundle(args.ascent_ckpt, device)
        if args.ascent_ckpt
        else None
    )
    if ascent_bundle is not None:
        print(
            f"loaded graph_energy_ascent: use_graph_scorer={ascent_bundle['use_graph_scorer']} "
            f"use_latent_ascent={ascent_bundle['use_latent_ascent']}",
            flush=True,
        )

    header = pd.read_csv(args.query_csv, nrows=0).columns.tolist()
    cols = ["material_id", "energy_total"]
    if "natoms" in header:
        cols.append("natoms")
    queries = pd.read_csv(args.query_csv, usecols=cols).head(args.num_queries)
    if len(queries) < args.num_queries:
        raise SystemExit(f"{args.query_csv} has {len(queries)} rows, need {args.num_queries}")

    # ------------------------------------------------------------------ Phase 1: Diverse Graph Retrieval
    jobs: list[dict] = []
    for q_ord, row in enumerate(queries.itertuples(index=False)):
        qid = str(row.material_id)
        e_query = float(row.energy_total)
        true_n = int(getattr(row, "natoms", 0) or 0)
        same_n = true_n if args.same_n and true_n > 0 else None
        pool = cloud.nearest(e_query, k=int(args.pool), num_atoms=same_n, exclude_id=qid)
        if not pool and same_n is not None:
            pool = cloud.nearest(e_query, k=int(args.pool), exclude_id=qid)
        if not pool:
            continue

        compat = None
        if ascent_bundle is not None and ascent_bundle.get("use_graph_scorer"):
            with torch.no_grad():
                psi_p = graph_unit[torch.tensor(pool, dtype=torch.long)].unsqueeze(0).to(device)
                eq_t = torch.tensor([e_query], dtype=torch.float32, device=device)
                nq_t = torch.tensor(
                    [int(cloud.num_atoms[pool[0]].item())], dtype=torch.long, device=device
                )
                compat = ascent_bundle["scorer"](psi_p, eq_t, nq_t).squeeze(0).cpu()

        picks = select_diverse_crystal_graphs(
            pool,
            graph_unit,
            g_index["energy"],
            e_query,
            k=int(args.neighbors),
            compat_scores=compat,
            diversity_weight=float(args.diversity_weight),
        )
        for p in picks:
            nidx = int(p["neighbor_index"])
            geo = cloud.geometry(nidx)
            jobs.append(
                {
                    "query_ord": q_ord,
                    "query_id": qid,
                    "query_energy": e_query,
                    "neighbor_index": nidx,
                    "neighbor_id": str(geo["material_id"]),
                    "neighbor_energy": float(geo["energy_total"]),
                    "neighbor_n": int(geo["num_atoms"]),
                    "neighbor_rank": int(p["neighbor_rank"]),
                    "graph_cos_to_anchor": float(p["graph_cos_to_anchor"]),
                    "graph_dist_to_anchor": float(p["graph_dist_to_anchor"]),
                    "abs_de_dft_neighbor": float(p["abs_de_neighbor"]),
                    "rule": "crystal_graph_energy_target_flow",
                }
            )
    if not jobs:
        raise SystemExit("no candidate jobs built")

    non_anchor = [j["graph_cos_to_anchor"] for j in jobs if j["neighbor_rank"] > 0]
    mean_non_anchor_cos = float(np.mean(non_anchor)) if non_anchor else 1.0
    print(
        f"Phase 1 (Retrieval): queries={args.num_queries} crystals={len(jobs)} "
        f"non_anchor_graph_cos={mean_non_anchor_cos:.4f} (was 1.000 in element BB Jaccard)",
        flush=True,
    )

    # ------------------------------------------------------------------ Phase 2: Live UMA Crystal-Graph Targeting
    configs = _parse_sweep(args.sweep, args.neighbor_weight, args.type_neighbor_weight)
    sweep_mode = bool(args.sweep.strip())
    k_tag = f"k{args.neighbors}_q{args.num_queries}"
    t_steer0 = time.time()
    targeter = UMACrystalGraphTargeter(
        checkpoint=args.uma_checkpoint, device=str(device), task_name="odac"
    )
    print(f"Phase 2 (UMA Graph Targeting): {targeter.checkpoint_used}", flush=True)

    if args.reuse_pre_flow:
        targeted_states = _states_from_pre_flow(Path(args.reuse_pre_flow), jobs, targeter)
        for item, res in zip(jobs, targeted_states):
            _apply_target_fields(item, res)
        pre_meta = torch.load(
            Path(args.reuse_pre_flow) / "eval_gen.pt", map_location="cpu", weights_only=False
        )
        t_steer = float(pre_meta.get("time", 0.0))
        print(f"Phase 2 reused {len(jobs)} targeted graphs from {args.reuse_pre_flow}", flush=True)
    else:
        targeted_states = []
        for idx_j, item in enumerate(jobs):
            geo = cloud.geometry(int(item["neighbor_index"]))
            types_np = geo["atom_types"].numpy().astype(np.int64)
            res = targeter.target_crystal_graph(
                frac=geo["frac_coords"].numpy(),
                types=types_np,
                lengths=geo["lengths"].numpy(),
                angles=geo["angles"].numpy(),
                e_query=float(item["query_energy"]),
                steps=int(args.target_steps),
                tol_eV=float(args.target_tol_eV),
                reencode_nodes=True,
            )
            res["types"] = types_np
            targeted_states.append(res)
            _apply_target_fields(item, res)
            if (idx_j + 1) % 100 == 0 or (idx_j + 1) == len(jobs):
                cur_s = np.mean([x["abs_err_uma_nbr"] for x in jobs[: idx_j + 1]])
                cur_e = np.mean([x["abs_err_uma_targeted"] for x in jobs[: idx_j + 1]])
                print(
                    f"targeted {idx_j + 1}/{len(jobs)}  |E_UMA - e_q|: {cur_s:.3f} -> {cur_e:.3f} eV",
                    flush=True,
                )
        t_steer = time.time() - t_steer0

    psi_all = torch.stack(
        [_psi_row(whitener, np.asarray(st["types"]), st) for st in targeted_states], dim=0
    )

    pre_crystals = [
        {"frac": st["frac_coords"], "types": st["types"], "lengths": st["lengths"], "angles": st["angles"]}
        for st in targeted_states
    ]
    pre_setting = {
        "rule": "crystal_graph_uma_targeted_pre_flow",
        "neighbors": args.neighbors,
        "pool": args.pool,
        "target_steps": args.target_steps,
        "num_queries": args.num_queries,
        "non_anchor_graph_cos": mean_non_anchor_cos,
        "mae_uma_before": float(np.mean([j["abs_err_uma_nbr"] for j in jobs])),
        "mae_uma_after_target": float(np.mean([j["abs_err_uma_targeted"] for j in jobs])),
    }
    if not args.reuse_pre_flow:
        pre_dir = results_root / f"targeted_pre_flow_{k_tag}"
        _save_crystals(pre_dir / "eval_gen.pt", pre_setting, pre_crystals, t_steer)
        (pre_dir / "queries.json").write_text(json.dumps(jobs, indent=2))
        print(f"wrote pre-flow targeted crystal graphs -> {pre_dir}", flush=True)

    # Flow-free baseline: best of k targeted graphs per query by UMA energy error.
    pre_top_dir = results_root / f"targeted_pre_flow_top1_q{args.num_queries}"
    pre_top_dir.mkdir(parents=True, exist_ok=True)
    pre_mae, pre_med, pre_mae_pa = _save_top1(
        pre_top_dir, jobs, pre_crystals, "abs_err_uma_targeted",
        {**pre_setting, "rule": "crystal_graph_uma_targeted_pre_flow_top1_uma"}, t_steer,
    )
    (pre_top_dir / "top1_uma_summary.json").write_text(
        json.dumps(
            {**pre_setting, "mae_uma_top1_eV": pre_mae, "median_uma_top1_eV": pre_med,
             "mae_uma_top1_eV_per_atom": pre_mae_pa},
            indent=2,
        )
    )
    print(
        f"flow-free best-of-{args.neighbors} (targeted, UMA-ranked): "
        f"MAE {pre_mae:.3f} eV  median {pre_med:.3f} eV  ({pre_mae_pa:.4f} eV/atom)",
        flush=True,
    )

    if args.skip_flow:
        print("--skip-flow: stopping after targeting", flush=True)
        return

    # ------------------------------------------------------------------ Phase 3/4: Stage-3 flow per blend config
    run_dir = Path(args.run_dir).resolve()
    model, cfg, ckpt = load_seq_flow_run(run_dir, device)
    print(f"Phase 3 (Stage-3 Atom Flow): {ckpt}", flush=True)

    cfg.data.datamodule.batch_size.train = args.batch_size
    dm = hydra.utils.instantiate(
        cfg.data.datamodule, scaler_path=str(run_dir), _recursive_=False
    )
    dm.setup("fit")
    train_dataset = dm.train_dataset
    if len(train_dataset) != len(cloud):
        raise SystemExit(
            f"train_dataset len {len(train_dataset)} != cloud len {len(cloud)}"
        )

    rows: list[dict] = []
    for cw, tw in configs:
        suffix = f"_c{cw:g}_t{tw:g}" if sweep_mode else ""
        rows.append(
            _run_one_config(
                cw=cw, tw=tw, suffix=suffix, jobs=jobs, states=targeted_states,
                psi_all=psi_all, model=model, train_dataset=train_dataset, args=args,
                ascent_bundle=ascent_bundle, targeter=targeter, results_root=results_root,
                k_tag=k_tag, ckpt=ckpt, mean_non_anchor_cos=mean_non_anchor_cos,
                t_steer=t_steer,
            )
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if sweep_mode:
        out = {
            "flow_free_best_of_k_mae_eV": pre_mae,
            "flow_free_best_of_k_median_eV": pre_med,
            "configs": rows,
        }
        (results_root / "sweep_summary.json").write_text(json.dumps(out, indent=2))
        print("\n=== sweep summary (mean |E_UMA - e_query| in eV) ===", flush=True)
        print(f"flow-free best-of-k (targeted only): {pre_mae:.3f}", flush=True)
        key_pol = "mae_uma_polished_top1_eV"
        for r in rows:
            print(
                f"w=({r['neighbor_weight']:g},{r['type_neighbor_weight']:g})  "
                f"post-flow all {r['mae_uma_post_flow_all_k5_eV']:.3f}  top1 {r['mae_uma_top1_eV']:.3f}"
                + (f"  polished-top1 {r[key_pol]:.3f}" if key_pol in r else ""),
                flush=True,
            )
    else:
        print(json.dumps(rows[0], indent=2), flush=True)


if __name__ == "__main__":
    main()
