#!/usr/bin/env python3
"""Measure residual between true and energy-neighbor latents vs energy.

Cosine ascent saturated because neighbor and true codes are nearly parallel.
This script asks whether a non-angular residual still exists and whether
query total energy explains it — the precondition for editing z_neighbor
toward z_true at inference after a property-cloud pick.

Spaces:
  * ``pool`` — mean-pooled UMA from the JEPA neighbor table (default)
  * ``stage2`` — ablation-7 Stage 2 posterior mean μ = fc_mu(pool)

For every training query with a table neighbor:

  Δ = z_true - z_neighbor
  Δ_∥ = proj onto z_neighbor,  Δ_⊥ = Δ - Δ_∥

Reports scalar summaries, Pearson correlations with ΔE / E / ΔN, and OLS
R² for predicting Δ (and Δ_⊥) from energy Gaussians, with and without
z_neighbor. A shuffled-energy control and a ΔN-only baseline are included.

    python after_break/scripts/diagnose_latent_energy_residual.py \\
        --neighbor-table after_break/ablation_12_sum_pool/neighbor_table.pt \\
        --property-cloud after_break/ablation_7_energy_cond/property_cloud_train.pt \\
        --output after_break/ablation_14_objectives/logs/latent_energy_residual.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from after_break.energy_condition import TotalEnergyEmbedding


def _load_table(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("train_ids", "train_pool", "train_num_atoms", "query_ids", "query_neighbor"):
        if key not in payload:
            raise SystemExit(f"{path} missing {key}")
    return payload


def _load_cloud(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("material_ids", "energy_total"):
        if key not in payload:
            raise SystemExit(f"{path} missing {key}")
    return payload


def _unit(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float().view(-1)
    y = y.float().view(-1)
    if x.numel() < 3:
        return float("nan")
    x = x - x.mean()
    y = y - y.mean()
    denom = x.norm() * y.norm()
    if float(denom) < 1e-12:
        return float("nan")
    return float((x * y).sum() / denom)


def _ols_r2(features: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Per-row multivariate OLS with intercept. target is [N, D] or [N]."""
    x = features.float()
    y = target.float()
    if y.ndim == 1:
        y = y.unsqueeze(-1)
    n = int(x.shape[0])
    ones = torch.ones(n, 1, dtype=x.dtype)
    a = torch.cat([ones, x], dim=-1)
    # Ridge-light for stability when columns are nearly collinear.
    reg = 1e-4 * torch.eye(a.shape[1], dtype=a.dtype)
    reg[0, 0] = 0.0
    # Solve A^T A β = A^T Y
    ata = a.T @ a + reg
    atb = a.T @ y
    try:
        beta = torch.linalg.solve(ata, atb)
    except RuntimeError:
        beta = torch.linalg.lstsq(ata, atb).solution
    pred = a @ beta
    resid = y - pred
    ss_res = resid.pow(2).sum()
    ss_tot = (y - y.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-12)
    r2 = 1.0 - float(ss_res / ss_tot)
    # Direction match of the residual vectors (meaningful when D > 1).
    if y.shape[-1] > 1:
        cos = (_unit(pred) * _unit(y)).sum(dim=-1).mean()
        cos = float(cos)
        l2_ratio = float(pred.norm(dim=-1).mean() / y.norm(dim=-1).mean().clamp_min(1e-8))
    else:
        cos = float("nan")
        l2_ratio = float("nan")
    return {"r2": r2, "pred_true_cosine": cos, "pred_over_true_norm": l2_ratio}


def _split_indices(n: int, seed: int, holdout: float) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(int(seed))
    perm = torch.randperm(n, generator=g)
    n_test = max(1, int(round(n * float(holdout))))
    n_test = min(n_test, n - 1) if n > 1 else 0
    test = perm[:n_test]
    train = perm[n_test:]
    return train, test


def _fit_eval(
    name: str,
    features: torch.Tensor,
    target: torch.Tensor,
    train_idx: torch.Tensor,
    test_idx: torch.Tensor,
) -> dict:
    train = _ols_r2(features[train_idx], target[train_idx])
    out = {"name": name, "train": train}
    if int(test_idx.numel()) > 0:
        # Refit on train only, evaluate on test with the same closed form.
        x_tr = features[train_idx].float()
        y_tr = target[train_idx].float()
        if y_tr.ndim == 1:
            y_tr = y_tr.unsqueeze(-1)
        ones = torch.ones(x_tr.shape[0], 1, dtype=x_tr.dtype)
        a = torch.cat([ones, x_tr], dim=-1)
        reg = 1e-4 * torch.eye(a.shape[1], dtype=a.dtype)
        reg[0, 0] = 0.0
        beta = torch.linalg.solve(a.T @ a + reg, a.T @ y_tr)
        x_te = features[test_idx].float()
        y_te = target[test_idx].float()
        if y_te.ndim == 1:
            y_te = y_te.unsqueeze(-1)
        a_te = torch.cat([torch.ones(x_te.shape[0], 1, dtype=x_te.dtype), x_te], dim=-1)
        pred = a_te @ beta
        ss_res = (y_te - pred).pow(2).sum()
        ss_tot = (y_te - y_te.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-12)
        test = {
            "r2": 1.0 - float(ss_res / ss_tot),
            "pred_true_cosine": (
                float((_unit(pred) * _unit(y_te)).sum(dim=-1).mean())
                if y_te.shape[-1] > 1
                else float("nan")
            ),
            "pred_over_true_norm": (
                float(pred.norm(dim=-1).mean() / y_te.norm(dim=-1).mean().clamp_min(1e-8))
                if y_te.shape[-1] > 1
                else float("nan")
            ),
        }
        out["test"] = test
    return out


def _load_stage2_mu(pool: torch.Tensor, ckpt_path: Path) -> torch.Tensor:
    """Map mean-pooled UMA through the Stage 2 compressor's fc_mu."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    key_w = "compressor.fc_mu.weight"
    key_b = "compressor.fc_mu.bias"
    if key_w not in state:
        # Lightning sometimes prefixes.
        matches = [k for k in state if k.endswith("compressor.fc_mu.weight")]
        if not matches:
            raise SystemExit(f"{ckpt_path} has no compressor.fc_mu.weight")
        prefix = matches[0][: -len("compressor.fc_mu.weight")]
        key_w = prefix + "compressor.fc_mu.weight"
        key_b = prefix + "compressor.fc_mu.bias"
    weight = state[key_w].float()
    bias = state[key_b].float()
    if int(weight.shape[1]) != int(pool.shape[1]):
        raise SystemExit(
            f"fc_mu expects in={weight.shape[1]}, pool has {pool.shape[1]}"
        )
    return pool.float() @ weight.T + bias


def _summarize_scalars(name: str, values: torch.Tensor) -> dict:
    v = values.float().view(-1)
    ordered = v.sort().values
    n = int(ordered.numel())
    return {
        "name": name,
        "mean": float(v.mean()),
        "std": float(v.std(unbiased=False)),
        "median": float(ordered[n // 2]),
        "p10": float(ordered[max(0, n // 10)]),
        "p90": float(ordered[min(n - 1, (9 * n) // 10)]),
        "min": float(ordered[0]),
        "max": float(ordered[-1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--neighbor-table", required=True)
    parser.add_argument("--property-cloud", required=True)
    parser.add_argument(
        "--stage2-ckpt",
        default="",
        help="Optional ablation-7 Stage 2 epoch=*.ckpt; maps pool → μ",
    )
    parser.add_argument("--energy-mean", type=float, default=-710.1373047201959)
    parser.add_argument("--energy-std", type=float, default=222.73313439663238)
    parser.add_argument("--energy-n-basis", type=int, default=50)
    parser.add_argument("--holdout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    table = _load_table(Path(args.neighbor_table))
    cloud = _load_cloud(Path(args.property_cloud))
    train_ids = [str(x) for x in table["train_ids"]]
    train_pool = table["train_pool"].float()
    train_n = table["train_num_atoms"].long().view(-1)
    query_neighbor = {
        str(q): int(i) for q, i in zip(table["query_ids"], table["query_neighbor"].tolist())
    }
    cloud_ids = [str(x) for x in cloud["material_ids"]]
    cloud_energy = cloud["energy_total"].float().view(-1)
    cloud_index = {material_id: i for i, material_id in enumerate(cloud_ids)}
    train_index = {material_id: i for i, material_id in enumerate(train_ids)}

    true_rows = []
    neighbor_rows = []
    query_ids = []
    for material_id in train_ids:
        if material_id not in query_neighbor or material_id not in cloud_index:
            continue
        neighbor_row = int(query_neighbor[material_id])
        if neighbor_row == train_index[material_id]:
            continue
        true_rows.append(train_index[material_id])
        neighbor_rows.append(neighbor_row)
        query_ids.append(material_id)

    if not true_rows:
        raise SystemExit("no train query/neighbor pairs with energies")

    true_rows_t = torch.tensor(true_rows, dtype=torch.long)
    neighbor_rows_t = torch.tensor(neighbor_rows, dtype=torch.long)
    z_true = train_pool[true_rows_t]
    z_neighbor = train_pool[neighbor_rows_t]
    space = "pool"
    if args.stage2_ckpt:
        z_true = _load_stage2_mu(z_true, Path(args.stage2_ckpt))
        z_neighbor = _load_stage2_mu(z_neighbor, Path(args.stage2_ckpt))
        space = "stage2_mu"

    e_true = cloud_energy[torch.tensor([cloud_index[i] for i in query_ids], dtype=torch.long)]
    neighbor_ids = [train_ids[int(r)] for r in neighbor_rows_t.tolist()]
    missing = [i for i in neighbor_ids if i not in cloud_index]
    if missing:
        raise SystemExit(f"{len(missing)} neighbors missing from the property cloud, e.g. {missing[:3]}")
    e_neighbor = cloud_energy[
        torch.tensor([cloud_index[i] for i in neighbor_ids], dtype=torch.long)
    ]

    n_true = train_n[true_rows_t].float()
    n_neighbor = train_n[neighbor_rows_t].float()
    delta_e = e_true - e_neighbor
    delta_n = n_true - n_neighbor

    delta = z_true - z_neighbor
    unit_n = _unit(z_neighbor)
    delta_parallel = (delta * unit_n).sum(dim=-1, keepdim=True) * unit_n
    delta_perp = delta - delta_parallel
    cosine = (_unit(z_true) * unit_n).sum(dim=-1)
    cosine_distance = 1.0 - cosine
    l2 = delta.norm(dim=-1)
    l1 = delta.abs().sum(dim=-1)
    parallel_norm = delta_parallel.norm(dim=-1)
    perp_norm = delta_perp.norm(dim=-1)
    norm_gap = z_true.norm(dim=-1) - z_neighbor.norm(dim=-1)
    perp_frac = perp_norm / l2.clamp_min(1e-8)

    scalars = [
        _summarize_scalars("cosine", cosine),
        _summarize_scalars("cosine_distance", cosine_distance),
        _summarize_scalars("l2", l2),
        _summarize_scalars("l1", l1),
        _summarize_scalars("parallel_norm", parallel_norm),
        _summarize_scalars("perp_norm", perp_norm),
        _summarize_scalars("perp_fraction_of_l2", perp_frac),
        _summarize_scalars("norm_gap", norm_gap),
        _summarize_scalars("abs_delta_e", delta_e.abs()),
        _summarize_scalars("abs_delta_n", delta_n.abs()),
    ]

    correlations = {
        "cosine_distance_vs_abs_delta_e": _pearson(cosine_distance, delta_e.abs()),
        "cosine_distance_vs_abs_delta_n": _pearson(cosine_distance, delta_n.abs()),
        "l2_vs_abs_delta_e": _pearson(l2, delta_e.abs()),
        "l2_vs_abs_delta_n": _pearson(l2, delta_n.abs()),
        "perp_norm_vs_abs_delta_e": _pearson(perp_norm, delta_e.abs()),
        "perp_norm_vs_abs_delta_n": _pearson(perp_norm, delta_n.abs()),
        "norm_gap_vs_delta_e": _pearson(norm_gap, delta_e),
        "norm_gap_vs_delta_n": _pearson(norm_gap, delta_n),
        "parallel_norm_vs_abs_delta_e": _pearson(parallel_norm, delta_e.abs()),
        "l2_vs_perp_norm": _pearson(l2, perp_norm),
    }

    embed = TotalEnergyEmbedding(
        mean=float(args.energy_mean),
        std=float(args.energy_std),
        n_basis=int(args.energy_n_basis),
    )
    phi_e = embed(e_true).cpu()
    g = torch.Generator().manual_seed(int(args.seed) + 1)
    e_shuffled = e_true[torch.randperm(e_true.numel(), generator=g)]
    phi_e_shuf = embed(e_shuffled).cpu()

    train_idx, test_idx = _split_indices(len(query_ids), args.seed, args.holdout)
    regressions = [
        _fit_eval("delta ~ phi(E)", phi_e, delta, train_idx, test_idx),
        _fit_eval(
            "delta ~ [z_neighbor, phi(E)]",
            torch.cat([z_neighbor, phi_e], dim=-1),
            delta,
            train_idx,
            test_idx,
        ),
        _fit_eval("delta_perp ~ phi(E)", phi_e, delta_perp, train_idx, test_idx),
        _fit_eval(
            "delta_perp ~ [z_neighbor, phi(E)]",
            torch.cat([z_neighbor, phi_e], dim=-1),
            delta_perp,
            train_idx,
            test_idx,
        ),
        _fit_eval(
            "CONTROL delta ~ phi(E_shuffled)",
            phi_e_shuf,
            delta,
            train_idx,
            test_idx,
        ),
        _fit_eval(
            "BASELINE delta_n ~ phi(E)",
            phi_e,
            delta_n,
            train_idx,
            test_idx,
        ),
        _fit_eval(
            "BASELINE delta_n ~ [z_neighbor, phi(E)]",
            torch.cat([z_neighbor, phi_e], dim=-1),
            delta_n,
            train_idx,
            test_idx,
        ),
        _fit_eval("norm_gap ~ phi(E)", phi_e, norm_gap, train_idx, test_idx),
        _fit_eval("l2 ~ phi(E)", phi_e, l2, train_idx, test_idx),
        _fit_eval("perp_norm ~ phi(E)", phi_e, perp_norm, train_idx, test_idx),
    ]

    # How much of ΔN is already fixed by energy alone (known high corr(E,N)).
    summary = {
        "space": space,
        "n_pairs": len(query_ids),
        "n_train": int(train_idx.numel()),
        "n_test": int(test_idx.numel()),
        "neighbor_table": str(Path(args.neighbor_table).resolve()),
        "property_cloud": str(Path(args.property_cloud).resolve()),
        "stage2_ckpt": str(Path(args.stage2_ckpt).resolve()) if args.stage2_ckpt else "",
        "latent_dim": int(z_true.shape[-1]),
        "mean_cosine": float(cosine.mean()),
        "fraction_cosine_gt_0_99": float((cosine > 0.99).float().mean()),
        "fraction_cosine_gt_0_999": float((cosine > 0.999).float().mean()),
        "mean_perp_fraction_of_l2": float(perp_frac.mean()),
        "scalars": scalars,
        "correlations": correlations,
        "regressions": regressions,
        "verdict_hints": {
            "cosine_saturated": float(cosine.mean()) > 0.99,
            "energy_explains_delta": next(
                r["test"]["r2"] for r in regressions if r["name"] == "delta ~ phi(E)"
            )
            if int(test_idx.numel())
            else next(r["train"]["r2"] for r in regressions if r["name"] == "delta ~ phi(E)"),
            "shuffled_control_r2": next(
                (r.get("test") or r["train"])["r2"]
                for r in regressions
                if r["name"] == "CONTROL delta ~ phi(E_shuffled)"
            ),
            "delta_n_from_energy_r2": next(
                (r.get("test") or r["train"])["r2"]
                for r in regressions
                if r["name"] == "BASELINE delta_n ~ phi(E)"
            ),
        },
    }

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))

    print(f"space={space}  pairs={len(query_ids)}  dim={z_true.shape[-1]}")
    print(
        f"mean cosine={float(cosine.mean()):.6f}  "
        f">0.99={summary['fraction_cosine_gt_0_99']:.3f}  "
        f">0.999={summary['fraction_cosine_gt_0_999']:.3f}"
    )
    print(
        f"mean L2={float(l2.mean()):.4f}  "
        f"perp={float(perp_norm.mean()):.4f}  "
        f"parallel={float(parallel_norm.mean()):.4f}  "
        f"perp/L2={float(perp_frac.mean()):.3f}"
    )
    print("correlations:")
    for key, value in correlations.items():
        print(f"  {key:40s}  {value: .4f}")
    print("regressions (test R² when holdout>0):")
    for row in regressions:
        split = row.get("test") or row["train"]
        tag = "test" if "test" in row else "train"
        cos = split["pred_true_cosine"]
        cos_s = f"{cos:.4f}" if cos == cos else "n/a"
        print(
            f"  {row['name']:44s}  {tag}_R2={split['r2']:7.4f}  "
            f"pred·true cos={cos_s}"
        )
    hints = summary["verdict_hints"]
    print(
        "hint: cosine_saturated="
        f"{hints['cosine_saturated']}  "
        f"energy→Δ R²={hints['energy_explains_delta']:.4f}  "
        f"shuffle R²={hints['shuffled_control_r2']:.4f}  "
        f"energy→ΔN R²={hints['delta_n_from_energy_r2']:.4f}"
    )
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
