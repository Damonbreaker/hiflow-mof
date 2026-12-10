#!/usr/bin/env python3
"""PCA on neighbor/true latents: compress 384-d and re-test energy links.

Fits PCA on the true codes, projects true/neighbor/Δ into the top-k PCs,
reports variance explained, PC–property correlations (E, N, ΔE, ΔN), and
OLS R² for Δ_pca ~ φ(E) with a shuffled-E control. Complements
diagnose_latent_energy_residual.py.

    python after_break/scripts/diagnose_latent_pca.py \\
        --neighbor-table after_break/ablation_12_sum_pool/neighbor_table.pt \\
        --property-cloud after_break/ablation_7_energy_cond/property_cloud_train.pt \\
        --output after_break/ablation_14_objectives/logs/latent_pca.json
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


def _load_stage2_mu(pool: torch.Tensor, ckpt_path: Path) -> torch.Tensor:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    key_w = "compressor.fc_mu.weight"
    key_b = "compressor.fc_mu.bias"
    if key_w not in state:
        matches = [k for k in state if k.endswith("compressor.fc_mu.weight")]
        if not matches:
            raise SystemExit(f"{ckpt_path} has no compressor.fc_mu.weight")
        prefix = matches[0][: -len("compressor.fc_mu.weight")]
        key_w = prefix + "compressor.fc_mu.weight"
        key_b = prefix + "compressor.fc_mu.bias"
    weight = state[key_w].float()
    bias = state[key_b].float()
    if int(weight.shape[1]) != int(pool.shape[1]):
        raise SystemExit(f"fc_mu in={weight.shape[1]} pool={pool.shape[1]}")
    return pool.float() @ weight.T + bias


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


def _ols_r2(features: torch.Tensor, target: torch.Tensor) -> float:
    x = features.float()
    y = target.float()
    if y.ndim == 1:
        y = y.unsqueeze(-1)
    ones = torch.ones(x.shape[0], 1, dtype=x.dtype)
    a = torch.cat([ones, x], dim=-1)
    reg = 1e-4 * torch.eye(a.shape[1], dtype=a.dtype)
    reg[0, 0] = 0.0
    beta = torch.linalg.solve(a.T @ a + reg, a.T @ y)
    pred = a @ beta
    ss_res = (y - pred).pow(2).sum()
    ss_tot = (y - y.mean(dim=0, keepdim=True)).pow(2).sum().clamp_min(1e-12)
    return 1.0 - float(ss_res / ss_tot)


def _pca_fit_transform(x: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return scores [N,k], components [k,D], mean [D], explained_variance_ratio [k]."""
    x = x.float()
    mean = x.mean(dim=0)
    centered = x - mean
    # Economy SVD on centered data.
    # centered = U S Vh, components = Vh[:k]
    _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
    k = min(int(k), int(vh.shape[0]), int(x.shape[0] - 1))
    components = vh[:k]
    scores = centered @ components.T
    var = singular.pow(2) / max(int(x.shape[0]) - 1, 1)
    total = float(var.sum().clamp_min(1e-12))
    ratio = (var[:k] / total).cpu()
    return scores, components, mean, ratio


def _project(x: torch.Tensor, mean: torch.Tensor, components: torch.Tensor) -> torch.Tensor:
    return (x.float() - mean) @ components.T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--neighbor-table", required=True)
    parser.add_argument("--property-cloud", required=True)
    parser.add_argument("--stage2-ckpt", default="")
    parser.add_argument("--n-components", type=int, default=32)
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

    true_rows, neighbor_rows, query_ids = [], [], []
    for material_id in train_ids:
        if material_id not in query_neighbor or material_id not in cloud_index:
            continue
        neighbor_row = int(query_neighbor[material_id])
        if neighbor_row == train_index[material_id]:
            continue
        true_rows.append(train_index[material_id])
        neighbor_rows.append(neighbor_row)
        query_ids.append(material_id)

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
    e_neighbor = cloud_energy[
        torch.tensor([cloud_index[i] for i in neighbor_ids], dtype=torch.long)
    ]
    n_true = train_n[true_rows_t].float()
    n_neighbor = train_n[neighbor_rows_t].float()
    delta_e = e_true - e_neighbor
    delta_n = n_true - n_neighbor
    delta = z_true - z_neighbor

    g = torch.Generator().manual_seed(int(args.seed))
    perm = torch.randperm(len(query_ids), generator=g)
    n_test = max(1, int(round(len(query_ids) * float(args.holdout))))
    n_test = min(n_test, len(query_ids) - 1)
    test_idx = perm[:n_test]
    train_idx = perm[n_test:]

    scores_true, components, mean, var_ratio = _pca_fit_transform(
        z_true[train_idx], int(args.n_components)
    )
    # Recompute train+test scores with the train-fit PCA.
    z_true_pca = _project(z_true, mean, components)
    z_neighbor_pca = _project(z_neighbor, mean, components)
    delta_pca = z_true_pca - z_neighbor_pca
    # Also project Δ with the same basis (equivalent to difference of scores).
    assert torch.allclose(delta_pca, _project(z_true, mean, components) - _project(z_neighbor, mean, components))

    k = int(components.shape[0])
    pc_corr = []
    for i in range(k):
        pc = z_true_pca[:, i]
        pc_corr.append(
            {
                "pc": i + 1,
                "var_ratio": float(var_ratio[i]),
                "corr_E": _pearson(pc, e_true),
                "corr_N": _pearson(pc, n_true),
                "corr_abs_delta_e": _pearson(delta_pca[:, i].abs(), delta_e.abs()),
                "corr_abs_delta_n": _pearson(delta_pca[:, i].abs(), delta_n.abs()),
            }
        )

    embed = TotalEnergyEmbedding(
        mean=float(args.energy_mean),
        std=float(args.energy_std),
        n_basis=int(args.energy_n_basis),
    )
    phi_e = embed(e_true).cpu()
    g2 = torch.Generator().manual_seed(int(args.seed) + 1)
    phi_shuf = embed(e_true[torch.randperm(e_true.numel(), generator=g2)]).cpu()

    def _split_r2(name: str, feat: torch.Tensor, target: torch.Tensor) -> dict:
        return {
            "name": name,
            "train_r2": _ols_r2(feat[train_idx], target[train_idx]),
            "test_r2": _ols_r2(feat[test_idx], target[test_idx]),
        }

    # Cumulative PC subsets: 2, 8, 16, k
    subsets = sorted({2, 8, 16, k})
    regressions = []
    for m in subsets:
        if m > k:
            continue
        regressions.append(
            _split_r2(f"delta_pca[:,:{m}] ~ phi(E)", phi_e, delta_pca[:, :m])
        )
        regressions.append(
            _split_r2(
                f"CONTROL delta_pca[:,:{m}] ~ phi(E_shuf)",
                phi_shuf,
                delta_pca[:, :m],
            )
        )
        regressions.append(
            _split_r2(f"delta_n ~ z_true_pca[:,:{m}]", z_true_pca[:, :m], delta_n)
        )
        regressions.append(
            _split_r2(f"E ~ z_true_pca[:,:{m}]", z_true_pca[:, :m], e_true)
        )
        regressions.append(
            _split_r2(f"N ~ z_true_pca[:,:{m}]", z_true_pca[:, :m], n_true)
        )

    # Distance in PCA space vs full space.
    l2_full = delta.norm(dim=-1)
    l2_pca = delta_pca.norm(dim=-1)
    cosine_full = (
        (z_true / z_true.norm(dim=-1, keepdim=True).clamp_min(1e-8))
        * (z_neighbor / z_neighbor.norm(dim=-1, keepdim=True).clamp_min(1e-8))
    ).sum(dim=-1)

    summary = {
        "space": space,
        "n_pairs": len(query_ids),
        "n_train": int(train_idx.numel()),
        "n_test": int(test_idx.numel()),
        "n_components": k,
        "cumulative_var": [float(var_ratio[:m].sum()) for m in subsets if m <= k],
        "cumulative_var_at": [m for m in subsets if m <= k],
        "mean_cosine_full": float(cosine_full.mean()),
        "mean_l2_full": float(l2_full.mean()),
        "mean_l2_pca": float(l2_pca.mean()),
        "corr_l2_full_vs_pca": _pearson(l2_full, l2_pca),
        "pc_correlations": pc_corr[:16],
        "regressions": regressions,
        "verdict_hints": {
            "top8_var": float(var_ratio[: min(8, k)].sum()),
            "energy_explains_delta_pca8_test_r2": next(
                r["test_r2"]
                for r in regressions
                if r["name"] == "delta_pca[:,:8] ~ phi(E)"
            ),
            "shuffle_delta_pca8_test_r2": next(
                r["test_r2"]
                for r in regressions
                if r["name"] == "CONTROL delta_pca[:,:8] ~ phi(E_shuf)"
            ),
            "N_from_pca8_test_r2": next(
                r["test_r2"] for r in regressions if r["name"] == "N ~ z_true_pca[:,:8]"
            ),
            "E_from_pca8_test_r2": next(
                r["test_r2"] for r in regressions if r["name"] == "E ~ z_true_pca[:,:8]"
            ),
        },
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))

    print(f"space={space} pairs={len(query_ids)} k={k}")
    print(
        "cum var:",
        ", ".join(
            f"{m}:{float(var_ratio[:m].sum()):.3f}" for m in subsets if m <= k
        ),
    )
    print(
        f"mean cosine={float(cosine_full.mean()):.4f}  "
        f"L2_full={float(l2_full.mean()):.4f}  L2_pca={float(l2_pca.mean()):.4f}"
    )
    print("PC correlations (first 8):")
    for row in pc_corr[:8]:
        print(
            f"  PC{row['pc']:02d} var={row['var_ratio']:.4f}  "
            f"corr_E={row['corr_E']:+.3f} corr_N={row['corr_N']:+.3f}  "
            f"|Δpc|↔|ΔN|={row['corr_abs_delta_n']:+.3f}"
        )
    print("regressions:")
    for row in regressions:
        if "delta_pca" in row["name"] or row["name"].startswith("N ~") or row["name"].startswith("E ~"):
            print(
                f"  {row['name']:48s}  train={row['train_r2']:7.4f}  "
                f"test={row['test_r2']:7.4f}"
            )
    hints = summary["verdict_hints"]
    print(
        "hint: "
        f"Δ_pca8~E R²={hints['energy_explains_delta_pca8_test_r2']:.4f}  "
        f"shuffle={hints['shuffle_delta_pca8_test_r2']:.4f}  "
        f"N~pca8={hints['N_from_pca8_test_r2']:.4f}  "
        f"E~pca8={hints['E_from_pca8_test_r2']:.4f}"
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
