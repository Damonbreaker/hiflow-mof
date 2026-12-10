"""Train + held-out-validate crystal-graph compatibility & latent energy ascent.

Trains strictly on ``train`` and gates both modules on held-out ``val`` (never
touches ``test``). Writes ``graph_energy_ascent.pt`` + ``ascent_val_report.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from after_break.checkpoints import load_prior_run
from after_break.graph_energy_ascent import (
    GraphEnergyCompatibilityScorer,
    LatentEnergyAscentPotential,
    encode_pooled_to_mu,
)
from after_break.property_cloud import PropertyCloud


def _build_hard_neg_pools(
    cloud: PropertyCloud,
    queries_e: torch.Tensor,
    queries_n: torch.Tensor,
    queries_ids: list[str],
    n_neg: int,
) -> torch.Tensor:
    """Return ``[Q, n_neg]`` indices into ``cloud`` (same-N energy-nearest, excl self)."""
    rows: list[list[int]] = []
    for qid, eq, nq in zip(queries_ids, queries_e.tolist(), queries_n.tolist()):
        hits = cloud.nearest(float(eq), k=int(n_neg), num_atoms=int(nq), exclude_id=str(qid))
        if len(hits) < int(n_neg):
            extra = cloud.nearest(float(eq), k=int(n_neg) * 2, exclude_id=str(qid))
            for h in extra:
                if h not in hits:
                    hits.append(h)
                if len(hits) >= int(n_neg):
                    break
        while len(hits) < int(n_neg):
            hits.append(hits[-1] if hits else 0)
        rows.append(hits[: int(n_neg)])
    return torch.tensor(rows, dtype=torch.long)


@torch.no_grad()
def _eval_scorer(
    scorer: GraphEnergyCompatibilityScorer,
    val_psi: torch.Tensor,
    val_e: torch.Tensor,
    val_n: torch.Tensor,
    train_psi: torch.Tensor,
    val_neg_idx: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    scorer.eval()
    losses, top1s, pair_wins = [], [], []
    n_val = val_psi.shape[0]
    for s in range(0, n_val, batch_size):
        e = min(s + batch_size, n_val)
        pos = val_psi[s:e].to(device)  # [B, D]
        neg = train_psi[val_neg_idx[s:e]].to(device)  # [B, M, D]
        cand = torch.cat([pos.unsqueeze(1), neg], dim=1)  # [B, 1+M, D]
        logits = scorer(cand, val_e[s:e].to(device), val_n[s:e].to(device))
        target = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
        losses.append(float(F.cross_entropy(logits, target).item()) * (e - s))
        top1s.append(float((logits.argmax(dim=-1) == 0).float().sum().item()))
        # Pairwise win rate: pos score > neg score across M hard negatives
        wins = (logits[:, :1] > logits[:, 1:]).float().mean(dim=-1).sum().item()
        pair_wins.append(float(wins))
    return {
        "nce_loss": sum(losses) / max(n_val, 1),
        "top1_acc": sum(top1s) / max(n_val, 1),
        "pairwise_win_rate": sum(pair_wins) / max(n_val, 1),
    }


def _stage2_decode_losses(
    prior,
    z: torch.Tensor,
    e_query: torch.Tensor,
    stoich_target: torch.Tensor,
) -> torch.Tensor:
    """KL-divergence / soft cross-entropy of Stage-2 composition head against true stoichiometry."""
    prop_emb = (
        prior.energy_cond(e_query.to(z.device))
        if getattr(prior, "energy_cond", None) is not None
        else None
    )
    out = prior.heads(z, prop_emb=prop_emb)
    log_probs = F.log_softmax(out["composition_logits"].float(), dim=-1)
    return -(stoich_target.to(z.device).float() * log_probs).sum(dim=-1).mean()


@torch.no_grad()
def _eval_ascent(
    ascent: LatentEnergyAscentPotential,
    prior,
    z_true: torch.Tensor,
    z_nbr: torch.Tensor,
    psi_nbr: torch.Tensor,
    e_query: torch.Tensor,
    e_nbr: torch.Tensor,
    num_atoms: torch.Tensor,
    stoich_true: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    ascent.eval()
    n = z_true.shape[0]
    l2_before, l2_after, ce_before, ce_after = 0.0, 0.0, 0.0, 0.0
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        zt = z_true[s:e].to(device)
        zn = z_nbr[s:e].to(device)
        pn = psi_nbr[s:e].to(device)
        eq = e_query[s:e].to(device)
        en = e_nbr[s:e].to(device)
        na = num_atoms[s:e].to(device)
        st = stoich_true[s:e].to(device)

        z_star = ascent.ascend(zn, pn, eq, en, na, create_graph=False)
        l2_before += float((zn - zt).norm(dim=-1).sum().item())
        l2_after += float((z_star - zt).norm(dim=-1).sum().item())
        if prior is not None:
            ce_before += float(_stage2_decode_losses(prior, zn, eq, st).item()) * (e - s)
            ce_after += float(_stage2_decode_losses(prior, z_star, eq, st).item()) * (e - s)
    return {
        "z_l2_before": l2_before / max(n, 1),
        "z_l2_after": l2_after / max(n, 1),
        "comp_ce_before": ce_before / max(n, 1) if prior is not None else float("nan"),
        "comp_ce_after": ce_after / max(n, 1) if prior is not None else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cloud", required=True, help="property_cloud_train.pt")
    parser.add_argument("--graph-index", required=True, help="crystal_graph_index.pt")
    parser.add_argument("--val-graph-cache", required=True, help="val_crystal_graph_cache.pt")
    parser.add_argument("--stage2-dir", default="", help="Ablation-7 Stage-2 run dir")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--hard-negs", type=int, default=15)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ascent-steps", type=int, default=5)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(int(args.seed))
    device = torch.device(args.device)
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cloud = PropertyCloud.load(args.cloud)
    tr = torch.load(args.graph_index, map_location="cpu", weights_only=False)
    va = torch.load(args.val_graph_cache, map_location="cpu", weights_only=False)

    tr_psi = tr["graph_unit"].float()
    tr_e = tr["energy"].float()
    tr_n = tr["num_atoms"].long()
    tr_stoich = tr["struct_desc"][:, :100].float()

    va_psi = va["graph_unit"].float()
    va_e = va["energy"].float()
    va_n = va["num_atoms"].long()
    va_stoich = va["struct_desc"][:, :100].float()

    t0 = time.time()
    print("building hard-negative same-N energy pools ...", flush=True)
    tr_neg = _build_hard_neg_pools(
        cloud, tr_e, tr_n, tr["material_ids"], int(args.hard_negs)
    )
    va_neg = _build_hard_neg_pools(
        cloud, va_e, va_n, va["material_ids"], int(args.hard_negs)
    )
    print(f"pools ready in {time.time() - t0:.1f}s", flush=True)

    graph_dim = int(tr_psi.shape[1])
    scorer = GraphEnergyCompatibilityScorer(graph_dim=graph_dim).to(device)
    opt_s = torch.optim.AdamW(scorer.parameters(), lr=float(args.lr), weight_decay=1e-4)

    best_scorer_state = {k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()}
    best_win = 0.0
    for ep in range(1, int(args.epochs) + 1):
        scorer.train()
        perm = torch.randperm(tr_psi.shape[0])
        for s in range(0, tr_psi.shape[0], int(args.batch_size)):
            idx = perm[s : s + int(args.batch_size)]
            pos = tr_psi[idx].to(device)
            neg = tr_psi[tr_neg[idx]].to(device)
            cand = torch.cat([pos.unsqueeze(1), neg], dim=1)
            logits = scorer(cand, tr_e[idx].to(device), tr_n[idx].to(device))
            target = torch.zeros(logits.shape[0], dtype=torch.long, device=device)
            loss = F.cross_entropy(logits, target)
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            opt_s.step()
        val_m = _eval_scorer(
            scorer, va_psi, va_e, va_n, tr_psi, va_neg, device, int(args.batch_size)
        )
        if val_m["pairwise_win_rate"] > best_win:
            best_win = val_m["pairwise_win_rate"]
            best_scorer_state = {
                k: v.detach().cpu().clone() for k, v in scorer.state_dict().items()
            }
        if ep in (1, 5, 10, int(args.epochs)):
            print(
                f"[scorer ep {ep:02d}] val_nce={val_m['nce_loss']:.4f} "
                f"top1={val_m['top1_acc']:.4f} (rand={1.0/(1+args.hard_negs):.4f}) "
                f"pair_win={val_m['pairwise_win_rate']:.4f}",
                flush=True,
            )
    scorer.load_state_dict(best_scorer_state)
    scorer_val = _eval_scorer(
        scorer, va_psi, va_e, va_n, tr_psi, va_neg, device, int(args.batch_size)
    )
    use_graph_scorer = bool(scorer_val["pairwise_win_rate"] > 0.53)

    # Module 2: Latent energy gradient ascent (if Stage-2 prior + mean_pool_uma available)
    prior = None
    if args.stage2_dir and Path(args.stage2_dir).is_dir():
        prior, _cfg, stage2_ckpt = load_prior_run(args.stage2_dir, device)
        for p in prior.parameters():
            p.requires_grad_(False)
        print(f"loaded frozen Stage-2 prior: {stage2_ckpt}", flush=True)

    latent_dim = int(prior.hparams.latent_dim) if prior is not None else 384
    ascent = LatentEnergyAscentPotential(
        latent_dim=latent_dim,
        graph_dim=graph_dim,
        ascent_steps=int(args.ascent_steps),
    ).to(device)
    use_latent_ascent = False
    ascent_val = {}

    if (
        prior is not None
        and tr.get("mean_pool_uma") is not None
        and va.get("mean_pool_uma") is not None
    ):
        with torch.no_grad():
            tr_z = encode_pooled_to_mu(prior, tr["mean_pool_uma"], tr_n).cpu()
            va_z = encode_pooled_to_mu(prior, va["mean_pool_uma"], va_n).cpu()

        tr_top1_nbr = tr_neg[:, 0]
        va_top1_nbr = va_neg[:, 0]

        opt_a = torch.optim.AdamW(ascent.parameters(), lr=float(args.lr), weight_decay=1e-4)
        base_val = _eval_ascent(
            ascent,
            prior,
            va_z,
            tr_z[va_top1_nbr],
            tr_psi[va_top1_nbr],
            va_e,
            tr_e[va_top1_nbr],
            va_n,
            va_stoich,
            device,
            int(args.batch_size),
        )
        best_score = base_val["z_l2_before"] + base_val["comp_ce_before"]
        best_ascent_state = {
            k: v.detach().cpu().clone() for k, v in ascent.state_dict().items()
        }

        for ep in range(1, int(args.epochs) + 1):
            ascent.train()
            perm = torch.randperm(tr_z.shape[0])
            for s in range(0, tr_z.shape[0], int(args.batch_size)):
                idx = perm[s : s + int(args.batch_size)]
                nbr_i = tr_top1_nbr[idx]
                zt = tr_z[idx].to(device)
                zn = tr_z[nbr_i].to(device)
                pn = tr_psi[nbr_i].to(device)
                eq = tr_e[idx].to(device)
                en = tr_e[nbr_i].to(device)
                na = tr_n[idx].to(device)
                st = tr_stoich[idx].to(device)

                z_star = ascent.ascend(zn, pn, eq, en, na, create_graph=True)
                loss_l2 = F.smooth_l1_loss(z_star, zt)
                loss_ce = _stage2_decode_losses(prior, z_star, eq, st)
                loss = loss_l2 + 0.5 * loss_ce
                opt_a.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ascent.parameters(), 1.0)
                opt_a.step()

            cur_val = _eval_ascent(
                ascent,
                prior,
                va_z,
                tr_z[va_top1_nbr],
                tr_psi[va_top1_nbr],
                va_e,
                tr_e[va_top1_nbr],
                va_n,
                va_stoich,
                device,
                int(args.batch_size),
            )
            cur_score = cur_val["z_l2_after"] + cur_val["comp_ce_after"]
            if cur_score < best_score - 1e-4:
                best_score = cur_score
                best_ascent_state = {
                    k: v.detach().cpu().clone() for k, v in ascent.state_dict().items()
                }
            if ep in (1, 5, 10, int(args.epochs)):
                print(
                    f"[ascent ep {ep:02d}] val z_l2 {cur_val['z_l2_before']:.4f}→{cur_val['z_l2_after']:.4f} "
                    f"comp_ce {cur_val['comp_ce_before']:.4f}→{cur_val['comp_ce_after']:.4f}",
                    flush=True,
                )

        ascent.load_state_dict(best_ascent_state)
        ascent_val = _eval_ascent(
            ascent,
            prior,
            va_z,
            tr_z[va_top1_nbr],
            tr_psi[va_top1_nbr],
            va_e,
            tr_e[va_top1_nbr],
            va_n,
            va_stoich,
            device,
            int(args.batch_size),
        )
        use_latent_ascent = bool(
            ascent_val["z_l2_after"] < ascent_val["z_l2_before"] - 1e-3
            and ascent_val["comp_ce_after"] <= ascent_val["comp_ce_before"] - 1e-4
        )

    metrics = {
        "scorer_val": scorer_val,
        "use_graph_scorer": use_graph_scorer,
        "ascent_val": ascent_val,
        "use_latent_ascent": use_latent_ascent,
    }
    ckpt_out = out_dir / "graph_energy_ascent.pt"
    torch.save(
        {
            "graph_dim": graph_dim,
            "latent_dim": latent_dim,
            "scorer_hidden": 256,
            "ascent_hidden": 384,
            "ascent_steps": int(args.ascent_steps),
            "scorer_state": scorer.cpu().state_dict(),
            "ascent_state": ascent.cpu().state_dict(),
            "use_graph_scorer": use_graph_scorer,
            "use_latent_ascent": use_latent_ascent,
            "metrics": metrics,
        },
        ckpt_out,
    )
    rep_out = out_dir / "ascent_val_report.json"
    rep_out.write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"wrote {ckpt_out}", flush=True)


if __name__ == "__main__":
    main()
