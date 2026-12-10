"""Ablation 19b: energy-guided steer from property-cloud neighbors.

For each query energy ``e``:

1. Retrieve the ``k`` energy-nearest training crystals (optionally same N).
2. Steer each neighbor's lattice (and optional fractional coords) to reduce
   ``(f(M) - e)^2`` where ``f`` is Ablation-18 ``StructureCriticPrior`` or a
   simple N-linear energy proxy if no critic is given.
3. Write ``eval_gen.pt`` + ``queries.json`` for GenEval / critic ranking.

True CIF is never used. Same neighbor + different ``e`` yields different
steered lattices when ``f`` depends on geometry.

    python after_break/scripts/steer_neighbor_to_energy.py \\
        --cloud $ODAC_DATA_ROOT/property_cloud.pt \\
        --query-csv $ODAC_DATA_ROOT/test.csv \\
        --output-dir after_break/ablation_19_atommof_bb/results/steered_k5 \\
        --critic-run-dir $HYDRA_JOBS/singlerun/ablation_18_structure_critic/escn_critic \\
        --k 5 --max-queries 200 --steps 40 --same-n
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from after_break.property_cloud import PropertyCloud


def _crystal_data(frac, types, lengths, angles) -> Data:
    n = int(np.asarray(types).reshape(-1).shape[0])
    return Data(
        frac_coords=torch.as_tensor(frac, dtype=torch.float32).view(n, 3),
        atom_types=torch.as_tensor(types, dtype=torch.long).view(n),
        lengths=torch.as_tensor(lengths, dtype=torch.float32).view(1, 3),
        angles=torch.as_tensor(angles, dtype=torch.float32).view(1, 3),
        num_atoms=torch.tensor([n], dtype=torch.long),
    )


class _ProxyEnergy:
    """Fallback when Ablation-18 critic is unavailable: E ≈ a N + b from cloud."""

    def __init__(self, cloud: PropertyCloud) -> None:
        n = cloud.num_atoms.float()
        e = cloud.energy.float()
        # least squares e = a n + b
        x = torch.stack([n, torch.ones_like(n)], dim=1)
        coef, *_ = torch.linalg.lstsq(x, e.unsqueeze(-1))
        self.a = float(coef[0, 0])
        self.b = float(coef[1, 0])

    def predict(self, num_atoms: int, lengths, angles) -> float:
        # weak geometry term: volume proxy so steer can move lattice
        vol = float(np.prod(np.asarray(lengths, dtype=np.float64)))
        return self.a * float(num_atoms) + self.b + 1e-4 * vol


class _CriticEnergy:
    def __init__(self, run_dir: str, device: torch.device) -> None:
        from after_break.checkpoints import _load_run_from_hparams

        model, _, ckpt = _load_run_from_hparams(run_dir, device)
        if not hasattr(model, "predict_property"):
            raise SystemExit(f"{ckpt} is not a StructureCriticPrior")
        self.model = model.eval()
        self.device = device
        self.checkpoint = str(ckpt)

    @torch.no_grad()
    def predict_tensor(self, data: Data) -> torch.Tensor:
        batch = Batch.from_data_list([data]).to(self.device)
        return self.model.predict_property(batch).view(-1)[0]


def _eval_energy(
    frac,
    types,
    lengths,
    angles,
    *,
    critic: _CriticEnergy | None,
    proxy: _ProxyEnergy | None,
    device: torch.device,
) -> float:
    n = int(np.asarray(types).reshape(-1).shape[0])
    if critic is not None:
        data = _crystal_data(frac, types, lengths, angles).to(device)
        return float(critic.predict_tensor(data).item())
    assert proxy is not None
    return float(proxy.predict(n, lengths, angles))


def _steer_one(
    frac: np.ndarray,
    types: np.ndarray,
    lengths: np.ndarray,
    angles: np.ndarray,
    e_query: float,
    *,
    critic: _CriticEnergy | None,
    proxy: _ProxyEnergy | None,
    steps: int,
    lr_len: float,
    lr_ang: float,
    lr_frac: float,
    device: torch.device,
    fd_eps: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Finite-difference lattice steer (ASE/fairchem critics are often non-diff)."""
    del lr_frac  # reserved for a later differentiable atom decoder
    lengths = np.asarray(lengths, dtype=np.float64).copy()
    angles = np.asarray(angles, dtype=np.float64).copy()
    frac = np.asarray(frac, dtype=np.float64).copy()

    def objective(len_v, ang_v) -> float:
        e_hat = _eval_energy(
            frac, types, len_v, ang_v, critic=critic, proxy=proxy, device=device
        )
        return (e_hat - float(e_query)) ** 2

    e0 = _eval_energy(
        frac, types, lengths, angles, critic=critic, proxy=proxy, device=device
    )
    for _ in range(int(steps)):
        g_len = np.zeros(3, dtype=np.float64)
        g_ang = np.zeros(3, dtype=np.float64)
        base = objective(lengths, angles)
        for i in range(3):
            trial = lengths.copy()
            trial[i] += fd_eps
            g_len[i] = (objective(trial, angles) - base) / fd_eps
        for i in range(3):
            trial = angles.copy()
            trial[i] += fd_eps
            g_ang[i] = (objective(lengths, trial) - base) / fd_eps
        lengths = np.clip(lengths - lr_len * g_len, 1.0, None)
        angles = np.clip(angles - lr_ang * g_ang, 30.0, 150.0)
    e1 = _eval_energy(
        frac, types, lengths, angles, critic=critic, proxy=proxy, device=device
    )
    return frac, lengths, angles, e0, e1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cloud", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--critic-run-dir", default="")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-queries", type=int, default=200)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--lr-len", type=float, default=0.05)
    parser.add_argument("--lr-ang", type=float, default=0.1)
    parser.add_argument("--lr-frac", type=float, default=0.0)
    parser.add_argument("--same-n", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cloud = PropertyCloud.load(args.cloud)
    queries = pd.read_csv(args.query_csv)
    energy_col = next(
        (c for c in ("energy_total", "energy", "total_energy") if c in queries.columns),
        None,
    )
    if energy_col is None or "material_id" not in queries.columns:
        raise SystemExit("query CSV needs material_id and energy_total")

    device = torch.device(args.device)
    critic = None
    proxy = None
    if args.critic_run_dir:
        critic = _CriticEnergy(args.critic_run_dir, device)
        print(f"critic: {critic.checkpoint}", flush=True)
    else:
        proxy = _ProxyEnergy(cloud)
        print(f"proxy energy: E ≈ {proxy.a:.4f}*N + {proxy.b:.4f} (+vol)", flush=True)

    frac_out = []
    types_out = []
    lengths_out = []
    angles_out = []
    num_atoms_out = []
    jobs = []

    n_q = 0
    for row in queries.itertuples(index=False):
        if n_q >= int(args.max_queries):
            break
        qid = str(row.material_id)
        e_query = float(getattr(row, energy_col))
        true_n = int(getattr(row, "natoms", 0) or 0)
        same_n = true_n if args.same_n and true_n > 0 else None
        # Prefer same-N from query natoms; if missing, no N constraint.
        neighbors = cloud.nearest(
            e_query, k=int(args.k), num_atoms=same_n, exclude_id=qid
        )
        if not neighbors and same_n is not None:
            neighbors = cloud.nearest(e_query, k=int(args.k), exclude_id=qid)
        if not neighbors:
            continue
        n_q += 1
        for rank, nidx in enumerate(neighbors):
            geo = cloud.geometry(nidx)
            frac = geo["frac_coords"].numpy()
            types = geo["atom_types"].numpy()
            lengths = geo["lengths"].numpy()
            angles = geo["angles"].numpy()
            frac_s, len_s, ang_s, e0, e1 = _steer_one(
                frac,
                types,
                lengths,
                angles,
                e_query,
                critic=critic,
                proxy=proxy,
                steps=int(args.steps),
                lr_len=float(args.lr_len),
                lr_ang=float(args.lr_ang),
                lr_frac=float(args.lr_frac),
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
                    "neighbor_id": geo["material_id"],
                    "neighbor_rank": rank,
                    "e_neighbor": float(geo["energy_total"]),
                    "e_hat_start": e0,
                    "e_hat_end": e1,
                    "abs_err_start": abs(e0 - e_query),
                    "abs_err_end": abs(e1 - e_query),
                    "steered": True,
                }
            )
        if n_q % 20 == 0:
            print(f"steered queries {n_q}/{args.max_queries}", flush=True)

    if not jobs:
        raise SystemExit("no steered crystals")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "eval_setting": {
            "selection": {
                "rule": "energy_guided_steer_from_neighbor",
                "k": int(args.k),
                "steps": int(args.steps),
                "same_n": bool(args.same_n),
                "critic_run_dir": args.critic_run_dir or None,
                "n_queries": n_q,
                "n_crystals": len(jobs),
                "mean_abs_err_start": float(np.mean([j["abs_err_start"] for j in jobs])),
                "mean_abs_err_end": float(np.mean([j["abs_err_end"] for j in jobs])),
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
    (out_dir / "steer_summary.json").write_text(
        json.dumps(payload["eval_setting"]["selection"], indent=2)
    )
    sel = payload["eval_setting"]["selection"]
    print(
        f"wrote {len(jobs)} crystals  "
        f"mae |f-e| {sel['mean_abs_err_start']:.3f} → {sel['mean_abs_err_end']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
