"""Rank Ablation-7-style k neighbor samples by |E_hat - e_query|.

Does **not** use the true CIF. Requires an Ablation-18 StructureCriticPrior
checkpoint. Writes ``eval_gen.pt`` + ``selection.json`` for GenEval.

    python after_break/scripts/rank_by_property_critic.py \\
        --run-dir hydra/.../ablation_18_structure_critic/escn_critic \\
        --gen-dir path/to/generated_property_k5_q1000 \\
        --query-csv data/odac_nle150/test.csv \\
        --output-dir path/to/ranked_by_critic
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Batch, Data

from after_break.checkpoints import _load_run_from_hparams


def _numpy(value) -> np.ndarray:
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _crystal_data(frac, types, lengths, angles) -> Data:
    n = int(np.asarray(types).reshape(-1).shape[0])
    return Data(
        frac_coords=torch.as_tensor(frac, dtype=torch.float32).view(n, 3),
        atom_types=torch.as_tensor(types, dtype=torch.long).view(n),
        lengths=torch.as_tensor(lengths, dtype=torch.float32).view(1, 3),
        angles=torch.as_tensor(angles, dtype=torch.float32).view(1, 3),
        num_atoms=torch.tensor([n], dtype=torch.long),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", required=True, help="Ablation-18 hydra run dir")
    parser.add_argument("--gen-dir", required=True)
    parser.add_argument("--query-csv", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    gen_dir = Path(args.gen_dir).resolve()
    out_dir = Path(args.output_dir).resolve()
    if gen_dir == out_dir:
        raise SystemExit("--output-dir must differ from --gen-dir")

    model, _cfg, checkpoint = _load_run_from_hparams(args.run_dir, torch.device(args.device))
    if not hasattr(model, "predict_property"):
        raise SystemExit(
            f"{checkpoint} is {model.__class__.__name__}; need StructureCriticPrior"
        )
    model.eval()

    payload = torch.load(gen_dir / "eval_gen.pt", map_location="cpu", weights_only=False)
    jobs = json.loads((gen_dir / "queries.json").read_text())
    num_atoms = _numpy(payload["num_atoms"]).astype(np.int64).reshape(-1)
    if len(jobs) != int(num_atoms.shape[0]):
        raise SystemExit(
            f"queries.json has {len(jobs)} rows but eval_gen.pt has {num_atoms.shape[0]}"
        )
    frac = _numpy(payload["frac_coords"])
    types = _numpy(payload["atom_types"]).reshape(-1)
    lengths = _numpy(payload["lengths"])
    angles = _numpy(payload["angles"])

    table = pd.read_csv(args.query_csv)
    if "material_id" not in table.columns:
        raise SystemExit("query CSV needs material_id")
    energy_col = None
    for cand in ("energy_total", "energy", "total_energy"):
        if cand in table.columns:
            energy_col = cand
            break
    if energy_col is None:
        raise SystemExit("query CSV needs energy_total (or energy) for e_query")
    table["material_id"] = table["material_id"].astype(str)
    energy_by_id = {
        str(row.material_id): float(getattr(row, energy_col))
        for row in table.itertuples(index=False)
    }

    spans = []
    offset = 0
    for count in num_atoms.tolist():
        count = int(count)
        spans.append((offset, offset + count))
        offset += count

    groups: dict[str, list[int]] = defaultdict(list)
    for index, job in enumerate(jobs):
        groups[str(job["query_id"])].append(index)
    order = list(dict.fromkeys(str(job["query_id"]) for job in jobs))

    device = torch.device(args.device)
    chosen = []
    records = []
    abs_errs = []
    for query_id in order:
        if query_id not in energy_by_id:
            raise SystemExit(f"missing energy for query_id={query_id}")
        e_query = float(energy_by_id[query_id])
        best = None
        for index in groups[query_id]:
            start, stop = spans[index]
            data = _crystal_data(
                frac[start:stop], types[start:stop], lengths[index], angles[index]
            )
            batch = Batch.from_data_list([data]).to(device)
            with torch.no_grad():
                e_hat = float(model.predict_property(batch).view(-1)[0].item())
            err = abs(e_hat - e_query)
            cand = (err, index, e_hat)
            if best is None or cand[0] < best[0]:
                best = cand
        err, index, e_hat = best
        abs_errs.append(err)
        chosen.append(index)
        record = dict(jobs[index])
        record.update(
            {
                "candidate_index": index,
                "n_candidates": len(groups[query_id]),
                "e_query": e_query,
                "e_hat": e_hat,
                "abs_err": err,
                "rule": "min_abs_property_error",
            }
        )
        records.append(record)
        if len(records) % 100 == 0:
            print(f"ranked {len(records)}/{len(order)}", flush=True)

    take_frac = [frac[spans[index][0] : spans[index][1]] for index in chosen]
    setting = dict(payload.get("eval_setting") or {})
    setting["selection"] = {
        "rule": "property_critic_min_abs_err",
        "run_dir": str(Path(args.run_dir).resolve()),
        "checkpoint": str(checkpoint),
        "n_queries": len(chosen),
        "n_candidates": len(jobs),
        "mae_abs_err": float(np.mean(abs_errs)) if abs_errs else float("nan"),
        "median_abs_err": float(np.median(abs_errs)) if abs_errs else float("nan"),
    }
    out = {
        "eval_setting": setting,
        "frac_coords": torch.as_tensor(np.concatenate(take_frac, axis=0), dtype=torch.float32),
        "num_atoms": torch.as_tensor(num_atoms[chosen], dtype=torch.long),
        "atom_types": torch.as_tensor(
            np.concatenate([types[spans[index][0] : spans[index][1]] for index in chosen], axis=0),
            dtype=torch.long,
        ),
        "lengths": torch.as_tensor(lengths[chosen], dtype=torch.float32),
        "angles": torch.as_tensor(angles[chosen], dtype=torch.float32),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(out, out_dir / "eval_gen.pt")
    (out_dir / "selection.json").write_text(json.dumps(records, indent=2))
    print(
        f"kept {len(chosen)} of {len(jobs)}  "
        f"mae_abs_err {setting['selection']['mae_abs_err']:.4f}  "
        f"median {setting['selection']['median_abs_err']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
