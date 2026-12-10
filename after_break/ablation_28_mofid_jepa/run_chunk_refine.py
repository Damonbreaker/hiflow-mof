#!/usr/bin/env python3
"""Handoff: JEPA-assembled templates → Ablation-27 chunk CrystalFlow refine.

Reads ``generate_mofid.py`` CSV (assemble_id), pulls CIFs from ``--pool`` CSV,
runs Ab27 ``refine_cell`` conditioned on query y.

    python run_chunk_refine.py \\
      --pred results/pred_mofid_co2.csv \\
      --pool data/.../train.csv \\
      --chunk-ckpt ../ablation_27.../chunk_flow.pt \\
      --out results/refine_jepa_co2
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ablation_27_chunk_flow"))

from chunks import cell_from_cif  # noqa: E402
from local_flow import ChunkFlow  # noqa: E402
from refine import atoms_to_cif, refine_cell  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--pool", type=Path, required=True, help="CIF CSV (train)")
    ap.add_argument("--chunk-ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--noise-scale", type=float, default=0.3)
    ap.add_argument("--freeze-frac", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred)
    if args.limit:
        pred = pred.head(args.limit)
    pool = pd.read_csv(args.pool, dtype={"material_id": str})
    by_id = {str(r.material_id): r for _, r in pool.iterrows()}

    device = torch.device(args.device)
    blob = torch.load(args.chunk_ckpt, map_location=device, weights_only=False)
    model = ChunkFlow.load_bundle(args.chunk_ckpt, map_location=device).to(device)
    y_mean = float(blob.get("y_mean", 0.0))
    y_std = float(blob.get("y_std", 1.0)) or 1.0

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, r in tqdm(pred.iterrows(), total=len(pred), desc="jepa→chunk"):
        aid = str(r.get("assemble_id", ""))
        if not aid or aid not in by_id:
            rows.append({**r.to_dict(), "error": f"missing assemble {aid}"})
            continue
        neigh = by_id[aid]
        yq = float(r["y"])
        try:
            Z, frac, cell = cell_from_cif(str(neigh["cif"]))
            Z2, frac2, cell2, info = refine_cell(
                model,
                Z,
                frac,
                cell,
                y=yq,
                y_mean=y_mean,
                y_std=y_std,
                n_steps=args.n_steps,
                noise_scale=args.noise_scale,
                freeze_frac=args.freeze_frac,
                device=device,
                n_min=1,
                n_max=40,
            )
            stem = str(r["query_id"]).replace("/", "_")
            (args.out / f"{stem}_refined.cif").write_text(atoms_to_cif(Z2, frac2, cell2))
            (args.out / f"{stem}_assemble.cif").write_text(str(neigh["cif"]))
            rows.append(
                {
                    **{k: r[k] for k in r.index},
                    "refined_cif": f"{stem}_refined.cif",
                    "assemble_cif": f"{stem}_assemble.cif",
                    **info,
                }
            )
        except Exception as e:  # noqa: BLE001
            rows.append({**r.to_dict(), "error": str(e)})

    summary = {
        "n": len(rows),
        "n_ok": sum(1 for x in rows if "error" not in x),
        "chunk_ckpt": str(args.chunk_ckpt),
        "pred": str(args.pred),
    }
    (args.out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
