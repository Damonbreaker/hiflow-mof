#!/usr/bin/env python3
"""Keep one crystal per query using query-side information only.

For every query the retrieved neighbour whose total energy is closest to the
query energy is kept (``neighbor_energy`` vs ``query_energy`` in queries.json).
No generated structure and no true test crystal is looked at, so the subset is a
legitimate inverse-design output. Replaces the rejected true-cell ranking of
``select_closest_candidate.py``.

    python after_break/scripts/select_energy_only.py --in DIR --out DIR_top1
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src, out = Path(args.src), Path(args.out)
    data = torch.load(src / "eval_gen.pt", map_location="cpu", weights_only=False)
    rows = json.loads((src / "queries.json").read_text())
    n_at = data["num_atoms"].long().view(-1)
    if len(rows) != n_at.shape[0]:
        raise SystemExit(f"{len(rows)} rows vs {n_at.shape[0]} crystals")
    best: dict[str, int] = {}
    for i, r in enumerate(rows):
        gap = abs(float(r["neighbor_energy"]) - float(r["query_energy"]))
        q = str(r["query_id"])
        if q not in best or gap < abs(
            float(rows[best[q]]["neighbor_energy"]) - float(rows[best[q]]["query_energy"])
        ):
            best[q] = i
    keep = sorted(best.values())
    offs = np.concatenate([[0], np.cumsum(n_at.numpy())])
    atom_idx = torch.as_tensor(
        np.concatenate([np.arange(offs[i], offs[i + 1]) for i in keep]), dtype=torch.long
    )
    sel = torch.as_tensor(keep, dtype=torch.long)
    new = dict(data)
    new["num_atoms"] = data["num_atoms"].view(-1)[sel]
    new["lengths"] = data["lengths"][sel]
    new["angles"] = data["angles"][sel]
    new["frac_coords"] = data["frac_coords"][atom_idx]
    new["atom_types"] = data["atom_types"].view(-1)[atom_idx]
    setting = dict(data.get("eval_setting", {}))
    setting["selection"] = "closest_neighbor_energy_only"
    new["eval_setting"] = setting
    out.mkdir(parents=True, exist_ok=True)
    torch.save(new, out / "eval_gen.pt")
    (out / "queries.json").write_text(json.dumps([rows[i] for i in keep], indent=2))
    print(f"kept {len(keep)} of {len(rows)} crystals -> {out}")


if __name__ == "__main__":
    main()
