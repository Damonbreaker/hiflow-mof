#!/usr/bin/env python3
"""Score Ablation-27 refined CIFs vs neighbours.

Primary geometric checks (always):
  - min pairwise distance (Å)
  - fraction of atoms with a neighbour within covalent cutoff
  - RMS displacement neighbour → refined (already in results)

Optional: Ab20 property critic if --critic is a checkpoint directory.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list


def geom_stats(cif: str) -> dict:
    atoms = read(io.StringIO(cif), format="cif")
    assert isinstance(atoms, Atoms)
    n = len(atoms)
    if n < 2:
        return {"natoms": n, "min_dist": float("nan"), "frac_bonded": 0.0}
    i, j, d = neighbor_list("ijd", atoms, natural_cutoffs(atoms, mult=1.2))
    # unique undirected pairs for min dist among bonded; also all-pair min via PBC
    # cheap all-pair mic via ASE get_all_distances
    D = atoms.get_all_distances(mic=True)
    np.fill_diagonal(D, np.inf)
    min_dist = float(D.min()) if n else float("nan")
    bonded = set()
    for a, b in zip(i, j):
        bonded.add(int(a))
        bonded.add(int(b))
    return {
        "natoms": n,
        "min_dist": min_dist,
        "frac_bonded": float(len(bonded) / n),
        "n_bonds": int(len(i) // 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True, help="refine.py output dir")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--min-dist-floor", type=float, default=0.6)
    args = ap.parse_args()
    res_path = args.results / "results.json"
    blob = json.loads(res_path.read_text())
    rows = blob["rows"]
    scored = []
    for r in rows:
        if "error" in r:
            scored.append({**r, "ok": False})
            continue
        nei = (args.results / r["neighbour_cif"]).read_text()
        ref = (args.results / r["refined_cif"]).read_text()
        g_n = geom_stats(nei)
        g_r = geom_stats(ref)
        ok = g_r["min_dist"] >= args.min_dist_floor and g_r["frac_bonded"] > 0.5
        scored.append(
            {
                **{k: r[k] for k in r if k not in ("error",)},
                "nei_min_dist": g_n["min_dist"],
                "ref_min_dist": g_r["min_dist"],
                "nei_frac_bonded": g_n["frac_bonded"],
                "ref_frac_bonded": g_r["frac_bonded"],
                "clash_free": bool(g_r["min_dist"] >= args.min_dist_floor),
                "ok": bool(ok),
            }
        )

    ok_rows = [r for r in scored if r.get("ok")]
    summary = {
        "n": len(scored),
        "n_ok": len(ok_rows),
        "frac_ok": float(len(ok_rows) / max(len(scored), 1)),
        "mean_ref_min_dist": float(np.nanmean([r.get("ref_min_dist", np.nan) for r in scored])),
        "mean_chunk_rms": float(
            np.nanmean([r.get("mean_chunk_rms", np.nan) for r in scored if "mean_chunk_rms" in r])
        ),
    }
    out = args.out or (args.results / "scores.json")
    out.write_text(json.dumps({"summary": summary, "rows": scored}, indent=2))
    pd.DataFrame(scored).to_csv(Path(out).with_suffix(".csv"), index=False)
    print(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
