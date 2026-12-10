#!/usr/bin/env python3
"""Sweep solver × n_passes on the frozen base Ab32 ckpt (read-only) for the 20 UMA MOFs.

Fast path: bond/clash geometry metrics only. Optional ``--uma`` runs UMA on the best setting.

  python sweep_ab32_inference.py --bridge-dir B --ckpt hydra/.../ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt \
      --out-dir B/ab32_infer_sweep --n-structures 20

Never overwrites the base checkpoint.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A30 = HERE.parent / "ablation_30_dual_enc_jepa"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A30))
import halo as H  # noqa: E402
import metrics as M  # noqa: E402
from refine_sequential import refine_cell, atoms_to_cif  # noqa: E402
from seq_flow import SeqPhysFlow  # noqa: E402


def score_geom(Z, frac_in, frac_out, cell) -> dict:
    from ase import Atoms

    a0 = Atoms(numbers=Z, scaled_positions=frac_in, cell=cell, pbc=True)
    a1 = Atoms(numbers=Z, scaled_positions=frac_out, cell=cell, pbc=True)
    return {
        "min_dist_in": M.min_dist(a0),
        "min_dist_out": M.min_dist(a1),
        "max_shift": M.max_min_image_shift(a0, a1)[0],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--bridge-dir", type=Path, required=True)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-structures", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--solvers", default="euler,heun")
    ap.add_argument("--passes", default="1,2,3")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--uma", action="store_true", help="after sweep, UMA-relax the best setting")
    ap.add_argument("--uma-checkpoint", default="")
    args = ap.parse_args()

    if "ablation_31" in str(args.ckpt):
        raise SystemExit("refusing Ab31 ckpt")
    bridge = args.bridge_dir.resolve()
    out = args.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    from uma_relax_mofs import collect

    items = collect(bridge, True, args.seed)[: args.n_structures]
    q = pd.read_csv(bridge / "ab31_queries.csv")
    q["query_id"] = q["query_id"].astype(str)
    ycol = "y" if "y" in q.columns else "prop_y"
    ymap = dict(zip(q["query_id"], pd.to_numeric(q[ycol], errors="coerce")))

    model = SeqPhysFlow.load_bundle(str(args.ckpt), map_location=args.device).to(args.device)
    blob = __import__("torch").load(args.ckpt, map_location="cpu", weights_only=False)
    y_mean, y_std = float(blob.get("y_mean", 0.0)), float(blob.get("y_std", 1.0)) or 1.0

    solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]
    passes = [int(x) for x in args.passes.split(",") if x.strip()]
    rows = []
    t0 = time.time()
    for solver in solvers:
        for n_pass in passes:
            tag = f"{solver}_p{n_pass}"
            odir = out / tag
            odir.mkdir(parents=True, exist_ok=True)
            md_in, md_out, shifts = [], [], []
            for it in items:
                qid = it["query_id"]
                rec, Z, frac, cell = H.cif_to_record(it["pre"])
                frac_out, info = refine_cell(
                    model, Z, frac, cell, y=float(ymap.get(qid, float("nan"))),
                    y_mean=y_mean, y_std=y_std, n_steps=args.n_steps, n_passes=n_pass,
                    noise_scale=0.0, device=args.device, seed=0, rec=rec, solver=solver,
                )
                g = score_geom(Z, frac, frac_out, cell)
                md_in.append(g["min_dist_in"])
                md_out.append(g["min_dist_out"])
                shifts.append(g["max_shift"])
                (odir / f"{qid}_refined.cif").write_text(atoms_to_cif(Z, frac_out, cell))
            rec = {
                "tag": tag,
                "solver": solver,
                "n_passes": n_pass,
                "n": len(items),
                "median_min_dist_in": float(np.median(md_in)),
                "median_min_dist_out": float(np.median(md_out)),
                "frac_min_dist_ge_0.6": float(np.mean(np.array(md_out) >= 0.6)),
                "frac_min_dist_ge_0.85": float(np.mean(np.array(md_out) >= 0.85)),
                "median_max_shift": float(np.median(shifts)),
                "score": float(np.mean(np.array(md_out) >= 0.6)) - 0.01 * float(np.median(shifts)),
                "out_dir": str(odir),
            }
            rows.append(rec)
            print(json.dumps(rec), flush=True)
    rows = sorted(rows, key=lambda r: (-r["score"], -r["median_min_dist_out"]))
    best = rows[0]
    summary = {"ckpt": str(args.ckpt), "bridge": str(bridge), "sec": round(time.time() - t0, 1),
               "best": best, "rows": rows}
    (out / "sweep_summary.json").write_text(json.dumps(summary, indent=2))
    md = ["# Ab32 inference sweep (frozen base ckpt)", "",
          f"Best: **{best['tag']}** (solver={best['solver']}, n_passes={best['n_passes']})", "",
          "| setting | median min_dist out | ≥0.6 | ≥0.85 | median max shift |",
          "|---|---|---|---|---|"]
    for r in rows:
        md.append(
            f"| {r['tag']} | {r['median_min_dist_out']:.3f} | {100*r['frac_min_dist_ge_0.6']:.1f}% | "
            f"{100*r['frac_min_dist_ge_0.85']:.1f}% | {r['median_max_shift']:.3f} |"
        )
    (out / "sweep_summary.md").write_text("\n".join(md) + "\n")
    print("best ->", best["tag"], "wrote", out / "sweep_summary.md")

    if args.uma:
        # point uma_compare at the best refine dir as stage ab32
        import subprocess
        cmd = [
            sys.executable, "-u", str(HERE / "uma_compare_stages.py"),
            "--bridge-dir", str(bridge), "--ab32-dir", best["out_dir"],
            "--out-dir", str(out / "uma_best"), "--n-structures", str(args.n_structures),
            "--stages", "pre,ab32", "--device", args.device,
        ]
        if args.uma_checkpoint:
            cmd += ["--checkpoint", args.uma_checkpoint]
        print("+", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
