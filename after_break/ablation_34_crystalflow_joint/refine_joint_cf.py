#!/usr/bin/env python3
"""Joint (k, F, A) refinement of PORMake CIFs with a ``train_joint_cf.py`` checkpoint (Ablation 34). Outputs go ONLY under this
directory. Same manifest contract as ``refine_joint.py`` (so ``eval_joint_cf.py`` consumes both).

  python refine_joint_cf.py --ckpt ckpt/smoke_C/joint_cf.pt --cifs a.cif b.cif --y 1.2 --out-dir results/refined_smoke_C
  python refine_joint_cf.py --ckpt $CK --bridge-dir $PAPER_BRIDGE_MS3ALL --n-total 60 --out-dir results/panel60_C   # PRAGYA
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
for _p in (AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm", HERE, AFTER_BREAK / "paper_artifacts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import halo as H  # noqa: E402
import sandbox as SB  # noqa: E402
from joint_crystalflow import load_cf_model, refine_cell_cf  # noqa: E402
from refine_joint import _safe, write_cif  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cifs", nargs="*", default=[])
    ap.add_argument("--y", type=float, default=float("nan"))
    ap.add_argument("--y-list", type=float, nargs="*", default=None)
    ap.add_argument("--bridge-dir", type=Path, default=None, help="PRAGYA: same strict-novel panel as run_uma_scaled_panel.py")
    ap.add_argument("--n-total", type=int, default=60)
    ap.add_argument("--panel-seed", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--atom-type-mode", choices=["fixed", "valence_masked", "unconstrained"], default=None, help="override the ckpt's mode")
    ap.add_argument("--freeze-types", action="store_true")
    ap.add_argument("--no-lattice", action="store_true", help="coordinates (+types) only, keep the PORMake cell (control)")
    ap.add_argument("--hardflow", action="store_true", help="HardFlow d_min projection for t >= --t-start")
    ap.add_argument("--d-min", type=float, default=0.85)
    ap.add_argument("--t-start", type=float, default=0.5)
    ap.add_argument("--schedule", choices=["sequential", "joint"], default="sequential")
    ap.add_argument("--lattice-stages", nargs="*", default=["linker"])
    ap.add_argument("--move-single-metals", action="store_true")
    ap.add_argument("--sigma-a", type=float, default=None)
    ap.add_argument("--shuffle-y", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out_dir = SB.assert_writable(args.out_dir)
    snap = SB.snapshot()
    model, y_mean, y_std = load_cf_model(args.ckpt, args.device, args.atom_type_mode)
    if args.bridge_dir is not None:
        from run_uma_scaled_panel import gather_strict_novel_panel, shard_items

        items = shard_items(gather_strict_novel_panel(args.bridge_dir.resolve(), args.n_total, args.panel_seed), args.shard_idx, args.n_shards)
        work = [{"query_id": it["query_id"], "cif": it["as_assembled"], "y": it["y"], "panel": it} for it in items]
    else:
        ys = args.y_list or [args.y] * len(args.cifs)
        if len(ys) != len(args.cifs):
            raise SystemExit("--y-list must match --cifs")
        work = [{"query_id": Path(c).stem, "cif": str(c), "y": float(v), "panel": {"as_assembled": str(c)}} for c, v in zip(args.cifs, ys)]
    if not work:
        raise SystemExit("nothing to refine (give --cifs or --bridge-dir)")
    if args.shuffle_y:
        perm = np.random.default_rng(args.seed + 17).permutation(len(work))
        for w, v in zip(work, [work[i]["y"] for i in perm]):
            w["y"] = v
    rows, manifest, t0 = [], {}, time.time()
    for k, w in enumerate(work):
        qid = w["query_id"]
        try:
            _, Z, frac, cell = H.cif_to_record(w["cif"])
            if not np.isfinite(w["y"]):
                raise ValueError("y* is NaN")
            Zn, fr, cl, info = refine_cell_cf(
                model, Z, frac, cell, y=w["y"], y_mean=y_mean, y_std=y_std, n_steps=args.n_steps, cfg_scale=args.cfg_scale, device=args.device,
                seed=args.seed, freeze_types=args.freeze_types, flow_lattice=not args.no_lattice, hardflow=args.hardflow, d_min=args.d_min,
                t_start=args.t_start, schedule=args.schedule, lattice_stages=tuple(args.lattice_stages), move_single_metals=args.move_single_metals,
                sigma_a=args.sigma_a,
            )
            out_cif = out_dir / f"{_safe(qid)}__joint.cif"
            write_cif(out_cif, Zn, fr, cl)
            rows.append({"query_id": qid, "y": w["y"], "joint_cif": str(out_cif), "status": "ok", **info})
            manifest[qid] = {**{kk: vv for kk, vv in w["panel"].items() if isinstance(vv, str)}, "joint": str(out_cif), "y": w["y"]}
        except Exception as e:  # noqa: BLE001
            rows.append({"query_id": qid, "status": f"error:{type(e).__name__}:{str(e)[:160]}"})
        if (k + 1) % 5 == 0 or k + 1 == len(work):
            print(f"[joint-cf refine] {k + 1}/{len(work)} ({time.time() - t0:.0f}s)", flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {
        "ckpt": str(args.ckpt), "atom_type_mode": model.cfg.atom_type_mode, "flow_lattice": bool(model.cfg.flow_lattice and not args.no_lattice),
        "hardflow": args.hardflow, "schedule": args.schedule, "shuffle_y": args.shuffle_y, "n_structures": len(work), "n_ok": len(ok),
        "median_volume_ratio_pred": float(np.median([r["volume_ratio_pred"] for r in ok])) if ok else None,
        "median_frac_type_changed": float(np.median([r["frac_type_changed"] for r in ok])) if ok else None,
        "errors": [r for r in rows if r["status"] != "ok"][:5], "protected_files_check": SB.verify_unchanged(snap),
    }
    SB.write_json(out_dir / f"results_shard{args.shard_idx:02d}.json", {"summary": summary, "rows": rows})
    SB.write_json(out_dir / f"manifest_shard{args.shard_idx:02d}.json", manifest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
