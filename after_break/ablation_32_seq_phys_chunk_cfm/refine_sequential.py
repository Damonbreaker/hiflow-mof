#!/usr/bin/env python3
"""Ab32 sequential halo refine: PORMake CIF -> Stage 1 (metal SBUs) -> Stage 2 (linkers) [-> extra pass].

* Stage 1 flows every metal-cluster chunk with n >= 2 conditioned on its periodic halo + y*. Single-atom metals
  (n == 1) are never moved (clean anchors). New metal coordinates are written back into the periodic cell.
* Stage 2 RE-BUILDS every linker's periodic halo from that updated cell, then flows each linker given the
  updated metal anchors + y*.
* ``--n-passes 2`` repeats Stage 1 + Stage 2 once more from the updated cell (one extra coupled polish).
* Default ``--noise-scale 0``: deterministic Euler ODE from the (strained) PORMake geometry; halo atoms are
  never perturbed and are returned bit-identical; no post-hoc clash relief is applied.
* Lattice is inherited from the input CIF (as Ab31 ``--lattice-mode inherit``); atoms not belonging to a flowed
  chunk (n==1 metals, guests, chunks with n > 40, ...) keep their exact input coordinates.

Inputs (one of):
  --cifs a.cif b.cif --y 1.2                      explicit CIFs, one y* for all (or --y-list)
  --queries ab31_queries.csv                      rows with cif TEXT or cif_path, y, query_id
  --bridge-dir B --n-structures 20 --seed 0       the SAME structures (and order) as uma_relax_mofs.py picks
Outputs: <out>/<stem>_refined.cif and <out>/results.json (Ab31-style: rows[].query_id / refined_cif).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
sys.path.insert(0, str(HERE))
import halo as H  # noqa: E402
import metrics as M  # noqa: E402
from halo_data import collate_halo, to_device  # noqa: E402
from seq_flow import SeqPhysFlow  # noqa: E402

STAGES = ("metal", "linker")


def atoms_to_cif(Z: np.ndarray, frac: np.ndarray, cell: np.ndarray) -> str:
    from ase import Atoms
    from ase.io import write

    buf = io.BytesIO()
    write(buf, Atoms(numbers=Z, scaled_positions=frac, cell=cell, pbc=True), format="cif")
    return buf.getvalue().decode("utf-8")


def refine_cell(
    model,
    Z: np.ndarray,
    frac: np.ndarray,
    cell: np.ndarray,
    *,
    y: float,
    y_mean: float = 0.0,
    y_std: float = 1.0,
    n_steps: int = 50,
    noise_scale: float = 0.0,
    n_passes: int = 1,
    cfg_scale: float = 1.0,
    device: str | torch.device = "cpu",
    n_max: int = H.N_MAX,
    batch_size: int = 64,
    seed: int = -1,
    trace: list | None = None,
    rec: "H.CellRecord | None" = None,
    solver: str = "euler",
    parallel_stages: bool = False,
) -> tuple[np.ndarray, dict]:
    """Return (frac_out, info). ``trace`` (optional list) records per-chunk in/out/halo data for tests.

    ``parallel_stages``: within each pass, build every stage's halo from the *pass-start* cell and write
    updates only after both metal and linker stages finish (w/o sequential order ablation).
    """
    cell = np.asarray(cell, dtype=np.float64)
    if rec is None:
        rec = H.build_cell_record(Z, frac, cell, y=y)
        rec.cell = cell
    cfg = getattr(model, "cfg", None)
    r_halo = float(getattr(cfg, "r_halo", H.R_HALO))
    max_halo = int(getattr(cfg, "max_halo", H.MAX_HALO))
    if getattr(cfg, "no_halo", False):
        r_halo = 0.0
        max_halo = 0
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed >= 0 else None
    ystd = (float(y) - y_mean) / (y_std if abs(y_std) > 1e-8 else 1.0) if np.isfinite(y) else 0.0

    rel0 = rec.rel.copy()
    rel = rec.rel.copy()
    touched = np.zeros(len(rec.sbu), dtype=bool)
    info: dict = {
        "n_passes": int(n_passes),
        "stages": [],
        "noise_scale": float(noise_scale),
        "solver": str(solver),
        "parallel_stages": bool(parallel_stages),
    }
    if hasattr(model, "eval"):
        model.eval()
    for p in range(int(n_passes)):
        rel_pass = rel.copy()  # halo source for this pass when parallel_stages
        pending: dict[int, np.ndarray] = {}
        for stage in STAGES:
            ids = H.chunk_ids(rec, stage, n_max)
            rec_stage = {"pass": p + 1, "stage": stage, "n_chunks": len(ids), "n_halo_mean": 0.0}
            if not ids:
                info["stages"].append(rec_stage)
                continue
            halo_src = rel_pass if parallel_stages else rel
            halos = H.build_halos(rec, halo_src, ids, r_halo=r_halo, max_halo=max_halo)
            items = []
            for s in ids:
                it = H.sample_dict(rec, halo_src, s, halos[s], y=y)
                it["y_std"] = ystd
                items.append(it)
            rec_stage["n_halo_mean"] = float(np.mean([len(it["hz"]) for it in items])) if items else 0.0
            new_rel: dict[int, np.ndarray] = {}
            for k in range(0, len(items), batch_size):
                part = items[k : k + batch_size]
                batch = to_device(collate_halo(part), dev)
                x_out = model.sample(
                    batch, n_steps=n_steps, noise_scale=noise_scale, cfg_scale=cfg_scale,
                    generator=gen, solver=solver,
                )
                for b, it in enumerate(part):
                    a, h = len(it["z"]), len(it["hz"])
                    new_rel[int(it["sbu_index"])] = x_out[b, :a].detach().cpu().numpy().astype(np.float64)
                    if trace is not None:
                        trace.append(
                            {
                                "pass": p + 1,
                                "stage": stage,
                                "sbu": int(it["sbu_index"]),
                                "n": a,
                                "m": h,
                                "hz": np.asarray(it["hz"]),
                                "halo_x_in": np.asarray(it["hx"], dtype=np.float64),
                                "halo_x_out": x_out[b, a : a + h].detach().cpu().numpy().astype(np.float64),
                                "halo_disp_max": float((x_out[b, a : a + h] - batch["x"][b, a : a + h]).abs().max()) if h else 0.0,
                                "x_in": np.asarray(it["x"], dtype=np.float64),
                                "x_out": new_rel[int(it["sbu_index"])],
                                "cent": np.asarray(rec.cent[int(it["sbu_index"])], dtype=np.float64),
                                "parallel_stages": bool(parallel_stages),
                            }
                        )
            if parallel_stages:
                pending.update(new_rel)
            else:
                for s, nr in new_rel.items():
                    idx = np.where(rec.sbu == s)[0]
                    rel[idx] = nr  # write back: later stages build their halos from this array
                    touched[idx] = True
            info["stages"].append(rec_stage)
        if parallel_stages and pending:
            for s, nr in pending.items():
                idx = np.where(rec.sbu == s)[0]
                rel[idx] = nr
                touched[idx] = True

    disp = np.linalg.norm(rel - rel0, axis=1)
    cart = H.cell_positions(rec, rel)
    frac_new = np.asarray(frac, dtype=np.float64).copy()
    if touched.any():
        frac_new[touched] = (cart[touched] @ np.linalg.inv(cell)) % 1.0
    info.update(
        n_atoms=int(len(rec.sbu)),
        n_atoms_refined=int(touched.sum()),
        n_atoms_untouched=int((~touched).sum()),
        mean_chunk_rms=float(disp[touched].mean()) if touched.any() else 0.0,
        max_atom_shift=float(disp.max()) if len(disp) else 0.0,
        n_chunks_total=int(len(rec.kind)),
        n_single_atom_metals=int(sum(1 for s in range(len(rec.kind)) if rec.kind[s] == H.KIND_METAL and (rec.sbu == s).sum() == 1)),
    )
    return frac_new, info


def geometry_metrics(Z, frac_in, frac_out, cell, ref_frac=None) -> dict:
    from ase import Atoms

    a0 = Atoms(numbers=Z, scaled_positions=frac_in, cell=cell, pbc=True)
    a1 = Atoms(numbers=Z, scaled_positions=frac_out, cell=cell, pbc=True)
    i, j = M.bond_pairs(a0)
    out = {
        "n_bonds_input": int(len(i)),
        "min_dist_input": M.min_dist(a0),
        "min_dist_output": M.min_dist(a1),
        "bond_dev_pairmedian_input": M.bond_dev_pairmedian(a0, i, j),
        "bond_dev_pairmedian_output": M.bond_dev_pairmedian(a1, i, j),
    }
    mx, rms = M.max_min_image_shift(a0, a1)
    out.update(max_shift_A=mx, rms_shift_A=rms)
    if ref_frac is not None:
        ref = Atoms(numbers=Z, scaled_positions=ref_frac, cell=cell, pbc=True)
        ri, rj = M.bond_pairs(ref)
        out["bond_mae_vs_ref_input"] = M.bond_mae_vs_ref(a0, ref, ri, rj)
        out["bond_mae_vs_ref_output"] = M.bond_mae_vs_ref(a1, ref, ri, rj)
    return out


def _gather(args) -> list[dict]:
    """-> [{query_id, cif (path or text), y}]"""
    if args.bridge_dir is not None:
        sys.path.insert(0, str(AFTER_BREAK / "ablation_30_dual_enc_jepa"))
        from uma_relax_mofs import collect

        bridge = args.bridge_dir.resolve()
        items = collect(bridge, not args.no_dedup, args.seed)
        if args.n_structures > 0:
            items = items[: args.n_structures]
        q = pd.read_csv(bridge / "ab31_queries.csv")
        q["query_id"] = q["query_id"].astype(str)
        ycol = "y" if "y" in q.columns else "prop_y"
        ymap = dict(zip(q["query_id"], pd.to_numeric(q[ycol], errors="coerce")))
        return [{"query_id": it["query_id"], "cif": it["pre"], "y": float(ymap.get(it["query_id"], float("nan")))} for it in items]
    if args.queries is not None:
        q = pd.read_csv(args.queries)
        rows = []
        for k, r in q.iterrows():
            src = r["cif"] if "cif" in q.columns and isinstance(r.get("cif"), str) and "data_" in r["cif"][:4000] else r.get("cif_path")
            ycol = "y" if "y" in q.columns else "prop_y"
            rows.append({"query_id": str(r.get("query_id", r.get("material_id", k))), "cif": str(src), "y": float(r[ycol])})
        if args.ids:
            keep = set(args.ids.split(","))
            rows = [r for r in rows if r["query_id"] in keep]
        return rows[: args.limit] if args.limit else rows
    ys = args.y_list or [args.y] * len(args.cifs)
    if len(ys) != len(args.cifs):
        raise SystemExit("--y-list must match --cifs")
    return [{"query_id": Path(c).stem, "cif": str(c), "y": float(v)} for c, v in zip(args.cifs, ys)]


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[:120]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cifs", nargs="*", default=[])
    ap.add_argument("--y", type=float, default=float("nan"))
    ap.add_argument("--y-list", type=float, nargs="*", default=None)
    ap.add_argument("--queries", type=Path, default=None)
    ap.add_argument("--ids", type=str, default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--n-structures", type=int, default=20)
    ap.add_argument("--no-dedup", action="store_true")
    ap.add_argument("--seed", type=int, default=0, help="structure-selection seed for --bridge-dir (same as uma_relax_mofs)")
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--n-passes", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--solver", choices=["euler", "heun"], default="euler")
    ap.add_argument("--parallel-stages", action="store_true",
                    help="ablation: metal+linker use the pass-start halo (no sequential write-back within a pass)")
    ap.add_argument("--noise-scale", type=float, default=0.0, help="A; zero-mean noise on ACTIVE atoms only (default 0 = pure ODE)")
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--n-max", type=int, default=H.N_MAX)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--infer-seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if not (args.cifs or args.queries or args.bridge_dir):
        raise SystemExit("give --cifs, --queries or --bridge-dir")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL refine_sequential.py: --device cuda but CUDA is unavailable (use qsub on a GPU node or --device cpu)")

    blob = torch.load(args.ckpt, map_location=args.device, weights_only=False)
    model = SeqPhysFlow.load_bundle(str(args.ckpt), map_location=args.device).to(args.device)
    y_mean, y_std = float(blob.get("y_mean", 0.0)), float(blob.get("y_std", 1.0)) or 1.0

    work = _gather(args)
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    t0 = time.time()
    for k, w in enumerate(work):
        qid = w["query_id"]
        try:
            rec, Z, frac, cell = H.cif_to_record(w["cif"])
            if not np.isfinite(w["y"]):
                raise ValueError("y* is NaN (pass --y / a y column)")
            frac_out, info = refine_cell(
                model, Z, frac, cell, y=w["y"], y_mean=y_mean, y_std=y_std, n_steps=args.n_steps,
                noise_scale=args.noise_scale, n_passes=args.n_passes, cfg_scale=args.cfg_scale, device=args.device,
                n_max=args.n_max, batch_size=args.batch_size, seed=args.infer_seed, rec=rec,
                solver=args.solver, parallel_stages=args.parallel_stages,
            )
            gm = geometry_metrics(Z, frac, frac_out, cell)
            stem = _safe(qid)
            (args.out / f"{stem}_refined.cif").write_text(atoms_to_cif(Z, frac_out, cell))
            rows.append({"query_id": qid, "query_y": w["y"], "refined_cif": f"{stem}_refined.cif", **info, **gm})
        except Exception as e:  # noqa: BLE001
            rows.append({"query_id": qid, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        if (k + 1) % 5 == 0 or k + 1 == len(work):
            print(f"[ab32 refine] {k + 1}/{len(work)} ({time.time() - t0:.0f}s)", flush=True)
    ok = [r for r in rows if "error" not in r]
    med = lambda c: float(np.median([r[c] for r in ok])) if ok else None  # noqa: E731
    summary = {
        "n_queries": len(work),
        "n_ok": len(ok),
        "n_fail": len(rows) - len(ok),
        "ckpt": str(args.ckpt),
        "n_steps": args.n_steps,
        "n_passes": args.n_passes,
        "noise_scale": args.noise_scale,
        "cfg_scale": args.cfg_scale,
        "solver": args.solver,
        "parallel_stages": bool(args.parallel_stages),
        "lattice_mode": "inherit",
        "clash_relief": False,
        "median_min_dist_input": med("min_dist_input"),
        "median_min_dist_output": med("min_dist_output"),
        "median_bond_dev_pairmedian_input": med("bond_dev_pairmedian_input"),
        "median_bond_dev_pairmedian_output": med("bond_dev_pairmedian_output"),
        "median_mean_chunk_rms": med("mean_chunk_rms"),
        "note": "bond_dev_pairmedian is a reference-free proxy (spread of bond lengths per element pair); UMA forces are the real test",
    }
    (args.out / "results.json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    pd.DataFrame(rows).to_csv(args.out / "results.csv", index=False)
    print(json.dumps(summary, indent=2))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
