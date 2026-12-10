#!/usr/bin/env python3
"""Joint (A, X) sequential halo refinement of PORMake CIFs (Ablation 34). Output CIFs go ONLY under this directory.

Same two-stage schedule as SHCF (``refine_sequential.py``): Stage 1 metal SBUs, Stage 2 linkers with halos rebuilt from
the UPDATED cell; additionally every flowed chunk carries the continuous atom-type variable A, decoded at t=1 with the
site's allowed set. Differences from SHCF, all explicit:
  * single-atom metal SBUs are included for the TYPE flow (otherwise isovalent metal swaps are impossible); their
    coordinates are restored to the input (``--move-single-metals`` to let them move) so coordinates match SHCF's contract;
  * updated atom types are written back, so Stage-2 halos see the new metals;
  * optional ``--apply-lattice`` flows the cell with the 6-D polar-decomposition lattice flow (checkpoint trained with
    ``--flow-lattice``); fractional coordinates stay fixed.

  python refine_joint.py --ckpt ckpt/smoke_vm/joint_cfm.pt --cifs a.cif b.cif --y 1.2 --out-dir results/refined_smoke
  python refine_joint.py --ckpt $CK --bridge-dir $PAPER_BRIDGE_MS3ALL --n-total 60 --out-dir results/panel60_vm   # PRAGYA
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
A32 = AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm"
for _p in (A32, HERE, AFTER_BREAK / "paper_artifacts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import elements as E  # noqa: E402
import halo as H  # noqa: E402
import sandbox as SB  # noqa: E402
from halo_data import to_device  # noqa: E402
from joint_data import collate_joint  # noqa: E402
from joint_flow import JointFlow  # noqa: E402
from lattice_flow import LatticeFlowNet, k_to_lattice, lattice_to_k, sample_lattice  # noqa: E402

STAGES = ("metal", "linker")


def _safe(s: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in s)[:120]


def refine_cell_joint(
    model: JointFlow,
    Z: np.ndarray,
    frac: np.ndarray,
    cell: np.ndarray,
    *,
    y: float,
    y_mean: float = 0.0,
    y_std: float = 1.0,
    n_steps: int = 50,
    n_passes: int = 1,
    cfg_scale: float = 1.0,
    device="cpu",
    seed: int = 0,
    batch_size: int = 64,
    freeze_types: bool = False,
    move_single_metals: bool = False,
    sigma_a: float | None = None,
    lattice: dict | None = None,
    n_max: int = H.N_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """-> (Z_out, frac_out, cell_out, info)."""
    from ase import Atoms

    cell = np.asarray(cell, dtype=np.float64)
    rec = H.build_cell_record(Z, frac, cell, y=y)
    rec.cell = cell
    rec.atom_types = np.asarray(Z, dtype=np.int64).copy()
    cfg = model.cfg
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed))
    ystd = (float(y) - y_mean) / (y_std if abs(y_std) > 1e-8 else 1.0) if np.isfinite(y) else 0.0
    model.eval()

    Z0 = rec.atom_types.copy()
    rel0 = rec.rel.copy()
    rel = rec.rel.copy()
    touched = np.zeros(len(rec.sbu), dtype=bool)
    changed = np.zeros(len(rec.sbu), dtype=bool)
    info: dict = {"stages": [], "atom_type_mode": cfg.atom_type_mode, "freeze_types": bool(freeze_types)}
    for p in range(int(n_passes)):
        for stage in STAGES:
            ids = H.chunk_ids(rec, stage, n_max, n_min=1 if stage == "metal" else None)
            st = {"pass": p + 1, "stage": stage, "n_chunks": len(ids), "n_type_changes": 0}
            if not ids:
                info["stages"].append(st)
                continue
            pos = H.cell_positions(rec, rel)
            cls_all, parent, pvec = E.classify_atoms(Atoms(numbers=rec.atom_types, positions=pos, cell=cell, pbc=True))
            halos = H.build_halos(rec, rel, ids, r_halo=float(cfg.r_halo), max_halo=int(cfg.max_halo))
            items = []
            for s in ids:
                it = H.sample_dict(rec, rel, s, halos[s], y=y)
                idx = it["atom_indices"]
                it["y_std"] = ystd
                it["cls"] = cls_all[idx].astype(np.int8)
                it["pvec"] = pvec[idx].astype(np.float32)
                it["pz"] = np.where(parent[idx] >= 0, rec.atom_types[np.maximum(parent[idx], 0)], 0).astype(np.int16)
                items.append(it)
            for k in range(0, len(items), batch_size):
                part = items[k : k + batch_size]
                batch = to_device(collate_joint(part), dev)
                x_out, z_out, _ = model.sample_joint(
                    batch, n_steps=n_steps, cfg_scale=cfg_scale, sigma_a=sigma_a, freeze_types=freeze_types, generator=gen
                )
                for b, it in enumerate(part):
                    a = len(it["z"])
                    s = int(it["sbu_index"])
                    idx = np.where(rec.sbu == s)[0]
                    zn = z_out[b, :a].cpu().numpy().astype(np.int64)
                    xn = x_out[b, :a].cpu().numpy().astype(np.float64)
                    if a == 1 and int(rec.kind[s]) == H.KIND_METAL and not move_single_metals:
                        xn = np.asarray(it["x"], dtype=np.float64)  # type flow only; coordinates as in SHCF's contract
                    else:
                        rel[idx] = xn
                        touched[idx] = True
                    diff = zn != rec.atom_types[idx]
                    if diff.any():
                        st["n_type_changes"] += int(diff.sum())
                        changed[idx[diff]] = True
                    rec.atom_types[idx] = zn
            info["stages"].append(st)

    cart = H.cell_positions(rec, rel)
    frac_new = np.asarray(frac, dtype=np.float64).copy()
    if touched.any():
        frac_new[touched] = (cart[touched] @ np.linalg.inv(cell)) % 1.0
    cell_out = cell
    if lattice is not None:
        net: LatticeFlowNet = lattice["net"]
        L = torch.as_tensor(cell, dtype=torch.float64)[None]
        k0, Q = lattice_to_k(L)
        counts = torch.as_tensor(np.bincount(np.clip(rec.atom_types, 0, 100), minlength=101), dtype=torch.float32, device=dev)[None]
        yt = torch.tensor([ystd], dtype=torch.float32, device=dev)
        k1 = sample_lattice(net, k0.float().to(dev), counts, yt, n_steps=lattice.get("n_steps", 20))
        cell_out = k_to_lattice(k1.double().cpu(), Q)[0].numpy()
        info["lattice"] = {
            "k0": k0[0].tolist(), "k1": k1[0].cpu().tolist(),
            "volume_ratio": float(abs(np.linalg.det(cell_out)) / abs(np.linalg.det(cell))),
            "max_len_change_pct": float(100 * np.abs(np.linalg.norm(cell_out, axis=1) / np.linalg.norm(cell, axis=1) - 1).max()),
        }
    disp = np.linalg.norm(rel - rel0, axis=1)
    info.update(
        n_atoms=int(len(Z0)), n_type_changed=int(changed.sum()), frac_type_changed=float(changed.mean()),
        n_atoms_touched=int(touched.sum()), mean_chunk_rms=float(disp[touched].mean()) if touched.any() else 0.0,
        max_atom_shift=float(disp.max()) if len(disp) else 0.0,
    )
    return rec.atom_types.copy(), frac_new, cell_out, info


def write_cif(path: Path, Z, frac, cell) -> None:
    from ase import Atoms
    from ase.io import write

    p = SB.assert_writable(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    write(buf, Atoms(numbers=Z, scaled_positions=frac, cell=cell, pbc=True), format="cif")
    p.write_bytes(buf.getvalue())


def load_model(ckpt: Path, device: str, atom_type_mode: str | None = None, apply_lattice: bool = False):
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model = JointFlow.load_bundle(str(ckpt), map_location=device).to(device).eval()
    if atom_type_mode:
        model.cfg.atom_type_mode = atom_type_mode
    lat = None
    if apply_lattice and blob.get("lattice"):
        ln = LatticeFlowNet(hidden=blob["lattice"]["hidden"], sigma_k=blob["lattice"]["sigma_k"]).to(device)
        ln.load_state_dict(blob["lattice"]["state_dict"])
        lat = {"net": ln.eval(), "n_steps": 20}
    return model, float(blob.get("y_mean", 0.0)), float(blob.get("y_std", 1.0)) or 1.0, lat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cifs", nargs="*", default=[])
    ap.add_argument("--y", type=float, default=float("nan"))
    ap.add_argument("--y-list", type=float, nargs="*", default=None)
    ap.add_argument("--bridge-dir", type=Path, default=None, help="PRAGYA: the same strict-novel panel as run_uma_scaled_panel.py")
    ap.add_argument("--n-total", type=int, default=60)
    ap.add_argument("--panel-seed", type=int, default=0)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--n-passes", type=int, default=1, choices=[1, 2, 3])
    ap.add_argument("--cfg-scale", type=float, default=1.0)
    ap.add_argument("--atom-type-mode", choices=["unconstrained", "valence_masked"], default=None, help="override the checkpoint's mode")
    ap.add_argument("--freeze-types", action="store_true", help="coordinate-only run of this network (ablation)")
    ap.add_argument("--move-single-metals", action="store_true")
    ap.add_argument("--apply-lattice", action="store_true")
    ap.add_argument("--sigma-a", type=float, default=None)
    ap.add_argument("--shuffle-y", action="store_true", help="control: permute y* across panel items (reward-hacking check)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out_dir = SB.assert_writable(args.out_dir)
    snap = SB.snapshot()
    model, y_mean, y_std, lat = load_model(args.ckpt, args.device, args.atom_type_mode, args.apply_lattice)

    work: list[dict] = []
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
        ys_sh = [work[i]["y"] for i in perm]
        for w, v in zip(work, ys_sh):
            w["y"] = v

    rows, manifest = [], {}
    t0 = time.time()
    for k, w in enumerate(work):
        qid = w["query_id"]
        try:
            rec, Z, frac, cell = H.cif_to_record(w["cif"])
            if not np.isfinite(w["y"]):
                raise ValueError("y* is NaN")
            Zn, fr, cl, info = refine_cell_joint(
                model, Z, frac, cell, y=w["y"], y_mean=y_mean, y_std=y_std, n_steps=args.n_steps, n_passes=args.n_passes,
                cfg_scale=args.cfg_scale, device=args.device, seed=args.seed, freeze_types=args.freeze_types,
                move_single_metals=args.move_single_metals, sigma_a=args.sigma_a, lattice=lat,
            )
            out_cif = out_dir / f"{_safe(qid)}__joint.cif"
            write_cif(out_cif, Zn, fr, cl)
            rows.append({"query_id": qid, "y": w["y"], "joint_cif": str(out_cif), "status": "ok", **info})
            manifest[qid] = {**{kk: vv for kk, vv in w["panel"].items() if isinstance(vv, str)}, "joint": str(out_cif), "y": w["y"]}
        except Exception as e:  # noqa: BLE001
            rows.append({"query_id": qid, "status": f"error:{type(e).__name__}:{str(e)[:160]}"})
        if (k + 1) % 5 == 0 or k + 1 == len(work):
            print(f"[joint refine] {k + 1}/{len(work)} ({time.time() - t0:.0f}s)", flush=True)
    ok = [r for r in rows if r["status"] == "ok"]
    summary = {
        "ckpt": str(args.ckpt), "atom_type_mode": model.cfg.atom_type_mode, "freeze_types": args.freeze_types,
        "apply_lattice": bool(lat), "shuffle_y": args.shuffle_y, "n_structures": len(work), "n_ok": len(ok),
        "median_frac_type_changed": float(np.median([r["frac_type_changed"] for r in ok])) if ok else None,
        "protected_files_check": SB.verify_unchanged(snap),
    }
    SB.write_json(out_dir / f"results_shard{args.shard_idx:02d}.json", {"summary": summary, "rows": rows})
    SB.write_json(out_dir / f"manifest_shard{args.shard_idx:02d}.json", manifest)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
