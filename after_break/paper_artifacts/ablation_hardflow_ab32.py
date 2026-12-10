#!/usr/bin/env python3
"""HardFlow vs nominal Ab32 sequential halo CFM (read-only w.r.t. Flagship ckpts/bridges).

Ab32 uses the OT linear interpolant
    x_t = (1-t) x_0 + t x_1 ,   v* = x_1 - x_0
with Euler integration t: 0 → 1 (see after_break/ablation_32_seq_phys_chunk_cfm/seq_flow.py).
Chunk coordinates are Cartesian in the local (centroid-centred) frame; periodic images appear as halo atoms.

HardFlow (arXiv:2511.08425v3 Alg. 1) is applied *inside* each chunk ODE on active atoms only:
  x_bar = x + dt * v_t
  v_next = v_theta(x_bar, t_{i+1})
  x_N_bar = x_bar + (1 - t_{i+1}) * v_next
  w_bar   = x_bar - t_{i+1} * v_next
  if min pairwise dist(active∪halo of x_N_bar) < d_min and t_{i+1} >= t_start:
      x_N_star = project(x_N_bar) s.t. d >= d_min (active movable, halo fixed)
  x_{i+1} = t_{i+1} * x_N_star + (1-t_{i+1}) * w_bar

Arms: (a) nominal Ab32  (b) Projection-Late (t=1 only)  (c) HardFlow t_start∈{0.5,0.7,0.85}
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A32 = ROOT / "after_break" / "ablation_32_seq_phys_chunk_cfm"
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
sys.path.insert(0, str(A32))

import halo as H  # noqa: E402
import metrics as M  # noqa: E402
from halo_data import collate_halo, to_device  # noqa: E402
from refine_sequential import (  # noqa: E402
    STAGES,
    atoms_to_cif,
    geometry_metrics,
    refine_cell,
)
from seq_flow import SeqPhysFlow  # noqa: E402


def set_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def min_pair_dist(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-batch min pairwise Euclidean distance among masked atoms. x: [B,N,3], mask: [B,N]."""
    B, N, _ = x.shape
    out = []
    for b in range(B):
        m = mask[b]
        xb = x[b, m]
        if xb.size(0) < 2:
            out.append(x.new_tensor(float("inf")))
            continue
        d = torch.cdist(xb, xb, p=2)
        d = d + torch.eye(d.size(0), device=d.device) * 1e6
        out.append(d.min())
    return torch.stack(out)


def project_min_dist(
    x: torch.Tensor,
    act: torch.Tensor,
    valid: torch.Tensor,
    *,
    d_min: float = 0.85,
    n_inner: int = 20,
    step: float = 0.25,
) -> torch.Tensor:
    """Augmented pairwise push + proximal pull toward x. Only ``act`` atoms move; halo/pad fixed."""
    y = x.clone()
    mask = valid  # active + halo participate in distances; only act is updated
    for _ in range(n_inner):
        B, N, _ = y.shape
        with torch.no_grad():
            for b in range(B):
                m = mask[b]
                idx = m.nonzero(as_tuple=False).view(-1)
                if idx.numel() < 2:
                    continue
                xb = y[b, idx]
                d = torch.cdist(xb, xb, p=2)
                eye = torch.eye(d.size(0), device=d.device, dtype=torch.bool)
                viol = (d < d_min) & (~eye)
                if not viol.any():
                    continue
                ii, jj = viol.nonzero(as_tuple=False).T
                # unique unordered pairs
                keep = ii < jj
                ii, jj = ii[keep], jj[keep]
                if ii.numel() == 0:
                    continue
                a = xb[ii]
                c = xb[jj]
                diff = a - c
                dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                push = 0.5 * (d_min - dist) * (diff / dist)
                # only move active endpoints
                act_b = act[b, idx]
                da = push * act_b[ii].unsqueeze(-1).to(push.dtype)
                dc = -push * act_b[jj].unsqueeze(-1).to(push.dtype)
                xb = xb.clone()
                xb.index_add_(0, ii, da)
                xb.index_add_(0, jj, dc)
                y[b, idx] = xb
        # proximal pull of active atoms toward original x
        y = torch.where(act[..., None], (1.0 - step) * y + step * x, y)
        y = torch.where(act[..., None], y, x)  # halo exact
    return y


@torch.no_grad()
def sample_hardflow(
    model: SeqPhysFlow,
    batch: dict[str, torch.Tensor],
    *,
    n_steps: int = 50,
    cfg_scale: float = 1.0,
    d_min: float = 0.85,
    t_start: float = 0.7,
    mode: str = "hardflow",  # hardflow | projection_late | nominal
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Euler OT flow with optional HardFlow / late projection. Mirrors SeqPhysFlow.sample time convention."""
    z, x_in = batch["z"], batch["x"]
    valid, is_halo, kind, y = batch["valid"], batch["is_halo"], batch["kind"], batch["y"]
    valid, is_halo, act = model._masks(valid, is_halo)
    x = x_in.clone()
    B = x.size(0)
    n_steps = max(int(n_steps), 1)
    dt = 1.0 / n_steps
    for s in range(n_steps):
        t0 = float(s * dt)
        t1 = float(min((s + 1) * dt, 1.0))
        t0_t = torch.full((B,), t0, device=x.device, dtype=x.dtype)
        v = model._velocity(z, x, is_halo, valid, kind, t0_t, y, cfg_scale)
        x_bar = torch.where(act[..., None], x + dt * v, x_in)

        do_hard = False
        if mode == "hardflow":
            do_hard = (t1 >= float(t_start)) or (s == n_steps - 1)
        elif mode == "projection_late":
            do_hard = s == n_steps - 1
        # nominal: never

        if not do_hard:
            x = x_bar
            continue

        t1_t = torch.full((B,), t1, device=x.device, dtype=x.dtype)
        v_next = model._velocity(z, x_bar, is_halo, valid, kind, t1_t, y, cfg_scale)
        x_N_bar = torch.where(act[..., None], x_bar + (1.0 - t1) * v_next, x_in)
        w_bar = torch.where(act[..., None], x_bar - t1 * v_next, x_in)

        pair_mask = valid  # active ∪ halo
        md = min_pair_dist(x_N_bar, pair_mask)
        need = md < float(d_min)
        x_N_star = x_N_bar.clone()
        if bool(need.any()):
            proj = project_min_dist(x_N_bar, act, valid, d_min=float(d_min))
            x_N_star = torch.where(need[:, None, None], proj, x_N_bar)

        x = torch.where(
            act[..., None],
            t1 * x_N_star + (1.0 - t1) * w_bar,
            x_in,
        )
    return torch.where(act[..., None], x, x_in)


def refine_cell_variant(
    model,
    Z, frac, cell, *,
    y, y_mean=0.0, y_std=1.0, n_steps=50, n_passes=1, cfg_scale=1.0,
    device="cpu", n_max=H.N_MAX, batch_size=64, seed=0,
    mode="nominal", d_min=0.85, t_start=0.7,
):
    """Same control flow as refine_sequential.refine_cell, but sample via HardFlow when mode≠nominal."""
    cell = np.asarray(cell, dtype=np.float64)
    rec = H.build_cell_record(Z, frac, cell, y=y)
    rec.cell = cell
    cfg = getattr(model, "cfg", None)
    r_halo = float(getattr(cfg, "r_halo", H.R_HALO))
    max_halo = int(getattr(cfg, "max_halo", H.MAX_HALO))
    if getattr(cfg, "no_halo", False):
        r_halo, max_halo = 0.0, 0
    dev = torch.device(device)
    gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed >= 0 else None
    ystd = (float(y) - y_mean) / (y_std if abs(y_std) > 1e-8 else 1.0) if np.isfinite(y) else 0.0
    rel = rec.rel.copy()
    touched = np.zeros(len(rec.sbu), dtype=bool)
    if hasattr(model, "eval"):
        model.eval()

    for _p in range(int(n_passes)):
        for stage in STAGES:
            ids = H.chunk_ids(rec, stage, n_max)
            if not ids:
                continue
            halos = H.build_halos(rec, rel, ids, r_halo=r_halo, max_halo=max_halo)
            items = []
            for s in ids:
                it = H.sample_dict(rec, rel, s, halos[s], y=y)
                it["y_std"] = ystd
                items.append(it)
            for k in range(0, len(items), batch_size):
                part = items[k : k + batch_size]
                batch = to_device(collate_halo(part), dev)
                if mode == "nominal":
                    x_out = model.sample(
                        batch, n_steps=n_steps, noise_scale=0.0, cfg_scale=cfg_scale,
                        generator=gen, solver="euler",
                    )
                else:
                    x_out = sample_hardflow(
                        model, batch, n_steps=n_steps, cfg_scale=cfg_scale,
                        d_min=d_min, t_start=t_start, mode=mode, generator=gen,
                    )
                for b, it in enumerate(part):
                    a = len(it["z"])
                    s = int(it["sbu_index"])
                    idx = np.where(rec.sbu == s)[0]
                    rel[idx] = x_out[b, :a].detach().cpu().numpy().astype(np.float64)
                    touched[idx] = True

    cart = H.cell_positions(rec, rel)
    frac_new = np.asarray(frac, dtype=np.float64).copy()
    if touched.any():
        frac_new[touched] = (cart[touched] @ np.linalg.inv(cell)) % 1.0
    return frac_new


def gather_bridge_items(bridge: Path, n: int, seed: int) -> list[dict]:
    """Same selection order as refine_sequential._gather / uma_relax_mofs.collect."""
    sys.path.insert(0, str(A30))
    from uma_relax_mofs import collect

    bridge = bridge.resolve()
    items = collect(bridge, True, seed)
    if n > 0:
        items = items[:n]
    qpath = bridge / "ab31_queries.csv"
    if not qpath.is_file():
        # fallback: distinct Ab32 query list
        for cand in ("ab32_queries_distinct.csv", "ab32_queries.csv"):
            if (bridge / cand).is_file():
                qpath = bridge / cand
                break
    q = pd.read_csv(qpath)
    q["query_id"] = q["query_id"].astype(str)
    ycol = "y" if "y" in q.columns else ("prop_y" if "prop_y" in q.columns else "y_star")
    ymap = dict(zip(q["query_id"], pd.to_numeric(q[ycol], errors="coerce")))
    out = []
    for it in items:
        cif = it.get("pre") or it.get("cif") or it.get("cif_path")
        if not cif:
            continue
        qid = str(it["query_id"])
        out.append({"query_id": qid, "cif": str(cif), "y": float(ymap.get(qid, float("nan")))})
    return out


def summarize_arm(name: str, rows: list[dict], secs: list[float]) -> dict[str, Any]:
    md = np.array([r["min_dist_output"] for r in rows if "min_dist_output" in r], dtype=float)
    rms = np.array([r.get("rms_vs_nominal", float("nan")) for r in rows], dtype=float)
    md = md[np.isfinite(md)]
    return {
        "arm": name,
        "n_ok": int(len(md)),
        "valid_0.6A_pct": float(100.0 * np.mean(md >= 0.6)) if len(md) else float("nan"),
        "valid_0.85A_pct": float(100.0 * np.mean(md >= 0.85)) if len(md) else float("nan"),
        "min_dist_p05": float(np.quantile(md, 0.05)) if len(md) else float("nan"),
        "min_dist_median": float(np.median(md)) if len(md) else float("nan"),
        "rms_vs_nominal_median": float(np.nanmedian(rms)) if len(rms) else float("nan"),
        "sec_per_structure": float(np.mean(secs)) if secs else float("nan"),
    }


def print_md(rows: list[dict]) -> None:
    cols = [
        "arm", "n_ok", "valid_0.6A_pct", "valid_0.85A_pct", "min_dist_p05",
        "min_dist_median", "rms_vs_nominal_median", "sec_per_structure",
    ]
    print("| " + " | ".join(cols) + " |")
    print("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(f"{v:.3f}" if isinstance(v, float) else str(v))
        print("| " + " | ".join(cells) + " |")
    print(flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--n-structures", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=50)
    ap.add_argument("--n-passes", type=int, default=1)
    ap.add_argument("--d-min", type=float, default=0.85)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--out-json",
        type=Path,
        default=HERE / "icml_baselines" / "ablation_hardflow_ab32.json",
    )
    args = ap.parse_args(argv)

    set_seeds(args.seed)
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] CUDA unavailable → cpu", flush=True)
        device = "cpu"

    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    ckpt = args.ckpt or Path(
        os.environ.get(
            "ABL32_CKPT",
            hydra / "singlerun" / "ablation_32_abl_no_strain_prior" / "seq_phys_cfm.pt",
        )
    )
    if not ckpt.is_file():
        alt = hydra / "singlerun" / "ablation_32_co2_wc_seq_phys" / "seq_phys_cfm.pt"
        if alt.is_file():
            ckpt = alt
    if not ckpt.is_file():
        raise SystemExit(f"FATAL: missing Ab32 ckpt {ckpt}")

    bridge = args.bridge_dir
    if bridge is None:
        bridge = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
    if not bridge.is_dir():
        raise SystemExit(f"FATAL: bridge not found: {bridge}")

    print(f"[load] {ckpt}", flush=True)
    blob = torch.load(ckpt, map_location=device, weights_only=False)
    model = SeqPhysFlow.load_bundle(str(ckpt), map_location=device).to(device).eval()
    y_mean, y_std = float(blob.get("y_mean", 0.0)), float(blob.get("y_std", 1.0)) or 1.0

    items = gather_bridge_items(bridge, args.n_structures, args.seed)
    print(f"[data] n={len(items)} bridge={bridge}", flush=True)
    if not items:
        raise SystemExit("FATAL: no structures gathered from bridge")

    # (a) nominal first — reference coords
    arms_cfg = [("nominal", "nominal", 1.0)]
    arms_cfg.append(("projection_late", "projection_late", 1.0))
    for ts in (0.5, 0.7, 0.85):
        arms_cfg.append((f"hardflow_tstart_{ts:.2f}", "hardflow", ts))

    nominal_frac: dict[str, np.ndarray] = {}
    results = []

    for arm_name, mode, t_start in arms_cfg:
        print(f"[arm] {arm_name}", flush=True)
        rows, secs = [], []
        for it in items:
            qid = it["query_id"]
            t0 = time.time()
            try:
                rec, Z, frac, cell = H.cif_to_record(it["cif"])
                y = float(it["y"])
                if not np.isfinite(y):
                    # fall back: try assembly_log later; skip if missing
                    raise ValueError("y* NaN")
                if mode == "nominal":
                    fout, _info = refine_cell(
                        model, Z, frac, cell, y=y, y_mean=y_mean, y_std=y_std,
                        n_steps=args.n_steps, n_passes=args.n_passes, cfg_scale=1.0,
                        device=device, seed=args.seed, rec=rec, solver="euler",
                    )
                    nominal_frac[qid] = fout
                else:
                    fout = refine_cell_variant(
                        model, Z, frac, cell, y=y, y_mean=y_mean, y_std=y_std,
                        n_steps=args.n_steps, n_passes=args.n_passes, cfg_scale=1.0,
                        device=device, seed=args.seed, mode=mode,
                        d_min=args.d_min, t_start=t_start,
                    )
                gm = geometry_metrics(Z, frac, fout, cell)
                if qid in nominal_frac and mode != "nominal":
                    from ase import Atoms

                    a0 = Atoms(numbers=Z, scaled_positions=nominal_frac[qid], cell=cell, pbc=True)
                    a1 = Atoms(numbers=Z, scaled_positions=fout, cell=cell, pbc=True)
                    _mx, rms = M.max_min_image_shift(a0, a1)
                    gm["rms_vs_nominal"] = rms
                rows.append({"query_id": qid, **gm})
            except Exception as e:  # noqa: BLE001
                rows.append({"query_id": qid, "error": f"{type(e).__name__}:{e}"})
            secs.append(time.time() - t0)
        results.append(summarize_arm(arm_name, rows, secs))

    print("\n### HardFlow vs Ab32\n", flush=True)
    print_md(results)

    payload = {
        "ckpt": str(ckpt),
        "bridge": str(bridge),
        "n_structures": len(items),
        "n_steps": args.n_steps,
        "n_passes": args.n_passes,
        "d_min": args.d_min,
        "seed": args.seed,
        "time_convention": "x_t=(1-t)*x0+t*x1, Euler t:0→1",
        "arms": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    print(f"[done] {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
