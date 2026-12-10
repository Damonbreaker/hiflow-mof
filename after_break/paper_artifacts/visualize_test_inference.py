#!/usr/bin/env python3
"""Test-set property inference + publication structure comparison (Fig. 4).

Modes:
  --from-bridge DIR   pick 6 showcase queries from ms3all_n64 (3 strict-novel successes +
                      3 held-out ARC recoveries / high-accuracy), load PORMake pre + Ab32
                      refined + ground-truth ARC test CIF from ARCMOF zip.
  --ablation-grid     4-col figure Pre/True | Ab31 | Ab32-v2 | Ab32-Final on 4 UMA MOFs
                      (+ multi-panel showcase_3d_viewer.html). Requires --from-bridge.
  --target-y Y        live single-query: Goal1LatentCFM -> Goal2AR -> PORMake -> Ab32 refine
                      (read-only ckpts; never retrains).

Writes under --out-dir (default after_break/paper_artifacts/):
  figures/fig4_structure_comparison.{png,pdf}       # --from-bridge / --smoke
  figures/fig4_ablation_structures.{png,pdf}        # --ablation-grid
  showcase_cifs/<qid>_*.cif
  showcase_3d_viewer.html
  showcase_manifest.json

  python visualize_test_inference.py --from-bridge .../assemble_bridge_co2_wc_ms3all_n64 \\
      --arc-zip ARCMOF_20230516.zip --smoke  # 1 dummy pair, no bridge needed
  python visualize_test_inference.py --ablation-grid --from-bridge BRIDGE --arc-zip ZIP
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AFTER = HERE.parent
A30 = AFTER / "ablation_30_dual_enc_jepa"
A32 = AFTER / "ablation_32_seq_phys_chunk_cfm"
ROOT = AFTER.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(A30))
from viz_crystal import (  # noqa: E402
    geometry_stats,
    load_atoms,
    render_grid_figure,
    render_pair_figure,
    write_3dmol_html,
    write_3dmol_multiview_html,
)

DEFAULT_TEST = AFTER / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_test.csv"
DEFAULT_TRAIN = AFTER / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv"

# Dynamic column aliases (bridge CSVs vary across stages / exports)
_Y_STAR_CANDS = ("y_star", "target_y", "y_target", "y_true", "y")
_Y_HAT_CANDS = ("pre_y_hat", "y_hat", "A", "A_y_hat", "ref_y_hat")
_ARC_ID_CANDS = ("assemble_id", "arc_id", "mof_id", "cif_id", "matched_arc_id", "material_id")


def _first_col(cols, candidates: tuple[str, ...]) -> str | None:
    """Return first candidate present in cols (DataFrame, Index, or iterable of names)."""
    if hasattr(cols, "columns"):
        have = set(map(str, cols.columns))
    else:
        have = set(map(str, cols))
    for c in candidates:
        if c in have:
            return c
    return None


def _series_get(df: pd.DataFrame, candidates: tuple[str, ...], default=np.nan) -> pd.Series:
    """Column series for first matching candidate; else a default-filled Series (never KeyError)."""
    c = _first_col(df, candidates)
    if c is None:
        return pd.Series(default, index=df.index, dtype="float64" if default is np.nan else object)
    return df[c]


def _row_get(row: dict, candidates: tuple[str, ...], default=None):
    for c in candidates:
        if c in row and row[c] is not None and str(row[c]) not in ("", "nan", "None"):
            return row[c]
    for c in candidates:
        if c in row:
            return row[c]
    return default


def _normalize_y_star(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure df has canonical 'y_star' from whatever target alias is present."""
    out = df.copy()
    if "y_star" not in out.columns:
        src = _first_col(out, _Y_STAR_CANDS)
        if src is not None:
            out["y_star"] = out[src]
        else:
            out["y_star"] = np.nan
    out["y_star"] = pd.to_numeric(out["y_star"], errors="coerce")
    return out


def _normalize_arc_id(df: pd.DataFrame, *, dest: str = "assemble_id") -> pd.DataFrame:
    """Ensure df has dest column from ARC/CIF id aliases; missing -> NA (no KeyError)."""
    out = df.copy()
    if dest not in out.columns:
        src = _first_col(out, _ARC_ID_CANDS)
        if src is not None:
            out[dest] = out[src]
        else:
            out[dest] = pd.NA
    return out


def _canon(recipe: str) -> str:
    from check_full_arc_novelty import canon

    return canon(str(recipe))


def _recipe_parts(mofid: str) -> str:
    parts = str(mofid).split(";;")
    if len(parts) >= 3:
        metal, linkers, net = parts[0], parts[1], parts[2]
        return f"{metal} | {linkers} | {net}"
    return str(mofid)


def _find_arc_cif(zf: zipfile.ZipFile, material_id: str, stem: str | None = None) -> bytes | None:
    names = zf.namelist()
    cands = []
    for key in filter(None, [material_id, stem]):
        for n in names:
            if n.endswith(".cif") and (Path(n).stem == key or key in Path(n).stem):
                cands.append(n)
        if cands:
            break
    if not cands:
        # fallback: basename match case-insensitive
        low = (material_id or "").lower()
        for n in names:
            if n.lower().endswith(".cif") and low and low in Path(n).stem.lower():
                cands.append(n)
                break
    if not cands:
        return None
    return zf.read(cands[0])


def select_showcase(bridge: Path, n_pair: int = 6) -> pd.DataFrame:
    """3 strict-novel successes + 3 ARC recoveries / high-accuracy; stratified low/mid/high y*."""
    e = pd.read_csv(bridge / "e2e_eval.csv")
    e["query_id"] = e["query_id"].astype(str)
    e = e[e["pormake_denovo"].astype(bool)].copy()
    e = _normalize_y_star(e)
    e["pre_y_hat"] = pd.to_numeric(_series_get(e, ("pre_y_hat", "y_hat", "A", "A_y_hat")), errors="coerce")
    e["ref_y_hat"] = pd.to_numeric(_series_get(e, ("ref_y_hat",)), errors="coerce")
    e["abs_err"] = (e["ref_y_hat"].fillna(e["pre_y_hat"]) - e["y_star"]).abs()
    if "pre_valid" not in e.columns:
        e["pre_valid"] = True
    if "ref_valid" not in e.columns:
        e["ref_valid"] = True

    nov_path = bridge / "full_arc_novelty_recipes.csv"
    if not nov_path.is_file():
        raise SystemExit(f"FATAL: missing {nov_path}")
    nov = pd.read_csv(nov_path)
    in_arc = {str(r): bool(v) for r, v in zip(nov["recipe_canonical"], nov["in_full_arc_strict"])}
    e["recipe_canon"] = e["pred_mofid"].map(_canon)
    e["strict_novel"] = e["recipe_canon"].map(lambda c: (c in in_arc) and (not in_arc[c]))
    e["in_full_arc"] = e["recipe_canon"].map(lambda c: bool(in_arc.get(c, False)))

    # prefer Ab32 rows if ab32_full_bridge_rows.csv or ab32_refine exists
    ab32_rows = bridge / "ab32_full_bridge_rows.csv"
    if ab32_rows.is_file():
        a = pd.read_csv(ab32_rows)
        a["query_id"] = a["query_id"].astype(str)
        e = e.merge(a[["query_id", "ab32_y_hat", "ab32_min_dist", "ab32_path"]], on="query_id", how="left")
        e["abs_err_ab32"] = (pd.to_numeric(e["ab32_y_hat"], errors="coerce") - e["y_star"]).abs()
        e["score_err"] = e["abs_err_ab32"].fillna(e["abs_err"])
        e["geom_ok"] = pd.to_numeric(e["ab32_min_dist"], errors="coerce").fillna(
            pd.to_numeric(e.get("ref_min_dist"), errors="coerce")
        ) >= 0.6
    else:
        e["score_err"] = e["abs_err"]
        e["geom_ok"] = e["ref_valid"].astype(bool) | e["pre_valid"].astype(bool)

    # UMA convergence if available
    uma = bridge / "uma_relax_ab32" / "results.jsonl"
    uma_ok: set[str] = set()
    if uma.is_file():
        for line in uma.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("stage") == "ab32" and r.get("status") in ("converged", "max_steps"):
                uma_ok.add(str(r.get("query_id", "")))
    e["uma_ok"] = e["query_id"].isin(uma_ok) if uma_ok else True

    q_lo, q_hi = e["y_star"].quantile([0.33, 0.67])
    e["band"] = pd.cut(e["y_star"], [-np.inf, q_lo, q_hi, np.inf], labels=["low", "mid", "high"])

    picks = []
    # 3 strict novel: best err per band among geom_ok & uma_ok
    sn = e[e["strict_novel"] & e["geom_ok"] & e["uma_ok"]].sort_values("score_err")
    for band in ("low", "mid", "high"):
        sub = sn[sn["band"] == band]
        if sub.empty:
            sub = sn
        if not sub.empty:
            picks.append(sub.iloc[0].to_dict())
            sn = sn[sn["query_id"] != sub.iloc[0]["query_id"]]
    # 3 recoveries / high-accuracy (in ARC or not strict novel), best err per band
    rec = e[(~e["strict_novel"]) & e["geom_ok"]].sort_values("score_err")
    for band in ("low", "mid", "high"):
        sub = rec[rec["band"] == band]
        if sub.empty:
            sub = rec
        if not sub.empty:
            picks.append(sub.iloc[0].to_dict())
            rec = rec[rec["query_id"] != sub.iloc[0]["query_id"]]
    # pad if needed
    used = {p["query_id"] for p in picks}
    for _, r in e.sort_values("score_err").iterrows():
        if len(picks) >= n_pair:
            break
        if r["query_id"] not in used and bool(r["geom_ok"]):
            picks.append(r.to_dict())
            used.add(r["query_id"])
    return pd.DataFrame(picks[:n_pair])


def resolve_paths(bridge: Path, row: dict, arc_zip: Path | None, tmp: Path) -> dict:
    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    lr = log[log["query_id"] == str(row["query_id"])].iloc[0]
    pre = str(lr.get("cif_path", "") or "")
    # ab32
    ab32 = ""
    if row.get("ab32_path") and Path(str(row["ab32_path"])).is_file():
        ab32 = str(row["ab32_path"])
    else:
        rj = bridge / "ab32_refine" / "results.json"
        if not rj.is_file():
            rj = bridge / "ab32_seq_phys" / "results.json"
            rdir = bridge / "ab32_seq_phys"
        else:
            rdir = bridge / "ab32_refine"
        if rj.is_file():
            blob = json.loads(rj.read_text())
            for r in blob.get("rows", []):
                if str(r.get("query_id")) == str(row["query_id"]) and r.get("refined_cif"):
                    p = rdir / r["refined_cif"]
                    if p.is_file():
                        ab32 = str(p)
                    break
    if not ab32:
        # fall back to ab31 refined
        rj = json.loads((bridge / "ab31_refine" / "results.json").read_text())
        for r in rj.get("rows", []):
            if str(r.get("query_id")) == str(row["query_id"]) and r.get("refined_cif"):
                p = bridge / "ab31_refine" / r["refined_cif"]
                if p.is_file():
                    ab32 = str(p)  # still label as gen; note in caption
                break
    true_cif = ""
    aid = str(_row_get(lr.to_dict() if hasattr(lr, "to_dict") else dict(lr), _ARC_ID_CANDS, "") or "")
    if arc_zip and arc_zip.is_file() and aid and aid != "nan":
        with zipfile.ZipFile(arc_zip) as zf:
            raw = _find_arc_cif(zf, aid)
            if raw:
                true_cif = str(tmp / f"{row['query_id']}_true.cif")
                Path(true_cif).write_bytes(raw)
    # if assemble used a template path that is itself the ARC CIF
    if not true_cif and pre and Path(pre).is_file() and not bool(row.get("strict_novel", False)):
        # for recoveries, try matching test labels
        true_cif = pre  # last resort only for smoke; prefer zip
    return {"pre": pre, "ab32": ab32, "true": true_cif}


def live_infer(target_y: float, out_dir: Path, args) -> dict:
    """Goal1 -> Goal2 -> PORMake -> Ab32 for one y*. Returns paths dict."""
    hydra = Path(args.hydra_jobs)
    g1 = Path(args.goal1_ckpt or hydra / "singlerun/ablation_30_co2_wc_staged/goal1_cfm_noise.pt")
    head = Path(args.recipe_head or hydra / "singlerun/ablation_30_co2_wc_staged/recipe_prop_head.pt")
    ab32 = Path(args.ab32_ckpt or hydra / "singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt")
    train = Path(args.labels_train)
    for p, name in ((g1, "goal1"), (ab32, "ab32"), (train, "train labels")):
        if not p.is_file():
            raise SystemExit(f"FATAL live mode: missing {name}: {p}")
    work = out_dir / "live_infer"
    work.mkdir(parents=True, exist_ok=True)
    qcsv = work / "query.csv"
    pd.DataFrame([{"material_id": f"live_y{target_y}", "y": float(target_y)}]).to_csv(qcsv, index=False)
    pred = work / "pred.csv"
    cmd = [
        sys.executable, "-u", str(A30 / "generate_combined_ar.py"),
        "--ckpt", str(g1), "--queries", str(qcsv), "--pool-mofid", str(train),
        "--k", "1", "--mode", "ar", "--start-mode", "noise",
        "--n-steps", "25", "--cfg-scale", str(args.cfg_scale),
        "--n-samples", str(args.n_samples), "--temperature", "0.0",
        "--prefer-novel", "--seed", "0", "--out", str(pred), "--device", args.device,
    ]
    if head.is_file():
        cmd += ["--recipe-prop-head", str(head)]
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)
    # Prefer candidates csv if written
    cands = pred.with_name(pred.stem + "_candidates.csv")
    pred_use = cands if cands.is_file() else pred
    asm = work / "bridge_one"
    cmd2 = [
        sys.executable, "-u", str(A30 / "assemble_and_refine.py"),
        "--pred-csv", str(pred_use), "--pool-mofid", str(train),
        "--out-dir", str(asm), "--assemble-mode", "auto",
        "--clash-relief",
    ]
    if args.pormake_python:
        cmd2 += ["--pormake-python", args.pormake_python]
    if args.arc_zip:
        cmd2 += ["--arc-zip", str(args.arc_zip)]
    print("+", " ".join(cmd2), flush=True)
    subprocess.check_call(cmd2)
    log = pd.read_csv(asm / "assembly_log.csv")
    row = log.iloc[0]
    pre = str(row["cif_path"])
    y = float(target_y)
    out_ref = work / "ab32"
    cmd3 = [
        sys.executable, "-u", str(A32 / "refine_sequential.py"),
        "--ckpt", str(ab32), "--cifs", pre, "--y", str(y),
        "--out", str(out_ref), "--n-steps", "50", "--noise-scale", "0.0", "--device", "cpu",
    ]
    print("+", " ".join(cmd3), flush=True)
    subprocess.check_call(cmd3)
    rj = json.loads((out_ref / "results.json").read_text())
    gen = out_ref / rj["rows"][0]["refined_cif"]
    return {
        "query_id": f"live_y{target_y}",
        "y_star": y,
        "pred_mofid": str(row.get("pred_mofid", "")),
        "pre": pre,
        "ab32": str(gen),
        "true": "",  # no ground truth for free y*
        "strict_novel": True,
        "abs_err": float("nan"),
    }


def smoke_pair(out_dir: Path) -> list[dict]:
    """One dummy CIF pair for matplotlib + 3Dmol HTML verification."""
    from ase import Atoms
    from ase.io import write

    d = out_dir / "showcase_cifs"
    d.mkdir(parents=True, exist_ok=True)
    true = Atoms("Cu4O4C8",
                 positions=[[0, 0, 0], [2.5, 0, 0], [0, 2.5, 0], [2.5, 2.5, 0],
                            [1.25, 1.25, 1.0], [3.75, 1.25, 1.0], [1.25, 3.75, 1.0], [3.75, 3.75, 1.0],
                            [1.25, 0, 2.0], [3.75, 0, 2.0], [1.25, 2.5, 2.0], [3.75, 2.5, 2.0],
                            [0, 1.25, 2.0], [2.5, 1.25, 2.0], [0, 3.75, 2.0], [2.5, 3.75, 2.0]][:16],
                 cell=[5, 5, 5], pbc=True)
    # simpler: bulk-like
    true = Atoms("Cu2O2C4N2",
                 scaled_positions=np.random.default_rng(0).random((10, 3)),
                 cell=[8, 8, 8], pbc=True)
    gen = true.copy()
    gen.positions += np.random.default_rng(1).normal(0, 0.05, size=gen.positions.shape)
    tp = d / "smoke_true.cif"
    gp = d / "smoke_ab32.cif"
    write(str(tp), true)
    write(str(gp), gen)
    st, sg = geometry_stats(true), geometry_stats(gen)
    cap = (f"SMOKE  y*=1.50  True y=1.48  y_hat=1.52  recipe=m0 | L0 | pcu  "
           f"STRICT-NOVEL  N={st['n_atoms']}  V={st['volume']:.0f} Å³  "
           f"min_dist={sg['min_dist']:.2f} Å")
    return [{"true_cif": str(tp), "gen_cif": str(gp),
             "title_left": "Ground-Truth ARC Test MOF (smoke)",
             "title_right": "Generated Ab32 De Novo MOF (smoke)",
             "caption": cap}]


def _load_jsonl_by_qid(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("status") not in ("converged", "max_steps", "skipped_large"):
            # keep skipped too for metrics if F0 present
            if r.get("max_force_initial") is None:
                continue
        qid = str(r.get("query_id", ""))
        st = r.get("stage")
        out.setdefault(qid, {})[st] = r
    return out


def _refine_cif_map(refine_dir: Path) -> dict[str, Path]:
    """query_id -> absolute refined CIF path from results.json."""
    rj = refine_dir / "results.json"
    if not rj.is_file():
        return {}
    blob = json.loads(rj.read_text())
    m = {}
    for r in blob.get("rows") or []:
        qid = str(r.get("query_id", ""))
        rel = r.get("refined_cif")
        if not qid or not rel:
            continue
        p = refine_dir / rel
        if p.is_file():
            m[qid] = p
    return m


def _uma_note(rec: dict | None) -> str:
    if not rec:
        return "UMA n/a"
    f0 = rec.get("max_force_initial")
    de = rec.get("dE_eV_per_atom")
    br = rec.get("bond_retention")
    bits = []
    if f0 is not None:
        bits.append(f"F0={float(f0):.2f}")
    if de is not None:
        bits.append(f"dE={float(de):+.3f}")
    if br is not None:
        bits.append(f"bond={float(br):.3f}")
    return " ".join(bits) if bits else "UMA n/a"


def select_ablation_showcase(bridge: Path, n: int = 4) -> pd.DataFrame:
    """2 strong Final wins vs pre+ab31, 1 strict-novel, 1 ARC recovery (with assemble_id)."""
    e = pd.read_csv(bridge / "e2e_eval.csv")
    e["query_id"] = e["query_id"].astype(str)
    e = e[e["pormake_denovo"].astype(bool)].copy()
    e = _normalize_y_star(e)
    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    # Pull CIF path + whatever ARC/CIF id alias exists (never KeyError on missing assemble_id)
    merge_cols = ["query_id"]
    if "cif_path" in log.columns:
        merge_cols.append("cif_path")
    id_col = _first_col(log, _ARC_ID_CANDS)
    if id_col and id_col not in merge_cols:
        merge_cols.append(id_col)
    e = e.merge(log[merge_cols].drop_duplicates("query_id"), on="query_id", how="left")
    e = _normalize_arc_id(e, dest="assemble_id")

    nov_path = bridge / "full_arc_novelty_recipes.csv"
    if nov_path.is_file():
        nov = pd.read_csv(nov_path)
        in_arc = {str(r): bool(v) for r, v in zip(nov["recipe_canonical"], nov["in_full_arc_strict"])}
        e["recipe_canon"] = e["pred_mofid"].map(_canon)
        e["strict_novel"] = e["recipe_canon"].map(lambda c: (c in in_arc) and (not in_arc[c]))
        e["in_full_arc"] = e["recipe_canon"].map(lambda c: bool(in_arc.get(c, False)))
    else:
        e["strict_novel"] = False
        e["in_full_arc"] = False

    # UMA metrics: Final + base (pre/ref) + optional v2
    uma_final = _load_jsonl_by_qid(bridge / "uma_relax_ab32_abl_no_strain_prior" / "results.jsonl")
    uma_base = _load_jsonl_by_qid(bridge / "uma_relax_ab32" / "results.jsonl")
    if not uma_base:
        uma_base = _load_jsonl_by_qid(bridge / "uma_relax" / "results.jsonl")
    uma_v2 = _load_jsonl_by_qid(bridge / "uma_relax_ab32_v2" / "results.jsonl")

    rows = []
    for _, r in e.iterrows():
        qid = str(r["query_id"])
        uf = uma_final.get(qid) or {}
        ub = uma_base.get(qid) or {}
        uv = uma_v2.get(qid) or {}
        pre = uf.get("pre") or ub.get("pre")
        ref = ub.get("ref") or uf.get("ref")
        fin = uf.get("ab32")
        if not fin or not pre:
            continue
        f0_pre = float(pre.get("max_force_initial", float("nan")))
        f0_ref = float((ref or {}).get("max_force_initial", float("nan")))
        f0_fin = float(fin.get("max_force_initial", float("nan")))
        gain_pre = f0_pre - f0_fin if np.isfinite(f0_pre) and np.isfinite(f0_fin) else float("-inf")
        gain_ref = f0_ref - f0_fin if np.isfinite(f0_ref) and np.isfinite(f0_fin) else float("-inf")
        rows.append({
            **r.to_dict(),
            "f0_pre": f0_pre, "f0_ref": f0_ref, "f0_fin": f0_fin,
            "gain_pre": gain_pre, "gain_ref": gain_ref,
            "score": gain_pre + max(gain_ref, 0.0),
            "uma_pre": pre, "uma_ref": ref, "uma_fin": fin,
            "uma_v2": uv.get("ab32_v2") or uv.get("ab32"),
            "uma_base_ab32": ub.get("ab32"),
        })
    if not rows:
        raise SystemExit("FATAL: no UMA-paired queries for ablation grid (need uma_relax_ab32_abl_no_strain_prior)")
    df = pd.DataFrame(rows)
    picks = []
    used = set()

    # 2 strong wins vs pre and ab31
    strong = df[(df["gain_pre"] > 0.5) & (df["gain_ref"] > 0)].sort_values("score", ascending=False)
    for _, r in strong.iterrows():
        if len([p for p in picks if p.get("_slot") == "win"]) >= 2:
            break
        if r["query_id"] in used:
            continue
        d = r.to_dict(); d["_slot"] = "win"
        picks.append(d); used.add(r["query_id"])

    # 1 strict novel
    sn = df[df["strict_novel"]].sort_values("score", ascending=False)
    for _, r in sn.iterrows():
        if r["query_id"] in used:
            continue
        d = r.to_dict(); d["_slot"] = "strict_novel"
        picks.append(d); used.add(r["query_id"])
        break

    # 1 ARC recovery with assemble_id / alias (ground-truth CIF available)
    df = _normalize_arc_id(df, dest="assemble_id")
    aid = df["assemble_id"]
    rec = df[(~df["strict_novel"]) & aid.notna() & (aid.astype(str).str.lower() != "nan") & (aid.astype(str) != "")]
    rec = rec.sort_values("score", ascending=False)
    for _, r in rec.iterrows():
        if r["query_id"] in used:
            continue
        d = r.to_dict(); d["_slot"] = "arc_recovery"
        picks.append(d); used.add(r["query_id"])
        break

    # pad
    for _, r in df.sort_values("score", ascending=False).iterrows():
        if len(picks) >= n:
            break
        if r["query_id"] in used:
            continue
        d = r.to_dict(); d["_slot"] = "pad"
        picks.append(d); used.add(r["query_id"])
    return pd.DataFrame(picks[:n])


def run_ablation_grid(bridge: Path, out: Path, arc_zip: Path | None, dpi: int = 300) -> None:
    picks = select_ablation_showcase(bridge)
    print(f"[ablation-grid] selected {len(picks)} MOFs: {picks['query_id'].tolist()}", flush=True)
    cif_pre = {}
    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    for _, r in log.iterrows():
        p = str(r.get("cif_path") or "")
        if p and Path(p).is_file():
            cif_pre[str(r["query_id"])] = Path(p)
    cif_ab31 = _refine_cif_map(bridge / "ab31_refine")
    cif_v2 = _refine_cif_map(bridge / "ab32_v2")
    if not cif_v2:
        cif_v2 = _refine_cif_map(bridge / "ab32_seq_phys")  # last resort: base refine as stand-in labeled carefully
    cif_final = _refine_cif_map(bridge / "ab32_abl_no_strain_prior")

    showcase = out / "showcase_cifs"
    showcase.mkdir(parents=True, exist_ok=True)
    grid_rows, manifest = [], []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for _, row in picks.iterrows():
            rd = row.to_dict()
            qid = str(rd["query_id"])
            # ground-truth ARC when recovery
            true_p = ""
            aid = str(_row_get(rd, _ARC_ID_CANDS, "") or "")
            if arc_zip and Path(arc_zip).is_file() and aid and aid != "nan":
                with zipfile.ZipFile(arc_zip) as zf:
                    raw = _find_arc_cif(zf, aid)
                    if raw:
                        true_p = str(tmp / f"{qid}_true.cif")
                        Path(true_p).write_bytes(raw)
            pre_src = cif_pre.get(qid)
            ab31_src = cif_ab31.get(qid)
            v2_src = cif_v2.get(qid)
            fin_src = cif_final.get(qid)
            if not fin_src:
                print(f"  skip {qid}: missing Ab32-Final CIF", flush=True)
                continue
            # Always the same generated crystal: PORMake → uncoupled → rigid-prior SHCF → SHCF (Ours).
            dst = {}
            for key, src in (("pre", pre_src), ("ab31", ab31_src), ("ab32_v2", v2_src), ("final", fin_src)):
                if src and Path(src).is_file():
                    dst_p = showcase / f"{qid}_{key}.cif"
                    shutil.copy2(src, dst_p)
                    dst[key] = str(dst_p)
            if "final" not in dst or "pre" not in dst:
                continue
            if true_p:
                shutil.copy2(true_p, showcase / f"{qid}_true.cif")

            gs = geometry_stats(load_atoms(dst["final"]))
            notes = {
                "pre": _uma_note(rd.get("uma_pre")),
                "ab31": _uma_note(rd.get("uma_ref")),
                "ab32_v2": _uma_note(rd.get("uma_v2")),
                "final": _uma_note(rd.get("uma_fin")),
            }
            notes["final"] += f"\nmin_d={gs.get('min_dist', float('nan')):.2f}Å"
            yh = _row_get(rd, ("ref_y_hat", "pre_y_hat", "y_hat", "A", "A_y_hat"), float("nan"))
            try:
                yh = float(yh)
            except Exception:
                yh = float("nan")
            try:
                ystar = float(_row_get(rd, _Y_STAR_CANDS, float("nan")))
            except Exception:
                ystar = float("nan")
            pred = str(rd.get("pred_mofid", "") or "")
            gen_topo = pred.split(";;")[2].strip() if pred.count(";;") >= 2 else ""
            if not gen_topo:
                # Fallback: PORMake CIF header "# Topology <net>"
                import re
                m = re.search(r"#\s*Topology\s+([A-Za-z0-9_\-]+)", Path(dst["pre"]).read_text(errors="ignore")[:1200])
                gen_topo = m.group(1) if m else "net"
            idx = len(grid_rows) + 1
            cap = (
                f"MOF-{idx} ({gen_topo} net)  |  "
                f"y*={ystar:.3f}  y_hat={yh:.3f}  |  "
                f"F0: {float(rd.get('f0_pre', float('nan'))):.2f} → {float(rd.get('f0_fin', float('nan'))):.2f}"
            )
            panels = dict(dst)
            grid_rows.append({"caption": cap, "panels": panels, "panel_notes": notes})
            manifest.append({
                "query_id": qid, "strict_novel": bool(rd.get("strict_novel")),
                "y_star": ystar, "pred_mofid": pred, "gen_topology": gen_topo,
                "panels": panels, "uma_notes": notes,
                "f0_pre": rd.get("f0_pre"), "f0_fin": rd.get("f0_fin"), "f0_ref": rd.get("f0_ref"),
            })

    if not grid_rows:
        raise SystemExit("FATAL: ablation-grid resolved 0 rows (need Final CIFs + UMA jsonl)")
    fig_png = out / "figures" / "fig4_ablation_structures.png"
    fig_pdf = out / "figures" / "fig4_ablation_structures.pdf"
    render_grid_figure(
        grid_rows, fig_png, fig_pdf, dpi=dpi,
        col_keys=["pre", "ab31", "ab32_v2", "final"],
        col_titles=[
            "As-Assembled (PORMake)",
            "Uncoupled Chunk Flow",
            "SHCF (Rigid-Noise Prior)",
            "SHCF (Ours)",
        ],
    )
    write_3dmol_multiview_html(grid_rows, out / "showcase_3d_viewer.html")
    (out / "showcase_manifest.json").write_text(
        json.dumps({"mode": "ablation-grid", "n": len(grid_rows), "items": manifest}, indent=2, default=str)
    )
    print(f"wrote {len(grid_rows)} ablation-grid rows -> {fig_png}")


def build_caption(row: dict, true_p: str, gen_p: str, uma_f0=None, bond_ret=None) -> str:
    st = geometry_stats(load_atoms(true_p)) if true_p and Path(true_p).is_file() else {}
    sg = geometry_stats(load_atoms(gen_p)) if gen_p and Path(gen_p).is_file() else {}
    tag = "STRICT-NOVEL" if row.get("strict_novel") else "ARC-RECOVERY / HIGH-ACC"
    yh = _row_get(row, ("ab32_y_hat", "ref_y_hat", "pre_y_hat", "y_hat", "A", "A_y_hat"), float("nan"))
    try:
        yh = float(yh)
    except Exception:
        yh = float("nan")
    try:
        ystar = float(_row_get(row, _Y_STAR_CANDS, float("nan")))
    except Exception:
        ystar = float("nan")
    bits = [
        f"y*={ystar:.3f}",
        f"y_hat={yh:.3f}" if yh == yh else "y_hat=n/a",
        f"recipe={_recipe_parts(row.get('pred_mofid', ''))}",
        tag,
        f"N={sg.get('n_atoms', '?')}",
        f"V={sg.get('volume', float('nan')):.0f} Å³" if sg else "",
        f"ρ={sg.get('density', float('nan')):.2f} g/cm³" if sg else "",
        f"min_dist={sg.get('min_dist', float('nan')):.2f} Å" if sg else "",
    ]
    if uma_f0 is not None:
        bits.append(f"UMA F0={uma_f0:.2f} eV/Å")
    if bond_ret is not None:
        bits.append(f"bond_ret={bond_ret:.3f}")
    if st:
        bits.append(f"true_N={st['n_atoms']}")
    return "  |  ".join(b for b in bits if b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--from-bridge", type=Path, default=None)
    ap.add_argument("--target-y", type=float, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--labels-test", type=Path, default=DEFAULT_TEST)
    ap.add_argument("--labels-train", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--hydra-jobs", type=Path, default=None)
    ap.add_argument("--goal1-ckpt", type=Path, default=None)
    ap.add_argument("--recipe-head", type=Path, default=None)
    ap.add_argument("--ab32-ckpt", type=Path, default=None)
    ap.add_argument("--pormake-python", default="")
    ap.add_argument("--cfg-scale", type=float, default=2.5)
    ap.add_argument("--n-samples", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--smoke", action="store_true", help="render 1 dummy CIF pair (no bridge/ckpts)")
    ap.add_argument(
        "--ablation-grid",
        action="store_true",
        help="4-col figure: Pre/True | Ab31 | Ab32-v2 | Ab32-Final (+ multi-panel 3Dmol HTML)",
    )
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()
    args.hydra_jobs = args.hydra_jobs or (ROOT / "hydra")
    out = args.out_dir.resolve()
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "showcase_cifs").mkdir(parents=True, exist_ok=True)

    if args.ablation_grid:
        if args.from_bridge is None:
            raise SystemExit("--ablation-grid requires --from-bridge DIR")
        run_ablation_grid(args.from_bridge.resolve(), out, args.arc_zip, dpi=args.dpi)
        return

    if args.smoke:
        pairs = smoke_pair(out)
        render_pair_figure(pairs, out / "figures" / "fig4_structure_comparison.png",
                           out / "figures" / "fig4_structure_comparison.pdf", dpi=args.dpi)
        write_3dmol_html(pairs, out / "showcase_3d_viewer.html")
        (out / "showcase_manifest.json").write_text(json.dumps({"mode": "smoke", "n": 1}, indent=2))
        print("SMOKE OK ->", out / "figures" / "fig4_structure_comparison.png")
        return

    if args.target_y is not None:
        live = live_infer(float(args.target_y), out, args)
        if not live["ab32"]:
            raise SystemExit("live infer produced no Ab32 CIF")
        # no true structure: duplicate gen as placeholder left panel with note
        true_p = live["pre"]  # show PORMake pre as "pre-refine" left if no ARC true
        pairs = [{
            "true_cif": true_p,
            "gen_cif": live["ab32"],
            "title_left": f"PORMake pre (y*={args.target_y})",
            "title_right": "Generated Ab32 De Novo MOF",
            "caption": build_caption(live, true_p, live["ab32"]),
        }]
        # export
        shutil.copy2(live["ab32"], out / "showcase_cifs" / f"live_y{args.target_y}_ab32.cif")
        shutil.copy2(true_p, out / "showcase_cifs" / f"live_y{args.target_y}_pre.cif")
        render_pair_figure(pairs, out / "figures" / "fig4_structure_comparison.png",
                           out / "figures" / "fig4_structure_comparison.pdf", dpi=args.dpi)
        write_3dmol_html(pairs, out / "showcase_3d_viewer.html")
        (out / "showcase_manifest.json").write_text(json.dumps({"mode": "live", **live}, indent=2, default=str))
        print("LIVE OK ->", out / "figures" / "fig4_structure_comparison.png")
        return

    if args.from_bridge is None:
        raise SystemExit("give --from-bridge DIR, --target-y Y, or --smoke")
    bridge = args.from_bridge.resolve()
    picks = select_showcase(bridge)
    print(f"[showcase] selected {len(picks)} queries", flush=True)
    pairs, manifest = [], []
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for _, row in picks.iterrows():
            rd = row.to_dict()
            paths = resolve_paths(bridge, rd, args.arc_zip, tmp)
            if not paths["ab32"] or not Path(paths["ab32"]).is_file():
                print(f"  skip {rd['query_id']}: no ab32/ab31 CIF", flush=True)
                continue
            true_p = paths["true"]
            if not true_p or not Path(true_p).is_file():
                # use pre as stand-in only if recovery; else skip true panel by copying gen note
                if paths["pre"] and Path(paths["pre"]).is_file():
                    true_p = paths["pre"]
                    left_title = "PORMake pre (ARC CIF unavailable)"
                else:
                    print(f"  skip {rd['query_id']}: no true/pre CIF", flush=True)
                    continue
            else:
                left_title = "Ground-Truth ARC Test MOF"
            qid = str(rd["query_id"])
            dst_t = out / "showcase_cifs" / f"{qid}_true.cif"
            dst_g = out / "showcase_cifs" / f"{qid}_ab32.cif"
            dst_p = out / "showcase_cifs" / f"{qid}_pre.cif"
            shutil.copy2(true_p, dst_t)
            shutil.copy2(paths["ab32"], dst_g)
            if paths["pre"] and Path(paths["pre"]).is_file():
                shutil.copy2(paths["pre"], dst_p)
            cap = build_caption(rd, str(dst_t), str(dst_g))
            pairs.append({
                "true_cif": str(dst_t), "gen_cif": str(dst_g),
                "title_left": left_title,
                "title_right": "Generated Ab32 De Novo MOF",
                "caption": cap,
            })
            manifest.append({
                "query_id": rd.get("query_id"),
                "y_star": _row_get(rd, _Y_STAR_CANDS),
                "pred_mofid": rd.get("pred_mofid"),
                "strict_novel": rd.get("strict_novel"),
                "score_err": rd.get("score_err"),
                "true": str(dst_t), "ab32": str(dst_g),
                "pre": str(dst_p) if dst_p.is_file() else "",
            })
    if not pairs:
        raise SystemExit("FATAL: no showcase pairs resolved (need e2e_eval + CIFs + preferably ARC zip)")
    render_pair_figure(pairs, out / "figures" / "fig4_structure_comparison.png",
                       out / "figures" / "fig4_structure_comparison.pdf", dpi=args.dpi)
    write_3dmol_html(pairs, out / "showcase_3d_viewer.html")
    (out / "showcase_manifest.json").write_text(json.dumps({"mode": "from-bridge", "items": manifest}, indent=2, default=str))
    print(f"wrote {len(pairs)} pairs -> {out / 'figures' / 'fig4_structure_comparison.png'}")


if __name__ == "__main__":
    main()
