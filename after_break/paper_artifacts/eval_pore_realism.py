#!/usr/bin/env python3
"""Sprint 2 — pore / crystal realism audit (read-only).

Compares Flagship strictly full-ARC-novel CIFs (As-Assembled ± SHCF) against a matched
random sample of ARC-MOF CIFs using ONLY pymatgen, ase, numpy, scipy.

Does NOT modify Flagship checkpoints or assemble_bridge_* folders.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
DEFAULT_BRIDGE = A30 / "results" / "assemble_bridge_co2_wc_ms3all_n64"
DEFAULT_OUT = HERE / "icml_baselines" / "eval_pore_realism.json"
DEFAULT_FIG = HERE / "icml_baselines" / "figures" / "fig_pore_realism_audit.pdf"
DEFAULT_MD = HERE / "icml_baselines" / "eval_pore_realism.md"

# He and CO2 kinetic probe radii (Å)
RP_HE = 1.20
RP_CO2 = 1.65


@dataclass
class PoreRow:
    source: str  # arc | as_assembled | shcf
    key: str
    n_atoms: int
    density_g_cm3: float
    void_frac_he: float
    void_frac_co2: float
    lcd_proxy_A: float
    dmin_A: float
    status: str = "ok"
    error: str = ""


def _vdw_radius(Z: int) -> float:
    """Prefer ASE tabulated vdW; fall back to covalent*1.5 then 1.7 Å."""
    try:
        from ase.data import vdw_radii

        r = float(vdw_radii[int(Z)])
        if math.isfinite(r) and r > 0.1:
            return r
    except Exception:
        pass
    try:
        from ase.data import covalent_radii

        r = float(covalent_radii[int(Z)])
        if math.isfinite(r) and r > 0.1:
            return 1.5 * r
    except Exception:
        pass
    return 1.70


def _load_atoms(path: str | Path):
    from ase.io import read

    return read(str(path))


def _density_g_cm3(atoms) -> float:
    """Crystal density in g/cm^3 (ASE primary; pymatgen cross-check when available)."""
    # 1 amu / Å^3 = 1.66053906660 g/cm^3
    vol = float(atoms.get_volume())
    if vol <= 0:
        return float("nan")
    dens = float(atoms.get_masses().sum()) / vol * 1.66053906660
    try:
        from pymatgen.io.ase import AseAtomsAdaptor

        st = AseAtomsAdaptor.get_structure(atoms)
        dens_pm = float(st.density)
        if math.isfinite(dens_pm):
            dens = dens_pm
    except Exception:
        pass
    return dens


def _dmin_periodic(atoms, cutoff: float = 5.0) -> float:
    from ase.neighborlist import neighbor_list

    d = neighbor_list("d", atoms, cutoff)
    if len(d) == 0:
        # rare: very sparse / tiny cell — brute MIC
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        inv = np.linalg.inv(cell)
        cart = atoms.get_positions(wrap=True)
        n = len(cart)
        best = float("inf")
        for i in range(n):
            df = (cart - cart[i]) @ inv
            df -= np.round(df)
            dist = np.linalg.norm(df @ cell, axis=1)
            dist[i] = np.inf
            best = min(best, float(dist.min()))
        return best if math.isfinite(best) else float("nan")
    return float(np.min(d))


def _probe_void_metrics(
    atoms,
    *,
    n_samples: int = 2000,
    rp_he: float = RP_HE,
    rp_co2: float = RP_CO2,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Monte Carlo probe-accessible void fractions + LCD proxy.

    LCD proxy = 2 * max free radius to vdW surface among sampled points
    (approximates largest included sphere diameter).
    """
    from scipy.spatial import cKDTree

    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    cart = np.asarray(atoms.get_positions(wrap=True), dtype=np.float64)
    Z = atoms.get_atomic_numbers()
    r_vdw = np.array([_vdw_radius(int(z)) for z in Z], dtype=np.float64)

    # One-shell periodic images for KD-tree queries (exact MIC for points inside cell).
    images = []
    radii = []
    for ix, iy, iz in product((-1, 0, 1), repeat=3):
        shift = ix * cell[0] + iy * cell[1] + iz * cell[2]
        images.append(cart + shift)
        radii.append(r_vdw)
    images = np.concatenate(images, axis=0)
    radii = np.concatenate(radii, axis=0)
    tree = cKDTree(images)

    rng = np.random.default_rng(seed)
    frac = rng.random((n_samples, 3))
    pts = frac @ cell

    # Nearest atom-image centre for each probe point.
    dist, idx = tree.query(pts, k=1, workers=1)
    dist = np.asarray(dist, dtype=np.float64)
    free_r = dist - radii[np.asarray(idx, dtype=int)]

    void_he = free_r > rp_he
    void_co2 = free_r > rp_co2
    phi_he = float(np.mean(void_he))
    phi_co2 = float(np.mean(void_co2))
    # LCD ≈ diameter of largest free sphere among samples with free_r > 0
    pos = free_r[free_r > 0.0]
    lcd = float(2.0 * np.max(pos)) if len(pos) else 0.0
    return phi_he, phi_co2, lcd


def analyze_cif(payload: dict) -> dict:
    """Worker entry: payload has path, source, key, seed, n_samples."""
    path = payload["path"]
    try:
        atoms = _load_atoms(path)
        if len(atoms) < 2:
            return asdict(
                PoreRow(
                    source=payload["source"],
                    key=payload["key"],
                    n_atoms=len(atoms),
                    density_g_cm3=float("nan"),
                    void_frac_he=float("nan"),
                    void_frac_co2=float("nan"),
                    lcd_proxy_A=float("nan"),
                    dmin_A=float("nan"),
                    status="too_small",
                )
            )
        dens = _density_g_cm3(atoms)
        dmin = _dmin_periodic(atoms)
        phi_he, phi_co2, lcd = _probe_void_metrics(
            atoms,
            n_samples=int(payload.get("n_samples", 2000)),
            seed=int(payload.get("seed", 0)),
        )
        return asdict(
            PoreRow(
                source=payload["source"],
                key=payload["key"],
                n_atoms=int(len(atoms)),
                density_g_cm3=dens,
                void_frac_he=phi_he,
                void_frac_co2=phi_co2,
                lcd_proxy_A=lcd,
                dmin_A=dmin,
            )
        )
    except Exception as e:  # noqa: BLE001
        return asdict(
            PoreRow(
                source=payload["source"],
                key=payload["key"],
                n_atoms=-1,
                density_g_cm3=float("nan"),
                void_frac_he=float("nan"),
                void_frac_co2=float("nan"),
                lcd_proxy_A=float("nan"),
                dmin_A=float("nan"),
                status="failed",
                error=f"{type(e).__name__}:{e}"[:200],
            )
        )


def _refine_cif_map(refine_dir: Path) -> dict[str, Path]:
    rj = refine_dir / "results.json"
    if not rj.is_file():
        return {}
    blob = json.loads(rj.read_text())
    out: dict[str, Path] = {}
    for r in blob.get("rows", []):
        if "error" in r or not r.get("refined_cif"):
            continue
        p = refine_dir / r["refined_cif"]
        if p.is_file():
            out[str(r["query_id"])] = p
    return out


def _canon_recipe(mofid: str) -> str:
    """metal;;sorted_linkers;;topo — matches Flagship novelty convention."""
    parts = [p.strip() for p in str(mofid).split(";;")]
    if len(parts) < 3:
        return str(mofid).strip()
    metal, linkers, topo = parts[0], parts[1], parts[2]
    links = sorted(x for x in linkers.replace(",", "|").split("|") if x)
    return f"{metal};;{'|'.join(links)};;{topo}"


def gather_strict_novel_cifs(bridge: Path) -> tuple[list[dict], list[dict]]:
    """Return (as_assembled jobs, shcf jobs) for distinct canonical strict-novel recipes."""
    import pandas as pd

    nov_path = bridge / "full_arc_novelty_recipes.csv"
    if not nov_path.is_file():
        raise SystemExit(f"FATAL: missing {nov_path} (run check_full_arc_novelty.py first)")
    nov = pd.read_csv(nov_path)
    # expect columns recipe_canonical, in_full_arc_strict
    col_r = "recipe_canonical" if "recipe_canonical" in nov.columns else "canonical"
    col_f = "in_full_arc_strict" if "in_full_arc_strict" in nov.columns else None
    if col_f is None:
        raise SystemExit(f"FATAL: {nov_path} missing in_full_arc_strict")
    novel_set = {
        str(r)
        for r, v in zip(nov[col_r], nov[col_f])
        if not bool(v)
    }

    log = pd.read_csv(bridge / "assembly_log.csv")
    log["query_id"] = log["query_id"].astype(str)
    shcf = _refine_cif_map(bridge / "ab32_abl_no_strain_prior")
    if not shcf:
        shcf = _refine_cif_map(bridge / "ab32_seq_phys")

    # Prefer e2e selected denovo rows when present.
    e2e_path = bridge / "e2e_eval.csv"
    selected_q: set[str] | None = None
    if e2e_path.is_file():
        e2e = pd.read_csv(e2e_path)
        e2e["query_id"] = e2e["query_id"].astype(str)
        if "pormake_denovo" in e2e.columns:
            selected_q = set(e2e.loc[e2e["pormake_denovo"].astype(bool), "query_id"].astype(str))

    as_ass: list[dict] = []
    shcf_jobs: list[dict] = []
    seen: set[str] = set()
    for _, r in log.iterrows():
        qid = str(r["query_id"])
        if selected_q is not None and qid not in selected_q:
            continue
        recipe = str(r.get("pred_mofid") or "")
        ck = _canon_recipe(recipe)
        if ck not in novel_set or ck in seen:
            continue
        pre = str(r.get("cif_path") or "")
        if not pre or not Path(pre).is_file():
            continue
        seen.add(ck)
        as_ass.append(
            {
                "source": "as_assembled",
                "key": ck,
                "query_id": qid,
                "path": pre,
            }
        )
        if qid in shcf:
            shcf_jobs.append(
                {
                    "source": "shcf",
                    "key": ck,
                    "query_id": qid,
                    "path": str(shcf[qid]),
                }
            )
    return as_ass, shcf_jobs


def sample_arc_cifs(arc_zip: Path, n: int, seed: int) -> list[dict]:
    with zipfile.ZipFile(arc_zip) as zf:
        names = [n_ for n_ in zf.namelist() if n_.lower().endswith(".cif")]
        if not names:
            raise SystemExit(f"FATAL: no CIFs in {arc_zip}")
        rng = np.random.default_rng(seed)
        pick = rng.choice(names, size=min(n, len(names)), replace=False)
        out_dir = HERE / "icml_baselines" / "_arc_cif_cache"
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = []
        for i, name in enumerate(pick):
            dst = out_dir / f"arc_{i:04d}.cif"
            if not dst.is_file():
                dst.write_bytes(zf.read(name))
            jobs.append({"source": "arc", "key": name, "path": str(dst)})
        return jobs


def _stats(xs: np.ndarray) -> dict[str, float]:
    xs = xs[np.isfinite(xs)]
    if len(xs) == 0:
        return {k: float("nan") for k in ("n", "median", "iqr", "p05", "p95", "mean")}
    q25, q75 = np.quantile(xs, [0.25, 0.75])
    return {
        "n": int(len(xs)),
        "median": float(np.median(xs)),
        "iqr": float(q75 - q25),
        "p05": float(np.quantile(xs, 0.05)),
        "p95": float(np.quantile(xs, 0.95)),
        "mean": float(np.mean(xs)),
    }


def _ks_wass(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    from scipy import stats

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 5 or len(b) < 5:
        return {"ks_stat": float("nan"), "ks_pvalue": float("nan"), "wasserstein": float("nan")}
    ks = stats.ks_2samp(a, b)
    return {
        "ks_stat": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "wasserstein": float(stats.wasserstein_distance(a, b)),
    }


def summarize(rows: list[dict]) -> dict[str, Any]:
    by: dict[str, list[dict]] = {}
    for r in rows:
        if r.get("status") != "ok":
            continue
        by.setdefault(r["source"], []).append(r)

    metrics = ["density_g_cm3", "n_atoms", "void_frac_he", "void_frac_co2", "lcd_proxy_A", "dmin_A"]
    summary: dict[str, Any] = {"n_rows_ok": {k: len(v) for k, v in by.items()}, "metrics": {}}
    arc = by.get("arc", [])
    for m in metrics:
        block: dict[str, Any] = {}
        arc_x = np.array([r[m] for r in arc], dtype=float)
        for src, lst in by.items():
            x = np.array([r[m] for r in lst], dtype=float)
            block[src] = _stats(x)
            if src != "arc" and len(arc):
                block[src]["vs_arc"] = _ks_wass(x, arc_x)
        summary["metrics"][m] = block
    return summary


def write_markdown(summary: dict, path: Path) -> None:
    lines = [
        "# Pore / crystal realism audit (Sprint 2)",
        "",
        f"OK counts: `{summary.get('n_rows_ok')}`",
        "",
        "| Metric | Cohort | Median | IQR | P05 | P95 | KS vs ARC | Wasserstein |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric, block in (summary.get("metrics") or {}).items():
        for src, st in block.items():
            vs = st.get("vs_arc") or {}
            lines.append(
                f"| `{metric}` | {src} | {st.get('median', float('nan')):.4g} | "
                f"{st.get('iqr', float('nan')):.4g} | {st.get('p05', float('nan')):.4g} | "
                f"{st.get('p95', float('nan')):.4g} | {vs.get('ks_stat', float('nan')):.4g} | "
                f"{vs.get('wasserstein', float('nan')):.4g} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def plot_distributions(rows: list[dict], out_pdf: Path) -> None:
    """Publication panel: ARC-MOF (n=500) vs HiFlow-MOF Strictly Novel (n=524) only.

    Drops the incomplete ``shcf`` (n=9) cohort entirely — never plot it beside n=524.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [r for r in rows if r.get("status") == "ok" and r.get("source") in ("arc", "as_assembled")]
    n_arc = sum(1 for r in ok if r["source"] == "arc")
    n_sn = sum(1 for r in ok if r["source"] == "as_assembled")
    cohorts = ["arc", "as_assembled"]
    colors = {"arc": "#999999", "as_assembled": "#0072B2"}
    labels = {
        "arc": f"ARC-MOF ($n={n_arc}$)",
        "as_assembled": f"HiFlow-MOF Strictly Novel ($n={n_sn}$)",
    }
    # Four panels: density, CO2/He void (overlaid), LCD proxy, atom count.
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), constrained_layout=True)
    axes = axes.ravel()

    def _hist(ax, key: str, title: str, *, show_legend: bool = False) -> None:
        for src in cohorts:
            xs = np.array([r[key] for r in ok if r["source"] == src], dtype=float)
            xs = xs[np.isfinite(xs)]
            if len(xs) == 0:
                continue
            ax.hist(xs, bins=28, density=True, alpha=0.48, color=colors[src], label=labels[src])
        ax.set_title(title, loc="left", fontsize=9, pad=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(True, axis="y", color="#E5E7EB", lw=0.6)
        ax.tick_params(labelsize=8)
        if show_legend:
            ax.legend(frameon=False, fontsize=7, loc="upper right")

    _hist(axes[0], "density_g_cm3", r"(a) Density ($\mathrm{g\,cm^{-3}}$)", show_legend=True)
    # He + CO2 void fractions on one panel (solid = He, step = CO2).
    ax = axes[1]
    for src, ls in (("arc", "-"), ("as_assembled", "-")):
        he = np.array([r["void_frac_he"] for r in ok if r["source"] == src], dtype=float)
        co = np.array([r["void_frac_co2"] for r in ok if r["source"] == src], dtype=float)
        he, co = he[np.isfinite(he)], co[np.isfinite(co)]
        ax.hist(he, bins=24, density=True, alpha=0.40, color=colors[src],
                label=f"{labels[src]} · He", histtype="stepfilled")
        ax.hist(co, bins=24, density=True, alpha=0.55, color=colors[src],
                label=rf"{labels[src]} · CO$_2$", histtype="step", linewidth=1.6, linestyle=ls)
    ax.set_title(r"(b) He / CO$_2$ void fraction ($r_p{=}1.20$ / $1.65\,\mathrm{\AA}$)", loc="left", fontsize=9, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis="y", color="#E5E7EB", lw=0.6)
    ax.legend(frameon=False, fontsize=6.5, loc="upper right", ncol=1)
    _hist(axes[2], "lcd_proxy_A", r"(c) LCD proxy ($\mathrm{\AA}$)")
    _hist(axes[3], "n_atoms", r"(d) Atom count")
    # No fig.suptitle — LaTeX caption already names the audit.
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


def replot_from_json(json_path: Path, out_pdf: Path) -> None:
    payload = json.loads(json_path.read_text())
    rows = payload.get("rows") or []
    plot_distributions(rows, out_pdf)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bridge-dir", type=Path, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--n-arc", type=int, default=500)
    ap.add_argument("--n-samples", type=int, default=2000, help="MC probe points per cell")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--out-md", type=Path, default=DEFAULT_MD)
    ap.add_argument("--out-fig", type=Path, default=DEFAULT_FIG)
    ap.add_argument("--max-structures", type=int, default=0, help="0 = all strict-novel distinct")
    ap.add_argument(
        "--from-json",
        type=Path,
        default=None,
        help="Replot fig_pore_realism_audit from an existing eval_pore_realism.json (no CIF recompute).",
    )
    args = ap.parse_args(argv)

    if args.from_json is not None:
        jp = args.from_json.resolve()
        if not jp.is_file():
            raise SystemExit(f"FATAL: --from-json not found: {jp}")
        replot_from_json(jp, args.out_fig)
        print(f"[done] replot {args.out_fig}", flush=True)
        return 0

    bridge = (args.bridge_dir or Path(os.environ.get("PAPER_BRIDGE_MS3ALL", DEFAULT_BRIDGE))).resolve()
    arc_zip = args.arc_zip or (
        Path(os.environ["ABL30_ARC_ZIP"]) if os.environ.get("ABL30_ARC_ZIP") else None
    )
    if arc_zip is None or not Path(arc_zip).is_file():
        raise SystemExit("FATAL: --arc-zip / $ABL30_ARC_ZIP required (ARCMOF_20230516.zip)")
    if not bridge.is_dir():
        raise SystemExit(f"FATAL: bridge not found: {bridge}")

    print(f"[pore] bridge={bridge}", flush=True)
    as_ass, shcf = gather_strict_novel_cifs(bridge)
    if args.max_structures > 0:
        as_ass = as_ass[: args.max_structures]
        keys = {j["key"] for j in as_ass}
        shcf = [j for j in shcf if j["key"] in keys]
    print(f"[pore] strict-novel as_assembled={len(as_ass)} shcf={len(shcf)}", flush=True)
    arc_jobs = sample_arc_cifs(Path(arc_zip), args.n_arc, args.seed)
    print(f"[pore] arc sample={len(arc_jobs)}", flush=True)

    jobs = []
    for j in arc_jobs + as_ass + shcf:
        jobs.append(
            {
                **j,
                "n_samples": args.n_samples,
                "seed": args.seed + (hash(j["key"]) % 10_000),
            }
        )

    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(analyze_cif, j): j for j in jobs}
        done = 0
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 50 == 0 or done == len(jobs):
                print(f"[pore] {done}/{len(jobs)}", flush=True)

    summary = summarize(rows)
    payload = {
        "bridge": str(bridge),
        "arc_zip": str(arc_zip),
        "n_samples_mc": args.n_samples,
        "rp_he_A": RP_HE,
        "rp_co2_A": RP_CO2,
        "seed": args.seed,
        "workers": args.workers,
        "n_jobs": len(jobs),
        "n_ok": sum(1 for r in rows if r.get("status") == "ok"),
        "summary": summary,
        "rows": rows,
        "notes": [
            "Read-only audit; no Flagship / assemble_bridge writes.",
            "Void fractions: MC with periodic 3x3x3 image KD-tree vs vdW radii + probe.",
            "lcd_proxy_A = 2 * max free radius to vdW surface among sampled points (LCD approx).",
        ],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2))
    write_markdown(summary, args.out_md)
    plot_distributions(rows, args.out_fig)
    print(f"[done] {args.out_json}", flush=True)
    print(f"[done] {args.out_md}", flush=True)
    print(f"[done] {args.out_fig}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
