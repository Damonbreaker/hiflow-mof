#!/usr/bin/env python3
"""Property-nearest retrieval baseline: is retrieval already enough, or do we need flow?

For each labelled val/test MOF, pick ``k`` other-parent train frames with nearest
property ``y`` and ``|N - N_q| <= n_tol`` (same rule Ablation 20 uses for flow starts).
Report, on unseen-parent queries:

* median / mean ``|y_neighbour - y_query|`` (true GCMC labels; log1p for uptakes)
* fraction of queries where the best-of-k neighbour is already within ``eps`` of the target
* ``|ΔN|`` and whether ``pretty_formula`` matches (structure novelty proxies)
* control: N-nearest other-parent retrieval (shows property retrieval is doing work)

Go/no-go before Stage-2/3 GPU time: if neighbours already hit ``y`` *and* match formula/N,
flow cannot beat retrieval; if they hit ``y`` but differ in N/formula, flow must move
geometry without spoiling ``y``; if they miss ``y``, there is headroom for
property-conditioned flow to beat the neighbour.

    python after_break/ablation_20_property_flow/retrieval_property_baseline.py \\
        --frames-root baselines/crystalflow/data/odac_nle150 \\
        --labels after_break/ablation_20_property_flow/labels/mof_labels.csv \\
        --property h2o_up_mean --out after_break/ablation_20_property_flow/results/h2o_retrieval.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families import parent_id  # noqa: E402

_FORMULA_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")


def _log1p_if_uptake(y: pd.Series, prop: str) -> pd.Series:
    # Working capacity can be slightly negative from GCMC noise; clip then log1p.
    if "_up_" in prop or "_wc_" in prop:
        return np.log1p(y.clip(lower=0.0).astype(float))
    # co2_h2o_log_ratio and eads_* stay in native units
    return y.astype(float)


def _bag(formula: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for el, n in _FORMULA_TOKEN.findall(str(formula)):
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def _l1_bags(a: dict[str, int], b: dict[str, int]) -> float:
    keys = set(a) | set(b)
    return float(sum(abs(a.get(k, 0) - b.get(k, 0)) for k in keys))


def build_split(df: pd.DataFrame, y_by_mof: pd.Series) -> pd.DataFrame:
    out = df.copy()
    out["parent"] = out["mof_name"].map(parent_id)
    out["y"] = out["mof_name"].map(y_by_mof)
    out = out[out["y"].notna()].copy()
    out["N"] = out["natoms"].astype(int)
    return out.reset_index(drop=True)


def per_mof(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("mof_name", as_index=False).agg(
        y=("y", "median"),
        N=("N", "median"),
        parent=("parent", "first"),
        material_id=("material_id", "first"),
        pretty_formula=("pretty_formula", "first"),
    )
    g["N"] = g["N"].astype(int)
    return g


def topk_property(q_y, q_N, q_par, tr_y, tr_N, tr_par, k: int, n_tol: int) -> np.ndarray:
    out = np.full((len(q_y), k), -1, dtype=np.int64)
    for i in range(len(q_y)):
        d = np.abs(tr_y - q_y[i])
        d[tr_par == q_par[i]] = np.inf
        d[np.abs(tr_N - q_N[i]) > n_tol] = np.inf
        if not np.isfinite(d).any():
            continue
        order = np.argsort(d)
        chosen, seen = [], {q_par[i]}
        for j in order:
            if not np.isfinite(d[j]):
                break
            if tr_par[j] in seen:
                continue
            seen.add(tr_par[j])
            chosen.append(int(j))
            if len(chosen) == k:
                break
        out[i, : len(chosen)] = chosen
    return out


def _comp_matrix(mofs: pd.DataFrame) -> np.ndarray:
    bags = [_bag(f) for f in mofs["pretty_formula"]]
    vocab = sorted({e for b in bags for e in b})
    idx = {e: i for i, e in enumerate(vocab)}
    X = np.zeros((len(mofs), len(vocab) + 1), dtype=np.float64)
    for r, b in enumerate(bags):
        for e, c in b.items():
            X[r, idx[e]] = c
        X[r, -1] = mofs.iloc[r]["N"]
    return X


def pack(best_dy, mean_dy, dN, form_match, comp_l1, eps: float) -> dict:
    if len(best_dy) < 5:
        return {"n": int(len(best_dy))}
    bd, md, dn = np.asarray(best_dy), np.asarray(mean_dy), np.asarray(dN)
    fm, cl = np.asarray(form_match, dtype=float), np.asarray(comp_l1)
    return {
        "n": int(len(bd)),
        "median_best_abs_dy": float(np.median(bd)),
        "mean_best_abs_dy": float(bd.mean()),
        "median_mean_abs_dy_over_k": float(np.median(md)),
        "frac_best_within_eps": float((bd <= eps).mean()),
        "median_abs_dN": float(np.median(dn)),
        "mean_abs_dN": float(dn.mean()),
        "frac_abs_dN_le_2": float((dn <= 2).mean()),
        "frac_formula_match": float(fm.mean()),
        "median_comp_l1": float(np.median(cl)),
        "frac_near_copy_proxy": float(((dn <= 2) & (cl <= 4)).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames-root", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--property", default="h2o_up_mean")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--n-tol", type=int, default=10)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--family-disjoint-train", action="store_true")
    ap.add_argument(
        "--retrieve-by",
        choices=("property", "energy"),
        default="property",
        help="property: Ablation-20 neighbour rule. energy: start from energy-nearest other-parent "
             "(RetFlow-style) and score |y_n - y_q| on the uptake label — the setting where flow "
             "conditioned on y can beat the neighbour on y.",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = pd.read_csv(args.labels)
    if args.property not in labels.columns:
        raise SystemExit(f"{args.property} not in labels")
    lab = labels.set_index("mof_name")
    y_by = _log1p_if_uptake(lab[args.property], args.property)

    root = Path(args.frames_root)
    # attach DFT energy for energy-nearest retrieval (per-frame, then median per MOF)
    raw = {s: pd.read_csv(root / f"{s}.csv") for s in ("train", "val", "test")}
    frames = {}
    for s, df in raw.items():
        df = build_split(df, y_by)
        if "energy_total" in raw[s].columns:
            e_map = raw[s].assign(parent=raw[s]["mof_name"].map(parent_id)).groupby("mof_name")["energy_total"].median()
            df["E"] = df["mof_name"].map(e_map)
        else:
            df["E"] = np.nan
        frames[s] = df
    if args.family_disjoint_train:
        held = set(frames["val"]["parent"]) | set(frames["test"]["parent"])
        before = frames["train"]["mof_name"].nunique()
        frames["train"] = frames["train"][~frames["train"]["parent"].isin(held)].copy()
        print(f"family-disjoint train MOFs {before} -> {frames['train']['mof_name'].nunique()}")

    def per_mof_e(df: pd.DataFrame) -> pd.DataFrame:
        g = df.groupby("mof_name", as_index=False).agg(
            y=("y", "median"), N=("N", "median"), parent=("parent", "first"),
            material_id=("material_id", "first"), pretty_formula=("pretty_formula", "first"),
            E=("E", "median"),
        )
        g["N"] = g["N"].astype(int)
        return g

    tr, va, te = per_mof_e(frames["train"]), per_mof_e(frames["val"]), per_mof_e(frames["test"])
    train_parents = set(tr["parent"])
    Xtr = _comp_matrix(tr)
    ridge = Ridge(alpha=1.0).fit(Xtr, tr["y"].to_numpy())
    print(f"composition(+N) ridge train R2={ridge.score(Xtr, tr['y']):.3f}")

    results = {
        "property": args.property,
        "retrieve_by": args.retrieve_by,
        "transform": (
            "log1p" if ("_up_" in args.property or "_wc_" in args.property) else "none"
        ),
        "units_note": (
            "|dy| in log1p(mmol/g) for uptake/wc; eV for eads_*; "
            "native for *_log_ratio"
        ),
        "k": args.k,
        "n_tol": args.n_tol,
        "eps": args.eps,
        "family_disjoint_train": bool(args.family_disjoint_train),
        "n_train_mofs": int(len(tr)),
        "comp_ridge_train_r2": float(ridge.score(Xtr, tr["y"])),
        "splits": {},
        "verdict_keys": {
            "headroom": "1 - frac_best_within_eps on unseen_parent (room for flow to beat neighbour on y)",
            "not_just_copy": "1 - frac_near_copy_proxy (neighbour differs in N/composition)",
            "property_retrieval_helps": "property-nearest median|dy| << N-nearest control",
            "flow_setting": "retrieve_by=energy + condition flow on y: neighbour is energy-matched but "
                            "usually far in y → flow can beat neighbour on the uptake property",
        },
    }

    tr_y, tr_N, tr_par = tr["y"].to_numpy(), tr["N"].to_numpy(), tr["parent"].to_numpy()
    tr_E = tr["E"].to_numpy()
    tr_bags = [_bag(f) for f in tr["pretty_formula"]]

    for split_name, qdf in (("val", va), ("test", te)):
        q = qdf.reset_index(drop=True)
        if args.retrieve_by == "property":
            nbr = topk_property(q["y"].to_numpy(), q["N"].to_numpy(), q["parent"].to_numpy(),
                                tr_y, tr_N, tr_par, args.k, args.n_tol)
        else:
            # energy-nearest, still |dN|<=n_tol and other parent; score gaps on uptake y
            nbr = topk_property(q["E"].to_numpy(), q["N"].to_numpy(), q["parent"].to_numpy(),
                                tr_E, tr_N, tr_par, args.k, args.n_tol)
        best_dy, mean_dy, dN, form_match, comp_l1, keep = [], [], [], [], [], []
        for i in range(len(q)):
            idxs = [j for j in nbr[i] if j >= 0]
            if not idxs:
                continue
            dys = np.abs(tr_y[idxs] - q["y"].iloc[i])
            jbest = idxs[int(np.argmin(dys))]
            best_dy.append(float(dys.min()))
            mean_dy.append(float(dys.mean()))
            dN.append(float(abs(tr_N[jbest] - q["N"].iloc[i])))
            qb, tb = _bag(q["pretty_formula"].iloc[i]), tr_bags[jbest]
            form_match.append(1.0 if qb == tb else 0.0)
            comp_l1.append(_l1_bags(qb, tb))
            keep.append(i)
        q = q.iloc[keep].reset_index(drop=True)
        unseen = np.array([p not in train_parents for p in q["parent"]])
        bd, md, dn, fm, cl = map(np.asarray, (best_dy, mean_dy, dN, form_match, comp_l1))

        # N-nearest control (same k, n_tol, other parent)
        nbr_N = topk_property(q["N"].to_numpy().astype(float), q["N"].to_numpy(), q["parent"].to_numpy(),
                              tr_N.astype(float), tr_N, tr_par, args.k, args.n_tol)
        dy_N = []
        for i in range(len(q)):
            idxs = [j for j in nbr_N[i] if j >= 0]
            if idxs:
                dy_N.append(float(np.min(np.abs(tr_y[idxs] - q["y"].iloc[i]))))
        dy_N = np.asarray(dy_N, dtype=float)

        block = {
            "all": pack(bd, md, dn, fm, cl, args.eps),
            "unseen_parent": pack(bd[unseen], md[unseen], dn[unseen], fm[unseen], cl[unseen], args.eps),
            "seen_parent": pack(bd[~unseen], md[~unseen], dn[~unseen], fm[~unseen], cl[~unseen], args.eps),
            "control_N_nearest": {
                "n": int(len(dy_N)),
                "median_best_abs_dy": float(np.median(dy_N)) if len(dy_N) else None,
                "frac_best_within_eps": float((dy_N <= args.eps).mean()) if len(dy_N) else None,
            },
        }
        u = block["unseen_parent"]
        if u.get("n", 0) >= 5:
            headroom = 1.0 - u["frac_best_within_eps"]
            not_copy = 1.0 - u["frac_near_copy_proxy"]
            if args.retrieve_by == "property":
                # Property retrieval often saturates y; flow only helps the residual misses,
                # or must be scored on structure/validity — not |dy| vs neighbour.
                suggest = bool(headroom >= 0.3 and not_copy >= 0.5)
                note = (
                    "property-nearest already hits y for most queries; training flow to beat "
                    "neighbour on y has little headroom. Prefer retrieve_by=energy + condition on y, "
                    "or score flow on validity/diversity at matched y."
                    if headroom < 0.3
                    else "enough misses for flow to beat property-nearest neighbour on y."
                )
            else:
                suggest = bool(headroom >= 0.3)
                note = (
                    "energy-nearest neighbour is far in uptake y → condition RetFlow on y and "
                    "require frac_flow_beats_retrieval_* > 0.5 on unseen parents."
                    if suggest
                    else "even energy-nearest neighbours already match y; little headroom."
                )
            block["recommendation"] = {
                "headroom_for_flow_on_y": headroom,
                "neighbour_not_near_copy": not_copy,
                "property_vs_N_retrieval_median_dy": [
                    u["median_best_abs_dy"],
                    block["control_N_nearest"]["median_best_abs_dy"],
                ],
                "suggest_train_flow": suggest,
                "note": note,
            }
        results["splits"][split_name] = block
        print(
            f"[{split_name}/unseen] n={u.get('n')} median|dy|={u.get('median_best_abs_dy')} "
            f"frac|dy|<={args.eps}={u.get('frac_best_within_eps')} "
            f"frac_near_copy≈{u.get('frac_near_copy_proxy')} median|dN|={u.get('median_abs_dN')} "
            f"| N-ctrl median|dy|={block['control_N_nearest']['median_best_abs_dy']} "
            f"suggest_flow={block.get('recommendation', {}).get('suggest_train_flow')}"
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
