#!/usr/bin/env python3
"""Do SDF pore descriptors help? Probes for CO2 uptake (and optionally other labels).

Representations ("arms"): composition, cell scalars (size / density), pore (SDF
descriptors), their combinations, and optionally mean-pooled UMA (--uma-dir) and the
Ablation 21 coarse-grained embeddings (--cg-dir). Questions, same as Ablation 21:

1. energy-pool spread: are the 48 train frames closest in total energy to a query
   distinguishable (centred cosine distance) and is the nearest one the same parent?
2. same-parent retrieval over all train frames (hit@1, hit@5);
3. pool label transfer: inside the energy pool, does the nearest-by-descriptor
   neighbours' CO2 uptake predict the query's uptake better than the pool mean?
4. ridge (and gradient-boosting) R^2 for the target on val/test MOFs, on MOFs with an
   unseen parent, and the paired gain of adding pore descriptors with a MOF-level
   bootstrap 95% CI. Gain over ``composition+cell`` is the number that matters:
   cell scalars already carry the size/density information.

Gate (set before looking): pore descriptors earn a place in Ablation 20 conditioning
only if the CI of the R^2 gain over ``composition+cell`` excludes 0 on unseen parents
in the pooled val+test set, for ridge or boosting.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "ablation_21_cg_gnn"))
from pore_sdf import CELL_FEATURES, FEATURES, PORE_FEATURES  # noqa: E402
from train_cg_encoder import (  # noqa: E402
    LABELS, Split, composition_matrix, distinguish, load_labels, load_uma_mean, mof_mean, pick_lambda, r2, ridge,
)


def zscore(train: np.ndarray, x: np.ndarray) -> np.ndarray:
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return np.clip((x - mu) / sd, -6.0, 6.0).astype(np.float32)


def _gbm():
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return lambda: HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_leaf_nodes=8, l2_regularization=1.0, min_samples_leaf=10, random_state=0
        )
    except Exception:
        return None


def pool_label_transfer(feats, tr: Split, sp: Split, qi, c: int, pool: int, k: int = 5):
    """MAE of kNN-in-energy-pool label transfer vs pool mean, a random member and the oracle."""
    centre = feats["train"].mean(0)
    a = torch.nn.functional.normalize(torch.as_tensor(feats["train"] - centre), dim=-1)
    q = torch.nn.functional.normalize(torch.as_tensor(feats[sp_name(sp, feats)][qi] - centre), dim=-1)
    ytr = tr.y_mof[tr.frame_mof, c]
    yq = sp.y_mof[sp.frame_mof[qi], c]
    rng = np.random.default_rng(0)
    unseen = ~np.isin(sp.parent[qi], np.unique(tr.parent))
    rows = []
    for r in range(len(qi)):
        if np.isnan(yq[r]):
            continue
        idx = np.argsort(np.abs(tr.energy - sp.energy[qi[r]]))[:pool]
        idx = idx[~np.isnan(ytr[idx])]
        if len(idx) < k:
            continue
        sim = (a[idx] @ q[r]).numpy()
        near = idx[np.argsort(-sim)[:k]]
        rows.append((abs(ytr[near].mean() - yq[r]), abs(ytr[idx].mean() - yq[r]),
                     abs(ytr[rng.choice(idx)] - yq[r]), np.abs(ytr[idx] - yq[r]).min(), unseen[r]))
    if not rows:
        return {}
    m = np.array(rows, dtype=float)
    out = {"n": int(len(m))}
    for name, col in (("knn", 0), ("pool_mean", 1), ("random", 2), ("oracle", 3)):
        out[f"mae_{name}"] = float(m[:, col].mean())
    if m[:, 4].sum() >= 10:
        u = m[m[:, 4] > 0]
        out["n_unseen"] = int(len(u))
        for name, col in (("knn", 0), ("pool_mean", 1), ("random", 2), ("oracle", 3)):
            out[f"mae_{name}_unseen"] = float(u[:, col].mean())
    return out


def sp_name(sp, feats):  # which split key this Split corresponds to
    return sp.name


def bootstrap_gain(y, p_base, p_new, n_boot: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    d = r2(y, p_new) - r2(y, p_base)
    gains = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        gains.append(r2(y[i], p_new[i]) - r2(y[i], p_base[i]))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return float(d), float(lo), float(hi)


def probe_target(arms_mof, splits, name, n_boot, with_gbm):
    c = LABELS.index(name)
    tr = splits["train"]
    m_tr = ~np.isnan(tr.y_mof[:, c])
    y_tr = tr.y_mof[m_tr, c]
    gbm = _gbm() if with_gbm else None
    results: dict = {}
    preds: dict = {}  # (model, arm) -> {split: (y, pred, unseen)}
    for arm, feats in arms_mof.items():
        lam = pick_lambda(feats["train"][m_tr], y_tr, tr.mof_parent[m_tr])
        models = {"ridge": lambda xt, yt, xe: ridge(xt, yt, xe, lam)}
        if gbm is not None:
            models["gbm"] = lambda xt, yt, xe: gbm().fit(xt, yt).predict(xe)
        for mname, fit in models.items():
            key = f"{mname}:{arm}"
            results[key] = {"lambda": lam if mname == "ridge" else None}
            preds[key] = {}
            for s in ("val", "test"):
                sp = splits[s]
                m = ~np.isnan(sp.y_mof[:, c])
                p = fit(feats["train"][m_tr], y_tr, feats[s][m])
                y = sp.y_mof[m, c]
                unseen = ~np.isin(sp.mof_parent[m], np.unique(tr.mof_parent))
                preds[key][s] = (y, p, unseen)
                results[key][f"{s}_r2"] = r2(y, p)
                results[key][f"{s}_n"] = int(m.sum())
                if unseen.sum() >= 10:
                    results[key][f"{s}_r2_unseen"] = r2(y[unseen], p[unseen])
                    results[key][f"{s}_n_unseen"] = int(unseen.sum())
            y = np.concatenate([preds[key][s][0] for s in ("val", "test")])
            p = np.concatenate([preds[key][s][1] for s in ("val", "test")])
            u = np.concatenate([preds[key][s][2] for s in ("val", "test")])
            results[key]["pooled_r2"] = r2(y, p)
            if u.sum() >= 10:
                results[key]["pooled_r2_unseen"] = r2(y[u], p[u])
                results[key]["pooled_n_unseen"] = int(u.sum())
    gains = {}
    pairs = [("composition+cell", "composition+cell+pore"), ("composition", "composition+pore"), ("cell", "cell+pore")]
    pairs += [("composition+cell+uma_meanpool", "composition+cell+pore+uma_meanpool")] if "composition+cell+uma_meanpool" in arms_mof else []
    pairs += [("composition+cell+cg", "composition+cell+pore+cg")] if "composition+cell+cg" in arms_mof else []
    for mname in ("ridge", "gbm"):
        for base, new in pairs:
            kb, kn = f"{mname}:{base}", f"{mname}:{new}"
            if kb not in preds or kn not in preds:
                continue
            y = np.concatenate([preds[kb][s][0] for s in ("val", "test")])
            pb = np.concatenate([preds[kb][s][1] for s in ("val", "test")])
            pn = np.concatenate([preds[kn][s][1] for s in ("val", "test")])
            u = np.concatenate([preds[kb][s][2] for s in ("val", "test")])
            g = {"all": bootstrap_gain(y, pb, pn, n_boot)}
            if u.sum() >= 20:
                g["unseen_parent"] = bootstrap_gain(y[u], pb[u], pn[u], n_boot)
            gains[f"{mname}: {new} - {base}"] = g
    return results, gains


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True, help="dir with pore_{train,val,test}.pt")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--uma-dir", default="")
    ap.add_argument("--cg-dir", default="", help="Ablation 21 run dir with cg_embeddings_{split}.pt")
    ap.add_argument("--targets", nargs="+", default=["co2_up_mean"])
    ap.add_argument("--pool", type=int, default=48)
    ap.add_argument("--eval-queries", type=int, default=2000)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--no-gbm", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    labels = load_labels(Path(args.labels))
    splits, raw = {}, {}
    for s in ("train", "val", "test"):
        path = Path(args.cache_dir) / f"pore_{s}.pt"
        splits[s] = Split(path, labels)
        splits[s].name = s
        raw[s] = torch.load(path, map_location="cpu", weights_only=False)["feat"].numpy().astype(np.float64)
    tr = splits["train"]
    names = list(FEATURES)
    ci = [names.index(n) for n in CELL_FEATURES]
    pi = [names.index(n) for n in PORE_FEATURES]
    print({s: (len(sp), len(sp.mof_ids)) for s, sp in splits.items()}, flush=True)
    for t in args.targets:
        c = LABELS.index(t)
        print(f"labelled {t}: train MOFs {int((~np.isnan(tr.y_mof[:, c])).sum())}, "
              f"val {int((~np.isnan(splits['val'].y_mof[:, c])).sum())}, "
              f"test {int((~np.isnan(splits['test'].y_mof[:, c])).sum())}", flush=True)

    comp_tr, elements = composition_matrix(tr.formula)
    comp = {"train": comp_tr}
    for s in ("val", "test"):
        comp[s], _ = composition_matrix(splits[s].formula, elements)
    cell = {s: zscore(raw["train"][:, ci], raw[s][:, ci]) for s in splits}
    pore = {s: zscore(raw["train"][:, pi], raw[s][:, pi]) for s in splits}
    arms_frame = {
        "composition": comp,
        "cell": cell,
        "pore": pore,
        "cell+pore": {s: np.concatenate([cell[s], pore[s]], 1) for s in splits},
    }
    uma = cg = None
    if args.uma_dir:
        uma = {s: load_uma_mean(Path(args.uma_dir) / f"{s}_uma_l012.pt", splits[s].mid) for s in splits}
        if all(v is not None for v in uma.values()):
            arms_frame["uma_meanpool"] = uma
        else:
            uma = None
    if args.cg_dir:
        try:
            cg = {}
            for s in splits:
                blob = torch.load(Path(args.cg_dir) / f"cg_embeddings_{s}.pt", map_location="cpu", weights_only=False)
                m = dict(zip(blob["material_id"], blob["emb"].numpy()))
                cg[s] = np.stack([m[x] for x in splits[s].mid])
            arms_frame["cg"] = cg
        except Exception as exc:
            print("cg arm skipped:", exc)
            cg = None

    report: dict = {"args": vars(args), "features": names, "distinguish": {}, "pool_label_transfer": {}}
    qrng = np.random.default_rng(1)
    qidx = {}
    for s in ("val", "test"):
        sp = splits[s]
        qidx[s] = qrng.choice(len(sp), size=min(args.eval_queries, len(sp)), replace=False)
        report["distinguish"][s] = {}
        for arm, feats in arms_frame.items():
            report["distinguish"][s][arm] = {
                mode: distinguish(feats["train"], feats[s][qidx[s]], tr.energy, sp.energy[qidx[s]], tr.parent,
                                  sp.parent[qidx[s]], args.pool, torch.device(args.device), centred=(mode == "centred"))
                for mode in ("raw", "centred")
            }
    for t in args.targets:
        c = LABELS.index(t)
        report["pool_label_transfer"][t] = {}
        for s in ("val", "test"):
            report["pool_label_transfer"][t][s] = {
                arm: pool_label_transfer(feats, tr, splits[s], qidx[s], c, args.pool)
                for arm, feats in arms_frame.items()
            }

    base = {a: {s: mof_mean(f[s], splits[s]) for s in splits} for a, f in arms_frame.items()}
    arms_mof = {
        "composition": base["composition"],
        "cell": base["cell"],
        "pore": base["pore"],
        "cell+pore": base["cell+pore"],
    }
    def cat(*names_):
        return {s: np.concatenate([base[n][s] for n in names_], 1) for s in splits}
    arms_mof["composition+cell"] = cat("composition", "cell")
    arms_mof["composition+pore"] = cat("composition", "pore")
    arms_mof["composition+cell+pore"] = cat("composition", "cell", "pore")
    if uma is not None:
        arms_mof["uma_meanpool"] = base["uma_meanpool"]
        arms_mof["composition+cell+uma_meanpool"] = cat("composition", "cell", "uma_meanpool")
        arms_mof["composition+cell+pore+uma_meanpool"] = cat("composition", "cell", "pore", "uma_meanpool")
    if cg is not None:
        arms_mof["cg"] = base["cg"]
        arms_mof["composition+cell+cg"] = cat("composition", "cell", "cg")
        arms_mof["composition+cell+pore+cg"] = cat("composition", "cell", "pore", "cg")
    report["property"], report["gains"] = {}, {}
    for t in args.targets:
        report["property"][t], report["gains"][t] = probe_target(arms_mof, splits, t, args.bootstrap, not args.no_gbm)
    (out / "pore_report.json").write_text(json.dumps(report, indent=2, default=float))
    print_report(report)


def print_report(rep: dict) -> None:
    print("\n=== energy-pool distinguishability (centred) ===")
    for s, arms in rep["distinguish"].items():
        for arm, modes in arms.items():
            m = modes["centred"]
            print(f"{s:4s} {arm:13s} pool={m['pool_spread']:.3f} true={m['true_spread']:.3f} ratio={m['spread_ratio']:.2f} "
                  f"poolNN-same-parent={m['pool_nn_same_parent']:.3f} (chance {m['pool_same_parent_chance']:.3f}) "
                  f"hit1={m['hit1_seen_parent']:.3f} hit5={m['hit5_seen_parent']:.3f}")
    for t, splits in rep["pool_label_transfer"].items():
        print(f"\n=== pool label transfer for {t} (MAE in log-uptake units; lower is better) ===")
        for s, arms in splits.items():
            for arm, m in arms.items():
                if not m:
                    continue
                u = f" | unseen n={m['n_unseen']} knn={m['mae_knn_unseen']:.3f} pool={m['mae_pool_mean_unseen']:.3f}" if "n_unseen" in m else ""
                print(f"{s:4s} {arm:13s} n={m['n']} knn={m['mae_knn']:.3f} pool-mean={m['mae_pool_mean']:.3f} "
                      f"random={m['mae_random']:.3f} oracle={m['mae_oracle']:.3f}{u}")
    for t, rows in rep["property"].items():
        print(f"\n=== {t}: R2 (val+test pooled; unseen-parent in brackets) ===")
        for key, r in rows.items():
            u = r.get("pooled_r2_unseen")
            print(f"{key:44s} test={r.get('test_r2', float('nan')):6.3f} pooled={r['pooled_r2']:6.3f}"
                  + (f" [unseen {u:6.3f}, n={r['pooled_n_unseen']}]" if u is not None else ""))
        print(f"--- paired R2 gain of adding pore descriptors (95% bootstrap CI over MOFs) ---")
        for name, g in rep["gains"][t].items():
            cells = [f"{k}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in g.items()]
            print(f"{name:62s}", " | ".join(cells))


if __name__ == "__main__":
    main()
