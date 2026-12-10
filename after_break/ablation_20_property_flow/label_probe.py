"""How predictable is each label? Go / no-go before spending GPU hours.

Ridge regression per MOF with parent-grouped cross-validation (variants of one
parent never straddle folds) and the project's own train -> test split:

    python after_break/ablation_20_property_flow/label_probe.py \\
        --frames /path/Nle150/all_frames.csv \\
        --labels after_break/ablation_20_property_flow/labels/mof_labels.csv \\
        --out    after_break/ablation_20_property_flow/labels/label_probe.json \\
        [--uma-pack $ODAC_EMBED_DIR/train_uma_l012.pt --uma-pack .../val_uma_l012.pt ...]

Feature sets: ``comp`` (element fractions + N + MOF type) and, with
``--uma-pack``, ``comp+uma`` (adds the mean frozen-UMA node feature, 384-d).
A label that ``comp`` already explains well is mostly composition (like total
energy, 99.85%); a label where ``comp+uma`` beats ``comp`` carries structural
signal, which is what a structure-aware generator can exploit.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from families import parent_id  # noqa: E402

LABELS = ["co2_up_20k", "co2_up_mean", "h2o_up_mean", "eads_co2_min",
          "eads_co2_mean", "eads_h2o_min", "eads_h2o_mean"]
_ELEM = re.compile(r"([A-Z][a-z]?)(\d*)")


def composition_vector(formula: str) -> dict[str, float]:
    counts: dict[str, float] = {}
    for el, n in _ELEM.findall(str(formula)):
        counts[el] = counts.get(el, 0.0) + (float(n) if n else 1.0)
    total = sum(counts.values()) or 1.0
    return {k: v / total for k, v in counts.items()}


def ridge_fit_predict(x_tr, y_tr, x_te, lam):
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-8
    a, b = (x_tr - mu) / sd, (x_te - mu) / sd
    ym = y_tr.mean()
    w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y_tr - ym))
    return b @ w + ym


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return float(1.0 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def best_lambda(x, y, groups, lams=(1.0, 10.0, 100.0, 1000.0)):
    ids = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    folds = np.array_split(ids, 5)
    scores = []
    for lam in lams:
        pred = np.zeros_like(y)
        for f in folds:
            te = np.isin(groups, f)
            pred[te] = ridge_fit_predict(x[~te], y[~te], x[te], lam)
        scores.append(((y - pred) ** 2).mean())
    return lams[int(np.argmin(scores))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--uma-pack", action="append", default=[])
    args = ap.parse_args()

    frames = pd.read_csv(args.frames)
    labels = pd.read_csv(args.labels).set_index("mof_name")
    first = frames.sort_values("select_key").drop_duplicates("mof_name").set_index("mof_name")
    comps = {n: composition_vector(f) for n, f in first["formula"].items()}
    elements = sorted({e for c in comps.values() for e in c})
    mof_names = list(first.index)
    x_comp = np.array([[comps[n].get(e, 0.0) for e in elements] for n in mof_names])
    med_n = frames.groupby("mof_name")["natoms"].median().reindex(mof_names).to_numpy()
    types = pd.get_dummies(first["mof_type"]).reindex(mof_names).to_numpy(float)
    feats = {"comp": np.hstack([x_comp, med_n[:, None], types])}

    if args.uma_pack:
        import torch

        emb = {}
        for path in args.uma_pack:
            pack = torch.load(path, map_location="cpu", weights_only=False)
            for mid, e in zip(pack["material_ids"], pack["node_embeddings"]):
                emb[str(mid)] = torch.as_tensor(e).float().mean(0).numpy()
        rows = []
        for n in mof_names:
            mid = str(first.loc[n, "select_key"])
            rows.append(emb.get(mid))
        keep = [i for i, r in enumerate(rows) if r is not None]
        print(f"UMA features for {len(keep)}/{len(mof_names)} MOFs")
        if keep:
            u = np.zeros((len(mof_names), 384))
            for i in keep:
                u[i] = rows[i]
            feats["comp+uma"] = np.hstack([feats["comp"], u])
            feats["_uma_keep"] = np.array(keep)

    split = first["gen_split"].to_numpy()
    groups = np.array([parent_id(n) for n in mof_names])
    report: dict = {}
    for label in LABELS:
        if label not in labels.columns:
            continue
        y_all = labels[label].reindex(mof_names).to_numpy(float)
        entry = {"n_labelled": int(np.isfinite(y_all).sum())}
        for fname, x_full in feats.items():
            if fname.startswith("_"):
                continue
            ok = np.isfinite(y_all)
            if fname == "comp+uma":
                mask = np.zeros(len(mof_names), bool)
                mask[feats["_uma_keep"]] = True
                ok &= mask
            if ok.sum() < 40:
                continue
            x, y, g, sp = x_full[ok], y_all[ok], groups[ok], split[ok]
            lam = best_lambda(x, y, g)
            ids = np.unique(g)
            rng = np.random.default_rng(1)
            rng.shuffle(ids)
            pred = np.zeros_like(y)
            for f in np.array_split(ids, 5):
                te = np.isin(g, f)
                pred[te] = ridge_fit_predict(x[~te], y[~te], x[te], lam)
            res = {
                "ridge_lambda": lam,
                "grouped_cv_r2": r2(y, pred),
                "grouped_cv_mae": float(np.abs(y - pred).mean()),
                "mean_predictor_mae": float(np.abs(y - y.mean()).mean()),
                "y_std": float(y.std()),
            }
            tr, te = sp == "train", sp == "test"
            if tr.sum() > 20 and te.sum() > 10:
                p = ridge_fit_predict(x[tr], y[tr], x[te], lam)
                res["train_to_test_r2"] = r2(y[te], p)
                res["train_to_test_mae"] = float(np.abs(y[te] - p).mean())
            entry[fname] = res
        report[label] = entry
        print(label, json.dumps(entry, indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
