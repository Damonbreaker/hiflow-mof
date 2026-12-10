#!/usr/bin/env python3
"""Train a smooth, geometry-sensitive surrogate for ARC ``co2_wc`` (CIF -> working capacity).

Why this exists: the repo has no ARC ``co2_wc`` structure->property predictor (Ab18 / Ab20 critics
regress ODAC ``energy_total``; Ab31 is a generator). ``eval_e2e_cifs.py --eval-prop`` calls this.

Model: StandardScaler + MLPRegressor on ``arc_cif_features.cif_features_v2`` (Gaussian-smeared total
and metal-centred RDF, fixed-grid pore probes, packing fraction, nearest-neighbour stats, cell,
composition). Features are smooth in atomic coordinates, so refined vs assembled CIFs get different
predictions (the old HistGradientBoosting surrogate was piecewise constant -> exact ties).

Leakage control: 5-fold out-of-fold (OOF) over the ARC train pool. The bundle stores, per train
``material_id``, its fold and OOF prediction, plus the 5 fold models. A template CIF copied from
train is scored by the one fold model that never saw it; de novo / novel CIFs use the 5-model mean.

  python train_arc_surrogate.py \
    --arc-zip ARCMOF_20230516.zip \
    --train-csv ../ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_train.csv \
    --val-csv   ../ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_val.csv \
    --out hydra/singlerun/ablation_30_co2_wc_staged/arc_co2_wc_surrogate.joblib
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from arc_cif_features import (  # noqa: E402
    FEATURE_VERSION_V2,
    N_FEAT_V2,
    atoms_from_text,
    cif_features_v2,
    clip8,
    single_thread_worker,
)

_ZF: zipfile.ZipFile | None = None
_BY_STEM: dict[str, str] | None = None


def _init(zpath: str) -> None:
    global _ZF, _BY_STEM
    single_thread_worker()
    _ZF = zipfile.ZipFile(zpath)
    _BY_STEM = {Path(n).stem: n for n in _ZF.namelist() if n.endswith(".cif")}


def _feat_for_id(mid: str):
    assert _ZF is not None and _BY_STEM is not None
    name = _BY_STEM.get(mid)
    if name is None and mid.endswith("_repeat"):
        name = _BY_STEM.get(mid[: -len("_repeat")])
    if name is None:
        return None
    try:
        return cif_features_v2(atoms_from_text(_ZF.read(name).decode("utf-8", errors="replace")))
    except Exception:
        return None


def featurize(ids: list[str], zpath: str, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Returns (X [n_ok, N_FEAT_V2], keep_mask [n])."""
    t0 = time.time()
    feats: list = []
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(zpath,)) as ex:
        for k, f in enumerate(ex.map(_feat_for_id, ids, chunksize=32), 1):
            feats.append(f)
            if k % 2000 == 0:
                print(f"  featurized {k}/{len(ids)} ({time.time()-t0:.0f}s)", flush=True)
    keep = np.array([f is not None for f in feats])
    X = np.stack([f for f in feats if f is not None]) if keep.any() else np.zeros((0, N_FEAT_V2), np.float32)
    return X, keep


def metrics(y: np.ndarray, yh: np.ndarray) -> dict:
    err = yh - y
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "pearson": float(np.corrcoef(y, yh)[0, 1]) if len(y) > 2 else float("nan"),
        "baseline_mean_mae": float(np.mean(np.abs(y - np.mean(y)))),
    }


def make_model(seed: int, hidden: tuple[int, ...], alpha: float):
    from sklearn.compose import TransformedTargetRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    mlp = MLPRegressor(
        hidden_layer_sizes=hidden,
        activation="relu",
        alpha=alpha,
        learning_rate_init=1e-3,
        batch_size=256,
        max_iter=400,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )
    clip = FunctionTransformer(clip8)
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), clip, mlp),
        transformer=StandardScaler(),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arc-zip", type=Path, required=True)
    ap.add_argument("--train-csv", type=Path, required=True)
    ap.add_argument("--val-csv", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-train", type=int, default=0, help="0 = all (templates outside the subset are scored by the ensemble, still unseen)")
    ap.add_argument("--max-val", type=int, default=3000)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--hidden", default="256,128")
    ap.add_argument("--alpha", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    try:
        import joblib
        from sklearn.model_selection import KFold
    except ImportError as e:
        raise SystemExit(f"FATAL: need scikit-learn + joblib in this python: {e}")
    if not args.arc_zip.is_file():
        raise SystemExit(f"FATAL: ARC zip missing: {args.arc_zip}")
    hidden = tuple(int(x) for x in str(args.hidden).split(",") if x)

    tr = pd.read_csv(args.train_csv)
    va = pd.read_csv(args.val_csv)
    for d in (tr, va):
        d.dropna(subset=["material_id", "y"], inplace=True)
        d.drop_duplicates("material_id", inplace=True)
    if args.max_train:
        tr = tr.sample(n=min(args.max_train, len(tr)), random_state=args.seed)
    if args.max_val:
        va = va.sample(n=min(args.max_val, len(va)), random_state=args.seed)
    print(f"train n={len(tr)} val n={len(va)} folds={args.folds} workers={args.workers}", flush=True)

    Xtr, ktr = featurize(tr["material_id"].astype(str).tolist(), str(args.arc_zip), args.workers)
    ids = tr["material_id"].astype(str).to_numpy()[ktr]
    ytr = tr["y"].astype(float).to_numpy()[ktr]
    Xva, kva = featurize(va["material_id"].astype(str).tolist(), str(args.arc_zip), args.workers)
    yva = va["y"].astype(float).to_numpy()[kva]
    print(f"featurized train={len(ytr)}/{len(tr)} val={len(yva)}/{len(va)}", flush=True)
    if len(ytr) < 50 or len(yva) < 10:
        raise SystemExit("FATAL: too few featurized CIFs (zip id mismatch?)")

    kf = KFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_of = np.full(len(ytr), -1, dtype=int)
    oof = np.full(len(ytr), np.nan)
    models = []
    fold_metrics = []
    t0 = time.time()
    for k, (a, b) in enumerate(kf.split(Xtr)):
        m = make_model(args.seed + k, hidden, args.alpha)
        m.fit(Xtr[a], ytr[a])
        oof[b] = m.predict(Xtr[b])
        fold_of[b] = k
        models.append(m)
        fm = metrics(ytr[b], oof[b])
        fm["in_sample_mae"] = float(np.mean(np.abs(m.predict(Xtr[a[:5000]]) - ytr[a[:5000]])))
        fold_metrics.append(fm)
        print(f"fold {k}: oof mae={fm['mae']:.4f} r={fm['pearson']:.3f} in-sample mae={fm['in_sample_mae']:.4f} ({time.time()-t0:.0f}s)", flush=True)
    assert (fold_of >= 0).all() and np.isfinite(oof).all()

    m_oof = metrics(ytr, oof)
    va_pred = np.mean([m.predict(Xva) for m in models], axis=0)
    m_val = metrics(yva, va_pred)
    print("OOF", json.dumps(m_oof), flush=True)
    print("VAL(ensemble)", json.dumps(m_val), flush=True)

    bundle = {
        "kind": "rdf_mlp_oof_ensemble",
        "models": models,
        "n_folds": int(args.folds),
        "fold_of": dict(zip(ids.tolist(), fold_of.tolist())),
        "oof_pred": dict(zip(ids.tolist(), oof.astype(float).tolist())),
        "feature_version": FEATURE_VERSION_V2,
        "n_feat": N_FEAT_V2,
        "feature_module": "arc_cif_features.py:cif_features_v2",
        "target": "co2_wc (ARC, mmol/g working capacity)",
        "y_train_mean": float(np.mean(ytr)),
        "y_train_std": float(np.std(ytr)),
        "n_train": int(len(ytr)),
        "oof": m_oof,
        "fold_metrics": fold_metrics,
        "val": m_val,
        "hidden": list(hidden),
        "alpha": args.alpha,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    args.out.with_suffix(".json").write_text(
        json.dumps({k: v for k, v in bundle.items() if k not in ("models", "fold_of", "oof_pred")}, indent=2)
    )
    print(f"saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
