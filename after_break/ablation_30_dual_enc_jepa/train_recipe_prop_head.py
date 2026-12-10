#!/usr/bin/env python3
"""Train the tiny recipe -> co2_wc head (512 -> 256 -> 1) on the FROZEN goal2.enc latent.

Does not touch goal1_cfm_noise.pt / goal2.pt (read-only). Uses ARC *train* labels only:
  * early stopping on a recipe-GROUPED internal holdout of the train file (recipes unseen during fit),
  * the ARC val file is only reported on (split into recipes seen / unseen during fit),
  * the test file (the query set) is never read.

  python train_recipe_prop_head.py --goal-ckpt hydra/.../goal1_cfm_noise.pt \
      --train-csv .../mofid_arc_co2_wc_train.csv --val-csv .../mofid_arc_co2_wc_val.csv \
      --out hydra/.../recipe_prop_head.pt

CPU, about a minute (only ~5k unique recipes are encoded once; the MLP trains on cached latents).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "ablation_29_arc_moformer_jepa"))

from recipe_prop_head import RecipePropHead, enc_fingerprint, encode_recipes  # noqa: E402
from staged_models import Goal1LatentCFM, Goal2AR  # noqa: E402

KEYS = ["metal_key", "linker_set", "topology"]


def load_goal2(path: Path):
    blob = torch.load(path, map_location="cpu", weights_only=False)
    if str(blob.get("stage", "")) == "goal1_cfm" or "cfm" in blob:
        return Goal1LatentCFM.load(path, map_location="cpu").goal2.eval()
    return Goal2AR.load(path, map_location="cpu").eval()


def read_labels(p: Path) -> pd.DataFrame:
    d = pd.read_csv(p)
    if "ok" in d.columns:
        d = d[d["ok"] == 1]
    d = d.dropna(subset=KEYS + ["y"]).copy()
    for k in KEYS:
        d[k] = d[k].astype(str)
    d["y"] = d["y"].astype(float)
    return d.reset_index(drop=True)


def _metrics(y: np.ndarray, yh: np.ndarray) -> dict:
    y, yh = np.asarray(y, float), np.asarray(yh, float)
    if len(y) < 3:
        return {"n": int(len(y))}
    from scipy.stats import spearmanr

    return {
        "n": int(len(y)),
        "mae": float(np.abs(y - yh).mean()),
        "rmse": float(np.sqrt(((y - yh) ** 2).mean())),
        "pearson_r": float(np.corrcoef(y, yh)[0, 1]) if yh.std() > 0 else float("nan"),
        "spearman_r": float(spearmanr(y, yh).correlation) if yh.std() > 0 else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--goal-ckpt", type=Path, required=True, help="goal1_cfm_noise.pt (its embedded goal2) or goal2.pt")
    ap.add_argument("--train-csv", type=Path, required=True)
    ap.add_argument("--val-csv", type=Path, default=None, help="ARC val labels (reported only; never trained on)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--holdout-frac", type=float, default=0.10, help="fraction of train RECIPES held out for early stopping")
    ap.add_argument("--max-train-recipes", type=int, default=0, help="smoke: use only this many unique recipes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("FATAL: --device cuda but CUDA unavailable (this job is CPU-sized; use --device cpu)")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    goal2 = load_goal2(args.goal_ckpt).to(args.device)
    for p in goal2.parameters():
        p.requires_grad_(False)
    fp = enc_fingerprint(goal2)
    print(f"goal2.enc loaded from {args.goal_ckpt} fingerprint={fp} d_model={goal2.d_model}", flush=True)

    tr = read_labels(args.train_csv)
    va = read_labels(args.val_csv) if args.val_csv else None
    tr["rk"] = list(zip(tr[KEYS[0]], tr[KEYS[1]], tr[KEYS[2]]))
    recipes = sorted(set(tr["rk"]))
    if args.max_train_recipes and len(recipes) > args.max_train_recipes:
        pick = rng.choice(len(recipes), args.max_train_recipes, replace=False)
        recipes = sorted(recipes[int(i)] for i in pick)
        tr = tr[tr["rk"].isin(set(recipes))].reset_index(drop=True)
    ridx = {r: i for i, r in enumerate(recipes)}
    print(f"train rows={len(tr)} unique recipes={len(recipes)}  encoding ...", flush=True)
    Z = encode_recipes(goal2, recipes, device=args.device)  # [n_rec, d]

    # recipe-grouped holdout for early stopping (unseen recipes, like the novel candidates we will score)
    perm = rng.permutation(len(recipes))
    n_hold = max(int(round(args.holdout_frac * len(recipes))), 1)
    hold_rec = set(int(i) for i in perm[:n_hold])
    row_rec = np.array([ridx[r] for r in tr["rk"]])
    is_hold = np.array([int(i) in hold_rec for i in row_rec])
    fit_rows, hold_rows = np.where(~is_hold)[0], np.where(is_hold)[0]
    fit_recs = sorted(set(row_rec[fit_rows].tolist()))
    print(f"fit rows={len(fit_rows)} ({len(fit_recs)} recipes) | internal holdout rows={len(hold_rows)} "
          f"({n_hold} unseen recipes)", flush=True)

    z_mean = Z[fit_recs].mean(0)
    z_std = Z[fit_recs].std(0).clamp_min(1e-6)
    Zn = (Z - z_mean) / z_std
    y_all = tr["y"].to_numpy(float)
    y_mean, y_std = float(y_all[fit_rows].mean()), float(y_all[fit_rows].std() or 1.0)
    yn = torch.tensor((y_all - y_mean) / y_std, dtype=torch.float32)
    rr = torch.tensor(row_rec, dtype=torch.long)

    model = RecipePropHead(Z.size(1), args.hidden, args.dropout).to("cpu")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def predict_rows(rows: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            return (model(Zn[rr[rows]]) * y_std + y_mean).numpy()

    best, best_state, bad = 1e9, None, 0
    fit_t = torch.tensor(fit_rows, dtype=torch.long)
    for ep in range(1, args.epochs + 1):
        model.train()
        order = fit_t[torch.randperm(len(fit_t))]
        for i in range(0, len(order), args.batch_size):
            b = order[i : i + args.batch_size]
            loss = F.smooth_l1_loss(model(Zn[rr[b]]), yn[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
        hmae = float(np.abs(predict_rows(hold_rows) - y_all[hold_rows]).mean())
        if hmae < best - 1e-5:
            best, bad = hmae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if ep % 10 == 0 or ep == 1:
            print(f"  ep {ep:3d} holdout(unseen recipes) MAE={hmae:.4f} best={best:.4f}", flush=True)
        if bad >= args.patience:
            print(f"  early stop at ep {ep}", flush=True)
            break
    model.load_state_dict(best_state)
    model.eval()

    metrics: dict = {}
    metrics["internal_holdout_unseen_recipes"] = {
        **_metrics(y_all[hold_rows], predict_rows(hold_rows)),
        "baseline_train_mean_mae": float(np.abs(y_all[hold_rows] - y_mean).mean()),
    }
    fit_set = {recipes[i] for i in fit_recs}
    rec_mean = tr.iloc[fit_rows].groupby(KEYS).y.mean()
    if va is not None and len(va):
        va = va.copy()
        va["rk"] = list(zip(va[KEYS[0]], va[KEYS[1]], va[KEYS[2]]))
        new = sorted(set(va["rk"]) - set(ridx))
        Zv_new = encode_recipes(goal2, new, device=args.device) if new else torch.zeros((0, Z.size(1)))
        zmap = {r: Z[i] for r, i in ridx.items()}
        zmap.update({r: Zv_new[i] for i, r in enumerate(new)})
        Zv = torch.stack([zmap[r] for r in va["rk"]])
        with torch.no_grad():
            yhv = (model((Zv - z_mean) / z_std) * y_std + y_mean).numpy()
        yv = va["y"].to_numpy(float)
        seen = np.array([r in fit_set for r in va["rk"]])
        in_full_train = np.array([r in ridx for r in va["rk"]])
        for nm, m in (("all", np.ones(len(va), bool)), ("seen_in_fit", seen), ("unseen_in_fit", ~seen),
                      ("unseen_in_full_train_pool", ~in_full_train)):
            if m.sum() == 0:
                continue
            e = {**_metrics(yv[m], yhv[m]), "baseline_train_mean_mae": float(np.abs(yv[m] - y_mean).mean())}
            if nm == "seen_in_fit":
                lk = np.array([rec_mean.get(r, np.nan) for r in va["rk"]])[m]
                e["baseline_recipe_lookup_mae"] = float(np.nanmean(np.abs(yv[m] - lk)))
            metrics[f"arc_val_{nm}"] = e
    metrics["sec"] = round(time.time() - t0, 1)
    metrics["n_fit_rows"], metrics["n_fit_recipes"] = int(len(fit_rows)), int(len(fit_recs))

    blob = {
        "stage": "recipe_prop_head",
        "in_dim": int(Z.size(1)),
        "hidden": int(args.hidden),
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "z_mean": z_mean.cpu(),
        "z_std": z_std.cpu(),
        "y_mean": y_mean,
        "y_std": y_std,
        "enc_fingerprint": fp,
        "goal_ckpt": str(args.goal_ckpt),
        "train_csv": str(args.train_csv),
        "metrics": metrics,
        "note": "pre-filter only; trained on ARC train labels; independent of the 3D OOF surrogate",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, args.out)
    args.out.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
