#!/usr/bin/env python3
"""Does the neighbour's representation tell us where the true structure's representation is?

The JEPA-style premise behind "move the neighbour's representation toward the target": with a
FROZEN encoder (``train_repr.py --task energy --save-model``) embed every crystal as ``z``.
For a query q with energy-nearest other-parent train neighbour n, predict ``z_q`` from
``(z_n, E_q - E_n)`` and compare with

* ``copy``         z_n itself (no movement),
* ``mean``         the train mean,
* ``energy_prior`` mean z of the train frames whose energy is closest to E_q (kNN, no neighbour),
* ``mlp_energy``   an MLP of E_q only (learned energy prior),
* ``jepa``         MLP(z_n, E_q - E_n, E_q, E_n) predicting z_q - z_n (the proposed predictor).

Error is the mean squared error in standardised z space per query; paired bootstrap over
parents gives the CI of jepa minus each baseline, split into near-copy neighbours (at most one
block replacement from the query) and structure-novel ones. A linear probe fitted on train z
decodes N, K and E from a representation; applying it to the predicted representation shows
whether the prediction carries the right atom count, block count and energy.

    python after_break/ablation_24_representations/jepa_premise.py --cache-dir <rep_*.pt dir> \
        --ckpt runs_seeds/hier_energy_s0.pt --out jepa_premise_hier_s0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models import ReprNet  # noqa: E402
from reps import Data, collate, to_device  # noqa: E402
from train_repr import block_type_keys, topk_other_parent, unseen_mask  # noqa: E402


@torch.no_grad()
def embed(model: ReprNet, data: Data, dev, bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(data), bs):
        out.append(model.graph_feats(to_device(collate(data, np.arange(s, min(s + bs, len(data)))), dev)).cpu().numpy())
    return np.concatenate(out)


def replacements(a: Counter, b: Counter) -> int:
    return max(sum((a - b).values()), sum((b - a).values()))


class Predictor(nn.Module):
    def __init__(self, d_z: int, d_s: int, use_z: bool, hidden: int = 512):
        super().__init__()
        self.use_z = use_z
        self.net = nn.Sequential(nn.Linear((d_z if use_z else 0) + d_s, hidden), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, d_z))

    def forward(self, z_n, s):
        x = torch.cat([z_n, s], 1) if self.use_z else s
        out = self.net(x)
        return z_n + out if self.use_z else out


def train_predictor(use_z, ztr, nbr_tr, scal_fn, zva, va_pairs, dev, seed, epochs, d_s):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Predictor(ztr.shape[1], d_s, use_z).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    zt = torch.as_tensor(ztr, dtype=torch.float32, device=dev)
    zv = torch.as_tensor(zva, dtype=torch.float32, device=dev)
    k = nbr_tr.shape[1]
    best, best_state, bad = 1e9, None, 0

    def val_loss():
        model.eval()
        with torch.no_grad():
            qi, ni = va_pairs
            pred = model(zt[ni], torch.as_tensor(scal_fn(qi, ni, val=True), dtype=torch.float32, device=dev))
            return float(((pred - zv[qi]) ** 2).mean())

    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(ztr))
        for s in range(0, len(perm), 256):
            q = perm[s : s + 256]
            n = nbr_tr[q, rng.integers(0, k, size=len(q))]
            sc = torch.as_tensor(scal_fn(q, n, val=False), dtype=torch.float32, device=dev)
            loss = ((model(zt[n], sc) - zt[q]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        v = val_loss()
        if v < best - 1e-5:
            best, best_state, bad = v, {k_: x.clone() for k_, x in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 10:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, best


def ridge_probe(x, y, lam=10.0):
    a = np.column_stack([x, np.ones(len(x))])
    w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ y)
    return lambda z: np.column_stack([z, np.ones(len(z))]) @ w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    dev = torch.device(args.device)
    c = Path(args.cache_dir)
    tr, va, te = (Data(c / f"rep_{s}.pt", max_frames=args.max_frames) for s in ("train", "val", "test"))
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = ReprNet(ck["rep"], ck["hidden"]).to(dev)
    model.load_state_dict(ck["state_dict"])
    z = {n: embed(model, d, dev) for n, d in (("train", tr), ("val", va), ("test", te))}
    mu, sd = z["train"].mean(0), z["train"].std(0) + 1e-6
    zs = {n: (v - mu) / sd for n, v in z.items()}
    print(f"embedded: dim {z['train'].shape[1]}  train {len(tr)} val {len(va)} test {len(te)}", flush=True)

    parents = set(tr.parent.tolist())
    nbr_tr = topk_other_parent(tr.E, tr.parent, tr.E, tr.parent, args.k)
    sets = {}
    for name, d in (("val", va), ("test", te)):
        idx = np.where(unseen_mask(d, parents))[0]
        sets[name] = (idx, topk_other_parent(d.E[idx], d.parent[idx], tr.E, tr.parent, 1)[:, 0])
    e_sd = tr.E.std()
    e_mu = tr.E.mean()

    def scal(q, n, val=False, split=None):
        """standardised [E_q - E_n, E_q, E_n]; ``q`` indexes train unless a split name is given."""
        src = {"train": tr, "val": va, "test": te}[split or ("val" if val else "train")]
        eq, en = src.E[q], tr.E[n]
        # asinh keeps the tiny gaps of near-copies (|dE| ~ 0.002 eV) apart from the usual 0.05 eV
        return np.column_stack([np.arcsinh((eq - en) / 0.01), (eq - e_mu) / e_sd, (en - e_mu) / e_sd])

    # ---- predictors
    va_q, va_n = sets["val"]
    te_q, te_n = sets["test"]
    va_pairs = (va_q, va_n)

    def scal_val_fn(q, n, val=False):  # val pairs index val queries, train neighbours
        return scal(q, n, val=val, split="val" if val else "train")

    models = {"jepa": [], "mlp_energy": []}
    for use_z, key in ((True, "jepa"), (False, "mlp_energy")):
        for seed in range(args.seeds):
            m, best = train_predictor(use_z, zs["train"], nbr_tr, scal_val_fn, zs["val"], va_pairs, dev, seed, args.epochs, d_s=3)
            models[key].append(m)
            print(f"  {key} seed {seed}: best val z-MSE {best:.4f}", flush=True)

    @torch.no_grad()
    def predict(key: str, q, n, split: str) -> np.ndarray:
        outp = []
        sc = scal(q, n, split=split)
        for m in models[key]:
            zn = torch.as_tensor(zs["train"][n], dtype=torch.float32, device=dev)
            outp.append(m(zn, torch.as_tensor(sc, dtype=torch.float32, device=dev)).cpu().numpy())
        return np.mean(outp, 0)

    def knn_energy_prior(eq, k=50):
        out = np.zeros((len(eq), zs["train"].shape[1]), dtype=np.float32)
        order = np.argsort(tr.E)
        es = tr.E[order]
        for i, e in enumerate(eq):
            j = np.searchsorted(es, e)
            lo, hi = max(0, j - k // 2), min(len(es), j + k // 2)
            out[i] = zs["train"][order[lo:hi]].mean(0)
        return out

    res = {"args": vars(args), "n_params_encoder": sum(p.numel() for p in model.parameters()), "splits": {}}
    # probe: z -> [E, N, K] fitted on train (frozen)
    targ = lambda d: np.column_stack([d.E, d.N, d.K])
    probe = ridge_probe(zs["train"], targ(tr))
    for split, (q, n), d in (("val", sets["val"], va), ("test", sets["test"], te)):
        z_true = zs[split][q]
        z_n = zs["train"][n]
        preds = {
            "copy": z_n,
            "mean": np.zeros_like(z_true),
            "energy_prior": knn_energy_prior(d.E[q]),
            "mlp_energy": predict("mlp_energy", q, n, split),
            "jepa": predict("jepa", q, n, split),
        }
        ka, kb = block_type_keys_cache(d, q), block_type_keys_cache(tr, n)
        near = np.array([replacements(a, b) <= 1 for a, b in zip(ka, kb)])
        err = {name: ((p - z_true) ** 2).mean(1) for name, p in preds.items()}
        groups = d.parent[q]
        out = {"n_pairs": int(len(q)), "frac_near_copy": float(near.mean()), "z_mse": {}, "paired_vs_jepa": {}, "decode": {}}
        masks = {"all": np.ones(len(q), bool), "near_copy": near, "novel": ~near}
        for mname, m in masks.items():
            if m.sum() < 20:
                continue
            base = err["mean"][m].mean()
            out["z_mse"][mname] = {name: float(e[m].mean()) for name, e in err.items()}
            out["z_mse"][mname]["r2_vs_mean"] = {name: float(1 - e[m].mean() / base) for name, e in err.items()}
            idx = np.where(m)[0]
            ids = np.unique(groups[idx])
            mem = {g: idx[groups[idx] == g] for g in ids}
            rng = np.random.default_rng(0)
            out["paired_vs_jepa"][mname] = {}
            for other in ("copy", "energy_prior", "mlp_energy", "mean"):
                d_all = err["jepa"] - err[other]
                vals = [d_all[np.concatenate([mem[g] for g in rng.choice(ids, size=len(ids))])].mean() for _ in range(args.n_boot)]
                out["paired_vs_jepa"][mname][other] = {"delta_mse": float(d_all[idx].mean()),
                                                      "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
        # decode consistency (probe on the predicted representation)
        t_true = np.column_stack([d.E[q], d.N[q], d.K[q]])
        dec_floor = probe(z_true)
        out["decode"]["probe_on_true_z"] = {"mae_E": float(np.abs(dec_floor[:, 0] - t_true[:, 0]).mean()),
                                            "mae_N": float(np.abs(dec_floor[:, 1] - t_true[:, 1]).mean()),
                                            "mae_K": float(np.abs(dec_floor[:, 2] - t_true[:, 2]).mean())}
        for name, p in preds.items():
            dec = probe(p)
            for mname, m in (("all", np.ones(len(q), bool)), ("novel", ~near)):
                if m.sum() < 20:
                    continue
                out["decode"].setdefault(name, {})[mname] = {
                    "mae_E_vs_target": float(np.abs(dec[m, 0] - t_true[m, 0]).mean()),
                    "mae_N": float(np.abs(dec[m, 1] - t_true[m, 1]).mean()),
                    "mae_K": float(np.abs(dec[m, 2] - t_true[m, 2]).mean())}
        res["splits"][split] = out
    report(res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    print(f"wrote {args.out}")


_KEYS: dict = {}


def block_type_keys_cache(d: Data, idx) -> list[Counter]:
    key = id(d)
    if key not in _KEYS:
        _KEYS[key] = block_type_keys(d)
    return [_KEYS[key][i] for i in idx]


def report(res: dict) -> None:
    f = lambda x: f"{x:+.3f}"
    for split, out in res["splits"].items():
        print(f"\n=== {split}: {out['n_pairs']} unseen-parent pairs, {out['frac_near_copy']:.2f} near-copy ===")
        for mname, v in out["z_mse"].items():
            row = "  ".join(f"{k} {v[k]:.3f}" for k in ("copy", "mean", "energy_prior", "mlp_energy", "jepa"))
            print(f"[{mname}] z-MSE: {row}")
            print(f"        R2 vs mean: " + "  ".join(f"{k} {x:+.3f}" for k, x in v["r2_vs_mean"].items()))
            for other, p in out["paired_vs_jepa"][mname].items():
                print(f"        jepa - {other:12s} {f(p['delta_mse'])} [{f(p['ci95'][0])},{f(p['ci95'][1])}]  (negative = jepa better)")
        print("decode of predicted representation (MAE vs the TRUE query):")
        fl = out["decode"]["probe_on_true_z"]
        print(f"   true z (probe floor): E {fl['mae_E']:.2f} eV  N {fl['mae_N']:.2f}  K {fl['mae_K']:.2f}")
        for name in ("copy", "mean", "energy_prior", "mlp_energy", "jepa"):
            for mname, m in out["decode"].get(name, {}).items():
                print(f"   {name:13s} [{mname:5s}] E {m['mae_E_vs_target']:.2f} eV  N {m['mae_N']:.2f}  K {m['mae_K']:.2f}")


if __name__ == "__main__":
    main()
