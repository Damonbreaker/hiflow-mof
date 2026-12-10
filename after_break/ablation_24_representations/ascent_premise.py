#!/usr/bin/env python3
"""Gradient ascent on the neighbour's representation toward a desired energy.

With a FROZEN encoder (``train_repr.py --task energy --save-model``) every crystal has a
representation ``z``. An energy head ``h(z)`` is fitted on train. For a query with desired
energy ``E_q`` and neighbour ``n`` the neighbour's representation is moved by gradient descent on

    (h(z) - E_q)^2  +  lam * |z - z_n|^2  +  mu * |z - z_local|^2

(``z_local`` = mean of the 20 train representations closest to ``z_n``; mu = 0 is plain
minimal-movement ascent). lam and mu are chosen on val, then scored on test by how close ``z*``
is to the TRUE query representation, against copy, the train mean and an energy-only prior.

Two neighbour regimes:
* ``nearest``: energy-nearest other-parent train frame, |dE| ~ 0.03 eV (Ablation 7 retrieval).
  The energy gap is already closed, so ascent has almost nothing to do.
* ``offset``: a random other-parent frame among ranks 50-200 by energy distance (|dE| of order eV),
  i.e. a desired energy the train set does not contain.

    python after_break/ablation_24_representations/ascent_premise.py --cache-dir <dir with rep_*.pt> \
        --ckpt runs_seeds/atom_energy_s0.pt --out ascent_atom_s0.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jepa_premise import block_type_keys_cache, embed, replacements, ridge_probe  # noqa: E402
from models import ReprNet  # noqa: E402
from reps import Data  # noqa: E402
from train_repr import topk_other_parent, unseen_mask  # noqa: E402


def train_energy_head(ztr, etr, zva, eva, dev, seed=0, epochs=150):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(ztr.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 1)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    zt, et = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (ztr, etr))
    zv, ev = (torch.as_tensor(x, dtype=torch.float32, device=dev) for x in (zva, eva))
    best, state, bad = 1e9, None, 0
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(zt))
        for s in range(0, len(perm), 256):
            b = perm[s : s + 256]
            loss = ((net(zt[b]).squeeze(-1) - et[b]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = float(((net(zv).squeeze(-1) - ev) ** 2).mean())
        if v < best - 1e-6:
            best, state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 15:
                break
    net.load_state_dict(state)
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def ascend(z0, e_q, head, e_mu, e_sd, lam, mu, z_loc, steps=150, lr=0.05):
    """Independent minimisation per row; energies in eV inside the loss."""
    z = z0.clone().requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        e = head(z).squeeze(-1) * e_sd + e_mu
        loss = ((e - e_q) ** 2 + lam * ((z - z0) ** 2).sum(1) + mu * ((z - z_loc) ** 2).sum(1)).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return z.detach()


def pick(e_q, par_q, e_tr, par_tr, lo, hi, rng):
    top = topk_other_parent(e_q, par_q, e_tr, par_tr, hi)
    return top[np.arange(len(e_q)), rng.integers(lo, hi, size=len(e_q))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150)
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
    mu_z, sd_z = z["train"].mean(0), z["train"].std(0) + 1e-6
    zs = {n: ((v - mu_z) / sd_z).astype(np.float32) for n, v in z.items()}
    e_mu, e_sd = float(tr.E.mean()), float(tr.E.std())
    head = train_energy_head(zs["train"], (tr.E - e_mu) / e_sd, zs["val"], (va.E - e_mu) / e_sd, dev)
    with torch.no_grad():
        pt = head(torch.as_tensor(zs["test"], device=dev)).squeeze(-1).cpu().numpy() * e_sd + e_mu
    res = {"args": vars(args), "head_test_mae_eV": float(np.abs(pt - te.E).mean())}
    print(f"energy head from z: test MAE {res['head_test_mae_eV']:.2f} eV (energy std {e_sd:.0f})", flush=True)
    probe = ridge_probe(zs["train"], np.column_stack([tr.E, tr.N, tr.K]))
    parents = set(tr.parent.tolist())
    order = np.argsort(tr.E)
    es_sorted = tr.E[order]
    ztr_t = torch.as_tensor(zs["train"], device=dev)

    def energy_prior(eq, k=50):
        out = np.zeros((len(eq), zs["train"].shape[1]), dtype=np.float32)
        for i, e in enumerate(eq):
            j = np.searchsorted(es_sorted, e)
            out[i] = zs["train"][order[max(0, j - k // 2) : min(len(es_sorted), j + k // 2)]].mean(0)
        return out

    def local_mean(z0, n, k=20):
        """mean of the k train representations nearest to z0 among other-parent frames."""
        zt0 = torch.as_tensor(z0, device=dev)
        out = []
        for s in range(0, len(z0), 256):
            d = torch.cdist(zt0[s : s + 256], ztr_t)
            out.append(ztr_t[d.topk(k + 5, largest=False).indices[:, 1 : k + 1]].mean(1))
        return torch.cat(out)

    for regime, (lo, hi) in (("nearest", (0, 1)), ("offset", (50, 200))):
        rng = np.random.default_rng(0)
        pairs = {}
        for name, d in (("val", va), ("test", te)):
            q = np.where(unseen_mask(d, parents))[0]
            if hi == 1:
                n = topk_other_parent(d.E[q], d.parent[q], tr.E, tr.parent, 1)[:, 0]
            else:
                n = pick(d.E[q], d.parent[q], tr.E, tr.parent, lo, hi, rng)
            pairs[name] = (q, n)

        def run(name, lam, mu_):
            q, n = pairs[name]
            d = {"val": va, "test": te}[name]
            z0 = torch.as_tensor(zs["train"][n], device=dev)
            e_q = torch.as_tensor(d.E[q], dtype=torch.float32, device=dev)
            zl = local_mean(zs["train"][n], n) if mu_ > 0 else z0
            outs = []
            for s in range(0, len(q), 512):
                sl = slice(s, s + 512)
                outs.append(ascend(z0[sl], e_q[sl], head, e_mu, e_sd, lam, mu_, zl[sl], args.steps).cpu().numpy())
            return np.concatenate(outs)

        def zmse(p, name):
            q, _ = pairs[name]
            d = {"val": va, "test": te}[name]
            return ((p - zs[name][q]) ** 2).mean(1)

        # tune lam / mu on val
        grid = [(l, m) for l in (1e-3, 1e-2, 1e-1, 1.0) for m in (0.0, 1e-2, 1e-1, 1.0)]
        scores = {}
        for l, m in grid:
            scores[(l, m)] = float(zmse(run("val", l, m), "val").mean())
        best_plain = min((g for g in grid if g[1] == 0.0), key=lambda g: scores[g])
        best_local = min((g for g in grid if g[1] > 0.0), key=lambda g: scores[g])
        q, n = pairs["test"]
        preds = {"copy": zs["train"][n], "mean": np.zeros_like(zs["test"][q]), "energy_prior": energy_prior(te.E[q]),
                 "ascent": run("test", *best_plain), "ascent_local": run("test", *best_local)}
        err = {k: ((p - zs["test"][q]) ** 2).mean(1) for k, p in preds.items()}
        ka, kb = block_type_keys_cache(te, q), block_type_keys_cache(tr, n)
        near = np.array([replacements(a, b) <= 1 for a, b in zip(ka, kb)])
        groups = te.parent[q]
        dE = te.E[q] - tr.E[n]
        out = {"n_pairs": int(len(q)), "median_abs_dE": float(np.median(np.abs(dE))), "frac_near_copy": float(near.mean()),
               "chosen": {"ascent": best_plain, "ascent_local": best_local}, "val_scores": {str(k): v for k, v in scores.items()},
               "z_mse": {}, "paired": {}, "decode": {}}
        for mname, m in (("all", np.ones(len(q), bool)), ("near_copy", near), ("novel", ~near)):
            if m.sum() < 20:
                continue
            out["z_mse"][mname] = {k: float(e[m].mean()) for k, e in err.items()}
            idx = np.where(m)[0]
            ids = np.unique(groups[idx])
            mem = {g: idx[groups[idx] == g] for g in ids}
            r2 = np.random.default_rng(1)
            out["paired"][mname] = {}
            for a_, b_ in (("ascent", "copy"), ("ascent", "energy_prior"), ("ascent", "mean"), ("ascent_local", "energy_prior"),
                           ("ascent_local", "copy")):
                dd = err[a_] - err[b_]
                vals = [dd[np.concatenate([mem[g] for g in r2.choice(ids, size=len(ids))])].mean() for _ in range(args.n_boot)]
                out["paired"][mname][f"{a_}-{b_}"] = {"delta": float(dd[idx].mean()), "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
        t_true = np.column_stack([te.E[q], te.N[q], te.K[q]])
        for k, p in preds.items():
            dec = probe(p)
            with torch.no_grad():
                hit = np.abs(head(torch.as_tensor(p, device=dev)).squeeze(-1).cpu().numpy() * e_sd + e_mu - te.E[q])
            out["decode"][k] = {"head_energy_gap_to_target_eV": float(hit.mean()), "mae_N": float(np.abs(dec[:, 1] - t_true[:, 1]).mean()),
                                "mae_K": float(np.abs(dec[:, 2] - t_true[:, 2]).mean())}
        res[regime] = out
        print(f"\n=== regime {regime}: {out['n_pairs']} test pairs, median |dE| {out['median_abs_dE']:.3f} eV, near-copy {out['frac_near_copy']:.2f}; chosen {out['chosen']} ===")
        for mname, v in out["z_mse"].items():
            print(f"[{mname}] z-MSE  " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()))
            for k, p in out["paired"][mname].items():
                print(f"      {k:26s} {p['delta']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]  (negative = ascent better)")
        for k, v in out["decode"].items():
            print(f"   decode {k:13s} head-energy gap to target {v['head_energy_gap_to_target_eV']:.2f} eV   N MAE {v['mae_N']:.2f}   K MAE {v['mae_K']:.2f}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
