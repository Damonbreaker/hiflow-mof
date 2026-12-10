#!/usr/bin/env python3
"""Train an MPNN on one MOF representation and score it on two tasks.

``--task energy``  Delta learning of the total energy. ``E = eps . composition + r`` with the
                   per-element reference energies ``eps`` fitted on train; the network predicts the
                   residual ``r`` as an extensive sum over its nodes. Scored on unseen-parent frames
                   by RMSE/MAE of ``r`` against (i) composition only (predict r = 0) and (ii) a ridge
                   on block types (kind + formula). A representation helps if it beats both.
``--task dn``      The end use. For a query the closest-energy train crystal of ANOTHER parent is
                   the neighbour (Ablation 7 retrieval). Given the neighbour's structure and the two
                   energies, predict ``dN = N_query - N_neighbour`` and ``dK`` (block count change).
                   Compared with predicting 0 and with scalar-only models (no structure).

    python after_break/ablation_24_representations/train_repr.py --cache-dir <dir with rep_*.pt> \
        --rep hier --task energy --out-dir runs
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from models import ReprNet, mlp  # noqa: E402
from reps import REPS, Data, collate, size_stats, to_device  # noqa: E402


# ------------------------------------------------------------------------------ helpers
def seed_all(s: int) -> None:
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def fit_eps(train: Data) -> np.ndarray:
    cols = np.where(train.counts.sum(0) > 0)[0]
    eps = np.zeros(train.counts.shape[1])
    sol, *_ = np.linalg.lstsq(train.counts[:, cols], train.E, rcond=None)
    eps[cols] = sol
    return eps


def block_type_keys(d: Data) -> list[Counter]:
    out = []
    for r, c in zip(d.recs, d.comp):
        keys = Counter()
        for kd, row in zip(r["kind"].tolist(), c):
            nz = np.nonzero(row)[0]
            keys[(kd, tuple((int(z), int(row[z])) for z in nz))] += 1
        out.append(keys)
    return out


def type_baseline(train: Data, evals: dict[str, Data], r_tr: np.ndarray, lam: float = 100.0, min_count: int = 3):
    tk = block_type_keys(train)
    cnt = Counter(k for c in tk for k in c)
    vocab = {k: i for i, k in enumerate(k for k, n in cnt.items() if n >= min_count)}

    def mat(keys):
        x = np.zeros((len(keys), len(vocab)), dtype=np.float32)
        for i, c in enumerate(keys):
            for k, n in c.items():
                j = vocab.get(k)
                if j is not None:
                    x[i, j] = n
        return x

    xtr = mat(tk).astype(np.float64)
    delta = np.linalg.solve(xtr.T @ xtr + lam * np.eye(len(vocab)), xtr.T @ r_tr)
    return {name: mat(block_type_keys(d)) @ delta for name, d in evals.items()}


def unseen_mask(d: Data, train_parents: set) -> np.ndarray:
    return np.array([p not in train_parents for p in d.parent])


def batches(idx: np.ndarray, bs: int, shuffle: bool, rng):
    idx = rng.permutation(idx) if shuffle else idx
    for s in range(0, len(idx), bs):
        yield idx[s : s + bs]


def topk_other_parent(e_q, par_q, e_tr, par_tr, k: int, chunk: int = 256) -> np.ndarray:
    out = np.zeros((len(e_q), k), dtype=np.int64)
    for s in range(0, len(e_q), chunk):
        d = np.abs(e_q[s : s + chunk, None] - e_tr[None, :])
        d[par_q[s : s + chunk, None] == par_tr[None, :]] = np.inf
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        pd_ = np.take_along_axis(d, part, 1)
        out[s : s + chunk] = np.take_along_axis(part, np.argsort(pd_, axis=1), 1)
    return out


# ----------------------------------------------------------------------------- energy task
def run_energy(args, tr: Data, va: Data, te: Data, dev) -> dict:
    eps = fit_eps(tr)
    r = {n: d.E - d.counts @ eps for n, d in (("train", tr), ("val", va), ("test", te))}
    s = float(r["train"].std())
    parents = set(tr.parent.tolist())
    mu_, mt_ = unseen_mask(va, parents), unseen_mask(te, parents)
    va_idx, te_idx = np.where(mu_)[0], np.where(mt_)[0]
    rng = np.random.default_rng(args.seed)
    if len(va_idx) > args.val_frames:
        va_idx_fast = rng.choice(va_idx, size=args.val_frames, replace=False)
    else:
        va_idx_fast = va_idx
    base = type_baseline(tr, {"val": va, "test": te}, r["train"])

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    out = {"baselines": {
        "composition_only_rmse_test_unseen": rmse(r["test"][te_idx], 0.0),
        "composition_only_mae_test_unseen": float(np.abs(r["test"][te_idx]).mean()),
        "block_type_ridge_rmse_test_unseen": rmse(r["test"][te_idx], base["test"][te_idx]),
        "block_type_ridge_mae_test_unseen": float(np.abs(r["test"][te_idx] - base["test"][te_idx]).mean()),
        "residual_std_train": s}}
    model = ReprNet(args.rep, args.hidden).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    huber = nn.HuberLoss(delta=1.0)
    tr_idx = np.arange(len(tr))
    if args.max_train_frames and len(tr_idx) > args.max_train_frames:
        tr_idx = rng.choice(tr_idx, size=args.max_train_frames, replace=False)

    @torch.no_grad()
    def predict(data: Data, idx: np.ndarray) -> np.ndarray:
        model.eval()
        out_ = []
        for b in batches(idx, 128, False, rng):
            out_.append((model.energy(to_device(collate(data, b), dev)) * s).cpu().numpy())
        return np.concatenate(out_)

    best, best_state, bad, hist = 1e9, None, 0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        tot = n = 0
        for b in batches(tr_idx, args.batch, True, rng):
            batch = to_device(collate(tr, b), dev)
            y = torch.as_tensor(r["train"][b] / s, dtype=torch.float32, device=dev)
            loss = huber(model.energy(batch), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(b)
            n += len(b)
        sched.step()
        v = rmse(predict(va, va_idx_fast), r["val"][va_idx_fast])
        hist.append({"epoch": ep, "train_huber": tot / n, "val_rmse_unseen": v, "sec": time.time() - t0})
        print(f"[{args.rep}/energy] ep {ep:3d} train {tot / n:.4f}  val unseen RMSE {v:.3f} eV  {time.time() - t0:.0f}s", flush=True)
        if v < best - 1e-4:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    if args.save_model:
        Path(args.out_dir).mkdir(parents=True, exist_ok=True)
        torch.save({"rep": args.rep, "hidden": args.hidden, "state_dict": best_state, "eps": eps, "scale": s},
                   Path(args.out_dir) / f"{args.rep}_energy{args.tag}.pt")
    pt = predict(te, te_idx)
    pv = predict(va, va_idx)
    out.update({"rep": args.rep, "n_params": n_params, "epochs_run": len(hist), "best_val_rmse_unseen": best,
                "val_rmse_unseen_full": rmse(pv, r["val"][va_idx]),
                "test_rmse_unseen": rmse(pt, r["test"][te_idx]), "test_mae_unseen": float(np.abs(pt - r["test"][te_idx]).mean()),
                "n_test_unseen": int(len(te_idx)), "history": hist})
    # bootstrap over parents for the paired RMSE gap against the block-type ridge
    par = te.parent[te_idx]
    err_m, err_b = pt - r["test"][te_idx], base["test"][te_idx] - r["test"][te_idx]
    ids = np.unique(par)
    mem = {g: np.where(par == g)[0] for g in ids}
    gaps = []
    for _ in range(300):
        pick = rng.choice(ids, size=len(ids), replace=True)
        i = np.concatenate([mem[g] for g in pick])
        gaps.append(np.sqrt((err_m[i] ** 2).mean()) - np.sqrt((err_b[i] ** 2).mean()))
    out["test_rmse_minus_block_ridge"] = {"delta": float(np.sqrt((err_m**2).mean()) - np.sqrt((err_b**2).mean())),
                                          "ci95": [float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))]}
    return out


# --------------------------------------------------------------------------------- dn task
def pair_scalars(eq, en, nn_, kn):
    return np.column_stack([eq - en, eq / 100.0, en / 100.0, nn_, kn]).astype(np.float64)


def run_dn(args, tr: Data, va: Data, te: Data, dev) -> dict:
    rng = np.random.default_rng(args.seed)
    parents = set(tr.parent.tolist())
    nbr_tr = topk_other_parent(tr.E, tr.parent, tr.E, tr.parent, args.k)
    sets = {}
    for name, d in (("val", va), ("test", te)):
        idx = np.where(unseen_mask(d, parents))[0]
        nb = topk_other_parent(d.E[idx], d.parent[idx], tr.E, tr.parent, 1)[:, 0]
        sets[name] = (idx, nb)

    def targets(q: Data, qi, n_i):
        return np.column_stack([q.N[qi] - tr.N[n_i], q.K[qi] - tr.K[n_i]])

    def scal(q: Data, qi, n_i):
        return pair_scalars(q.E[qi], tr.E[n_i], tr.N[n_i], tr.K[n_i])

    # full train pair table for scalar baselines and normalisation
    qi_all = np.repeat(np.arange(len(tr)), args.k)
    ni_all = nbr_tr.reshape(-1)
    sx_all, y_all = scal(tr, qi_all, ni_all), targets(tr, qi_all, ni_all)
    mu, sd = sx_all.mean(0), sx_all.std(0) + 1e-8
    ymu, ysd = y_all.mean(0), y_all.std(0) + 1e-8
    out = {"rep": args.rep, "baselines": {}}

    def metrics(pred, y):
        e = pred - y
        return {"mae_dN": float(np.abs(e[:, 0]).mean()), "rmse_dN": float(np.sqrt((e[:, 0] ** 2).mean())),
                "mae_dK": float(np.abs(e[:, 1]).mean()), "frac_dK_exact": float((np.abs(pred[:, 1] - y[:, 1]) < 0.5).mean()),
                "frac_dN_within2": float((np.abs(e[:, 0]) <= 2).mean())}

    y_te = targets(te, sets["test"][0], sets["test"][1])
    sx_te = scal(te, sets["test"][0], sets["test"][1])
    out["baselines"]["zero"] = metrics(np.zeros_like(y_te), y_te)
    out["baselines"]["mean"] = metrics(np.tile(y_all.mean(0), (len(y_te), 1)), y_te)
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor

        pr = np.column_stack([HistGradientBoostingRegressor(max_iter=200, random_state=0).fit(sx_all, y_all[:, j]).predict(sx_te)
                              for j in range(2)])
        out["baselines"]["scalar_gbm"] = metrics(pr, y_te)
    except Exception as exc:  # sklearn missing
        out["baselines"]["scalar_gbm"] = f"skipped: {exc}"

    use_struct = args.rep != "scalar"
    net = ReprNet(args.rep, args.hidden).to(dev) if use_struct else None
    d_in = (net.out_dim if use_struct else 0) + 5
    head = nn.Sequential(nn.Linear(d_in, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, 2)).to(dev)
    params = list(head.parameters()) + (list(net.parameters()) if use_struct else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    huber = nn.HuberLoss(delta=1.0)
    n_params = sum(p.numel() for p in params)

    def forward(q: Data, qi, ni):
        sx = torch.as_tensor((scal(q, qi, ni) - mu) / sd, dtype=torch.float32, device=dev)
        if use_struct:
            g = net.graph_feats(to_device(collate(tr, ni), dev))
            return head(torch.cat([g, sx], 1))
        return head(sx)

    @torch.no_grad()
    def predict(name: str, d: Data):
        if use_struct:
            net.eval()
        head.eval()
        idx, nb = sets[name]
        outp = []
        for s in range(0, len(idx), 128):
            outp.append(forward(d, idx[s : s + 128], nb[s : s + 128]).cpu().numpy())
        return np.concatenate(outp) * ysd + ymu

    y_va = targets(va, sets["val"][0], sets["val"][1])
    best, best_state, bad, hist = 1e9, None, 0, []
    t0 = time.time()
    qi_train = np.arange(len(tr))
    if args.max_train_frames and len(qi_train) > args.max_train_frames:
        qi_train = rng.choice(qi_train, size=args.max_train_frames, replace=False)
    for ep in range(args.epochs):
        if use_struct:
            net.train()
        head.train()
        tot = n = 0
        for b in batches(qi_train, args.batch, True, rng):
            ni = nbr_tr[b, rng.integers(0, args.k, size=len(b))]
            y = torch.as_tensor((targets(tr, b, ni) - ymu) / ysd, dtype=torch.float32, device=dev)
            loss = huber(forward(tr, b, ni), y)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            tot += float(loss) * len(b)
            n += len(b)
        sched.step()
        pv = predict("val", va)
        v = float(np.abs(pv[:, 0] - y_va[:, 0]).mean() + np.abs(pv[:, 1] - y_va[:, 1]).mean())
        hist.append({"epoch": ep, "train_huber": tot / n, "val_mae_dN_plus_dK": v, "sec": time.time() - t0})
        print(f"[{args.rep}/dn] ep {ep:3d} train {tot / n:.4f}  val MAE(dN)+MAE(dK) {v:.3f}  {time.time() - t0:.0f}s", flush=True)
        if v < best - 1e-4:
            best, best_state, bad = v, ({"head": copy.deepcopy(head.state_dict()), "net": copy.deepcopy(net.state_dict()) if use_struct else None}), 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    head.load_state_dict(best_state["head"])
    if use_struct:
        net.load_state_dict(best_state["net"])
    out["model"] = metrics(predict("test", te), y_te)
    out.update({"n_params": n_params, "epochs_run": len(hist), "n_test_pairs": int(len(y_te)), "history": hist,
                "test_dN_std": float(y_te[:, 0].std())})
    return out


# ------------------------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--rep", required=True, choices=list(REPS) + ["scalar"])
    ap.add_argument("--task", required=True, choices=["energy", "dn"])
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--val-frames", type=int, default=2500)
    ap.add_argument("--k", type=int, default=5, help="train neighbours sampled per query (dn)")
    ap.add_argument("--max-train-frames", type=int, default=0)
    ap.add_argument("--max-frames", type=int, default=0, help="debug: truncate every split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for the output files")
    ap.add_argument("--save-model", action="store_true", help="energy task: save the best encoder checkpoint")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.task == "energy" and args.rep == "scalar":
        raise SystemExit("scalar is a dn-only baseline")
    seed_all(args.seed)
    dev = torch.device(args.device)
    c = Path(args.cache_dir)
    tr, va, te = (Data(c / f"rep_{s}.pt", max_frames=args.max_frames) for s in ("train", "val", "test"))
    print(f"frames train {len(tr)} val {len(va)} test {len(te)}  (CO2 dropped {tr.n_dropped}/{va.n_dropped}/{te.n_dropped})", flush=True)
    fn = run_energy if args.task == "energy" else run_dn
    res = fn(args, tr, va, te, dev)
    res["size_per_crystal"] = size_stats(tr)
    res["args"] = {k: v for k, v in vars(args).items()}
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(args.out_dir) / f"{args.rep}_{args.task}{args.tag}.json"
    path.write_text(json.dumps(res, indent=2, default=float))
    brief = {k: v for k, v in res.items() if k not in ("history", "args", "size_per_crystal")}
    print(json.dumps(brief, indent=2, default=float))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
