#!/usr/bin/env python3
"""Which building block explains a difference in TOTAL energy?

Ablation 7 retrieves, for a query energy, the closest-energy train crystals. Their
structures differ from the true structure although the energy matches. Before we
condition generation on a building block, this script finds out which block
(metal cluster, organic linker, net topology) is responsible for total-energy
differences. It uses only the coarse-grained cache of Ablation 21 (``cg_{split}.pt``:
atom elements, atom->super-node map, node kinds, bonded node graph, cell) and the
total energies. No labels, no adsorption energies, no GPU.

CO2 is removed first: any crystal containing a super-node whose formula is exactly CO2
(``--drop-molecules``, default CO2) is dropped from every split and pool.

Four questions, all on unseen-parent queries (val + test pooled):

1. Pair decomposition. For a query q and its energy-nearest train crystal n,
   ``dE = E_q - E_n`` is split exactly into
   ``eps . (C_metal)_q-n + eps . (C_linker)_q-n + eps . (C_other)_q-n + (r_q - r_n)``
   where ``eps`` are per-element reference energies fitted on train and ``r`` is the
   composition residual (bonding / geometry). Reported as mean |term| (how big each
   block's mismatch is) and as the share ``sum(term*dE)/sum(dE^2)``, which adds to 1.
2. Held-out explanatory power. Ridge (and gradient boosting if sklearn exists) predict
   energy, energy/atom and composition-residual/atom from SIZE plus block feature
   groups. ``unique(g) = R2(all) - R2(all without g)`` with a bootstrap over parents.
3. What differs. Pairs are stratified by which blocks differ (metal set, linker set,
   topology key) with the same decomposition per stratum.
4. Recoverability. Which block descriptors can be read off the energy (and atom
   count) alone, on unseen parents (kNN vs the train-majority / mean baseline)?
   A block only makes a usable conditioning target if it is recoverable here.

    python after_break/ablation_23_block_energy/block_energy.py \
        --cache-dir after_break/ablation_21_cg_gnn/cache \
        --out after_break/ablation_23_block_energy/block_energy.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from after_break.families import parent_id  # noqa: E402

KIND_METAL, KIND_LINKER, KIND_OTHER = 0, 1, 2
# H, He, B, C, N, O, F, Ne, Si, P, S, Cl, Ar, Ge, As, Se, Br, Kr, Te, I, Xe, At, Rn
NONMETAL_Z = frozenset(
    {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 32, 33, 34, 35, 36, 52, 53, 54, 85, 86}
)
MOLECULES = {
    "CO2": ((6, 1), (8, 2)),
    "H2O": ((1, 2), (8, 1)),
    "CH4": ((1, 4), (6, 1)),
    "N2": ((7, 2),),
}
GROUPS = ("METAL", "LINKER", "TOPO", "OTHER")
# (name, group, kind): kind "cont" or "cat"
DESCRIPTORS = [
    ("metal_atom_frac", "METAL", "cont"),
    ("n_metal_nodes", "METAL", "cont"),
    ("mean_metal_atoms", "METAL", "cont"),
    ("primary_metal", "METAL", "cat"),
    ("linker_atom_frac", "LINKER", "cont"),
    ("n_linker_nodes", "LINKER", "cont"),
    ("mean_linker_atoms", "LINKER", "cont"),
    ("linker_hetero_frac", "LINKER", "cont"),
    ("linker_set", "LINKER", "cat"),
    ("mean_degree", "TOPO", "cont"),
    ("density", "TOPO", "cont"),
    ("n_nodes", "TOPO", "cont"),
    ("topology", "TOPO", "cat"),
    ("other_atom_frac", "OTHER", "cont"),
]


# ----------------------------------------------------------------------------- features
def _md5(text: str, n: int = 12) -> str:
    return hashlib.md5(text.encode()).hexdigest()[:n]


def topology_key(kind: np.ndarray, b_src: np.ndarray, b_dst: np.ndarray, iters: int = 3) -> str:
    """Weisfeiler-Lehman hash of the coarse graph (node kind as label)."""
    m = len(kind)
    nbrs: list[list[int]] = [[] for _ in range(m)]
    for a, b in zip(b_src.tolist(), b_dst.tolist()):
        nbrs[a].append(b)
    lab = [str(int(k)) for k in kind]
    for _ in range(iters):
        lab = [_md5(f"{lab[i]}|{sorted(lab[j] for j in nbrs[i])}", 8) for i in range(m)]
    return _md5("".join(sorted(lab)))


def describe(rec: dict, zmax: int = 119) -> dict:
    Z = np.asarray(rec["Z"]).astype(np.int64)
    sbu = np.asarray(rec["sbu"]).astype(np.int64)
    kind = np.asarray(rec["kind"]).astype(np.int64)
    b_src = np.asarray(rec["b_src"]).astype(np.int64)
    b_dst = np.asarray(rec["b_dst"]).astype(np.int64)
    n, m = len(Z), len(kind)
    atom_kind = kind[sbu]
    counts = np.zeros((3, zmax), dtype=np.float64)
    for k in range(3):
        counts[k] = np.bincount(Z[atom_kind == k], minlength=zmax)[:zmax]
    sizes = np.bincount(sbu, minlength=m)
    deg = np.bincount(b_src, minlength=m) if len(b_src) else np.zeros(m, dtype=np.int64)

    node_key = []  # canonical (z, n) tuple per node
    for s in range(m):
        c = Counter(Z[sbu == s].tolist())
        node_key.append(tuple(sorted(c.items())))
    sym = _symbols()
    lk = sorted({"".join(f"{sym[z]}{c}" for z, c in key) for key, kd in zip(node_key, kind) if kd == KIND_LINKER})
    metal_atoms = Z[(atom_kind == KIND_METAL) & ~np.isin(Z, list(NONMETAL_Z))]
    cell = np.asarray(rec["cell"], dtype=np.float64)
    vol = abs(float(np.linalg.det(cell))) or 1.0
    n_met, n_lin, n_oth = (int((kind == k).sum()) for k in range(3))
    lin_atoms = Z[atom_kind == KIND_LINKER]
    mdeg = deg[kind == KIND_METAL]
    ldeg = deg[kind == KIND_LINKER]
    return {
        "n": n,
        "counts": counts,
        "node_key": node_key,
        "kind": kind,
        "metal_key": tuple(sorted(set(metal_atoms.tolist()))),
        "primary_metal": int(Counter(metal_atoms.tolist()).most_common(1)[0][0]) if len(metal_atoms) else 0,
        "linker_set": "|".join(lk[:6]) if lk else "none",
        "topology": topology_key(kind, b_src, b_dst),
        "metal_atom_frac": float(counts[0].sum() / n),
        "linker_atom_frac": float(counts[1].sum() / n),
        "other_atom_frac": float(counts[2].sum() / n),
        "n_metal_nodes": float(n_met),
        "n_linker_nodes": float(n_lin),
        "n_other_nodes": float(n_oth),
        "n_nodes": float(m),
        "n_edges": float(len(b_src)),
        "mean_metal_atoms": float(sizes[kind == KIND_METAL].mean()) if n_met else 0.0,
        "mean_linker_atoms": float(sizes[kind == KIND_LINKER].mean()) if n_lin else 0.0,
        "n_metal_species": float(len(set(metal_atoms.tolist()))),
        "n_linker_types": float(len(lk)),
        "linker_hetero_frac": float(np.mean(~np.isin(lin_atoms, [1, 6]))) if len(lin_atoms) else 0.0,
        "mean_degree": float(deg.mean()) if m else 0.0,
        "max_degree": float(deg.max()) if m else 0.0,
        "std_degree": float(deg.std()) if m else 0.0,
        "deg_metal": float(mdeg.mean()) if len(mdeg) else 0.0,
        "deg_linker": float(ldeg.mean()) if len(ldeg) else 0.0,
        "volume": vol,
        "density": float(n / vol),
    }


_SYM = None


def _symbols():
    global _SYM
    if _SYM is None:
        try:
            from ase.data import chemical_symbols

            _SYM = list(chemical_symbols)
        except Exception:  # ase missing: numbers are good enough for keys
            _SYM = [f"Z{i}" for i in range(120)]
    return _SYM


def has_molecule(d: dict, names: list[str]) -> bool:
    keys = {MOLECULES[n] for n in names}
    return any(k in keys for k in d["node_key"])


# ------------------------------------------------------------------------------- tables
class Table:
    def __init__(self, path: Path, drop_molecules: list[str]):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        desc = [describe(r) for r in blob["records"]]
        keep = np.array([not has_molecule(d, drop_molecules) for d in desc]) if drop_molecules else np.ones(len(desc), bool)
        self.n_total, self.n_dropped = len(desc), int((~keep).sum())
        sel = np.where(keep)[0]
        self.d = [desc[i] for i in sel]
        self.E = np.asarray(blob["energy_total"], dtype=np.float64)[sel]
        self.N = np.asarray([d["n"] for d in self.d], dtype=np.float64)
        self.mof = np.asarray(blob["mof_name"])[sel]
        self.mid = np.asarray(blob["material_id"]).astype(str)[sel]
        self.parent = np.array([parent_id(m) for m in self.mof])
        self.counts = np.stack([d["counts"] for d in self.d])  # (n, 3, Z)
        self.metal_key = [d["metal_key"] for d in self.d]
        self.linker_key = [d["linker_set"] for d in self.d]
        self.topo_key = [d["topology"] for d in self.d]

    def col(self, name: str) -> np.ndarray:
        return np.array([d[name] for d in self.d], dtype=np.float64)

    def __len__(self):
        return len(self.d)


def concat(a: Table, b: Table) -> Table:
    t = Table.__new__(Table)
    t.d = a.d + b.d
    for k in ("E", "N", "mof", "mid", "parent", "counts"):
        setattr(t, k, np.concatenate([getattr(a, k), getattr(b, k)]))
    t.metal_key = a.metal_key + b.metal_key
    t.linker_key = a.linker_key + b.linker_key
    t.topo_key = a.topo_key + b.topo_key
    t.n_total, t.n_dropped = a.n_total + b.n_total, a.n_dropped + b.n_dropped
    return t


# (column list builder, extensive flag) per group; extensive columns divide by N in "frac" mode
def feature_groups(t: Table, elems: dict[int, np.ndarray], frac: bool) -> dict[str, np.ndarray]:
    N = t.N[:, None] if frac else 1.0

    def ext(x):
        return np.asarray(x, dtype=np.float64) / N

    out = {"SIZE": t.N[:, None]}
    out["METAL"] = np.column_stack(
        [ext(t.counts[:, 0][:, elems[0]]), ext(t.col("n_metal_nodes")[:, None]),
         t.col("mean_metal_atoms"), t.col("n_metal_species")]
    )
    out["LINKER"] = np.column_stack(
        [ext(t.counts[:, 1][:, elems[1]]), ext(t.col("n_linker_nodes")[:, None]),
         t.col("mean_linker_atoms"), t.col("linker_hetero_frac"), t.col("n_linker_types")]
    )
    out["TOPO"] = np.column_stack(
        [ext(t.col("n_nodes")[:, None]), ext(t.col("n_edges")[:, None]), t.col("mean_degree"),
         t.col("max_degree"), t.col("std_degree"), t.col("deg_metal"), t.col("deg_linker"),
         ext(t.col("volume")[:, None]), t.col("density")]
    )
    out["OTHER"] = np.column_stack([ext(t.counts[:, 2][:, elems[2]]), ext(t.col("n_other_nodes")[:, None])])
    return out


def used_elements(train: Table) -> dict[int, np.ndarray]:
    return {k: np.where(train.counts[:, k].sum(0) > 0)[0] for k in range(3)}


# ------------------------------------------------------------------------------ models
def ridge_fit_predict(x_tr, y_tr, x_te, lam):
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-8
    a, b = (x_tr - mu) / sd, (x_te - mu) / sd
    ym = y_tr.mean()
    w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y_tr - ym))
    return b @ w + ym


def pick_lambda(x, y, groups, lams=(0.1, 1.0, 10.0, 100.0, 1000.0)):
    ids = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    folds = np.array_split(ids, 5)
    best, best_err = lams[0], np.inf
    for lam in lams:
        pred = np.zeros_like(y)
        for f in folds:
            te = np.isin(groups, f)
            pred[te] = ridge_fit_predict(x[~te], y[~te], x[te], lam)
        err = float(((y - pred) ** 2).mean())
        if err < best_err:
            best, best_err = lam, err
    return best


def gbm_fit_predict(x_tr, y_tr, x_te, seed=0):
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, l2_regularization=1.0, random_state=seed)
    return m.fit(x_tr, y_tr).predict(x_te)


def have_sklearn() -> bool:
    try:
        import sklearn  # noqa: F401

        return True
    except Exception:
        return False


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def boot_ci(groups: np.ndarray, fn, n_boot: int, seed: int = 0):
    """95% CI of fn(row_index) with a bootstrap over groups (parents)."""
    ids = np.unique(groups)
    members = {g: np.where(groups == g)[0] for g in ids}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        vals.append(fn(np.concatenate([members[g] for g in pick])))
    v = np.asarray(vals, dtype=np.float64)
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


# ------------------------------------------------------------------------ 1/3 pair part
def nearest(e_q, par_q, e_tr, par_tr, mode: str, rng, chunk: int = 512) -> np.ndarray:
    """-1 where no valid neighbour. mode: other | same | random-other."""
    out = np.full(len(e_q), -1, dtype=np.int64)
    for s in range(0, len(e_q), chunk):
        sl = slice(s, s + chunk)
        same = par_q[sl, None] == par_tr[None, :]
        if mode == "other":
            d = np.where(same, np.inf, np.abs(e_q[sl, None] - e_tr[None, :]))
        elif mode == "same":
            d = np.where(same, np.abs(e_q[sl, None] - e_tr[None, :]), np.inf)
        else:  # random other-parent crystal
            d = np.where(same, np.inf, rng.random((same.shape[0], same.shape[1])))
        j = d.argmin(1)
        ok = np.isfinite(d[np.arange(len(j)), j])
        out[sl] = np.where(ok, j, -1)
    return out


def fit_epsilon(train: Table) -> np.ndarray:
    c = train.counts.sum(1)  # (n, Z)
    cols = np.where(c.sum(0) > 0)[0]
    eps = np.zeros(c.shape[1])
    sol, *_ = np.linalg.lstsq(c[:, cols], train.E, rcond=None)
    eps[cols] = sol
    return eps


def pair_terms(q: Table, tr: Table, j: np.ndarray, eps: np.ndarray, qi: np.ndarray) -> dict:
    cq, cn = q.counts[qi], tr.counts[j]
    dE = q.E[qi] - tr.E[j]
    dM = (cq[:, 0] - cn[:, 0]) @ eps
    dL = (cq[:, 1] - cn[:, 1]) @ eps
    dO = (cq[:, 2] - cn[:, 2]) @ eps
    rq = q.E[qi] - cq.sum(1) @ eps
    rn = tr.E[j] - cn.sum(1) @ eps
    dR = rq - rn
    return {"dE": dE, "metal": dM, "linker": dL, "other": dO, "residual": dR}


def summarize_terms(t: dict, sel: np.ndarray | None = None) -> dict:
    if sel is not None:
        t = {k: v[sel] for k, v in t.items()}
    den = float((t["dE"] ** 2).sum()) or float("nan")
    out = {"n_pairs": int(len(t["dE"])), "median_abs_dE": float(np.median(np.abs(t["dE"]))) if len(t["dE"]) else float("nan")}
    for k in ("metal", "linker", "other", "residual"):
        out[f"mean_abs_{k}"] = float(np.abs(t[k]).mean()) if len(t[k]) else float("nan")
        out[f"share_{k}"] = float((t[k] * t["dE"]).sum() / den)
    return out


def pair_analysis(q: Table, tr: Table, eps: np.ndarray, unseen: np.ndarray, seed: int,
                  seen: np.ndarray | None = None) -> dict:
    rng = np.random.default_rng(seed)
    res = {}
    spec = [("retrieval_other_parent", "other", unseen), ("random_other_parent", "random", unseen)]
    if seen is not None:
        spec.append(("same_parent_nearest", "same", seen))
    strata_out = {}
    for name, mode, qmask in spec:
        qi = np.where(qmask)[0]
        if len(qi) == 0:
            continue
        j = nearest(q.E[qi], q.parent[qi], tr.E, tr.parent, mode, rng)
        ok = j >= 0
        qi, j = qi[ok], j[ok]
        t = pair_terms(q, tr, j, eps, qi)
        res[name] = summarize_terms(t)
        dm = np.array([q.metal_key[a] != tr.metal_key[b] for a, b in zip(qi, j)])
        dl = np.array([q.linker_key[a] != tr.linker_key[b] for a, b in zip(qi, j)])
        dt = np.array([q.topo_key[a] != tr.topo_key[b] for a, b in zip(qi, j)])
        res[name]["frac_differ"] = {"metal": float(dm.mean()), "linker": float(dl.mean()), "topology": float(dt.mean()),
                                    "N": float((q.N[qi] != tr.N[j]).mean())}
        if name == "retrieval_other_parent":
            for combo in sorted({(a, b, c) for a, b, c in zip(dm, dl, dt)}):
                sel = (dm == combo[0]) & (dl == combo[1]) & (dt == combo[2])
                label = "+".join(n for n, f in zip(("metal", "linker", "topo"), combo) if f) or "none"
                strata_out[f"differ:{label}"] = summarize_terms(t, sel)
    return {"pair_types": res, "strata_retrieval": strata_out}


# ------------------------------------------------------------------------ 2 explanatory
TARGETS = ("E", "epa", "res_pa")


def target_vectors(t: Table, eps: np.ndarray) -> dict[str, np.ndarray]:
    res = t.E - t.counts.sum(1) @ eps
    return {"E": t.E, "epa": t.E / t.N, "res_pa": res / t.N}


def explanatory(train: Table, evalt: Table, eps: np.ndarray, unseen: np.ndarray, models: list[str],
                n_boot: int, max_train: int, seed: int) -> dict:
    elems = used_elements(train)
    ytr, yev = target_vectors(train, eps), target_vectors(evalt, eps)
    rng = np.random.default_rng(seed)
    sub = np.arange(len(train))
    if len(sub) > max_train:
        sub = rng.choice(sub, size=max_train, replace=False)
    ev = np.where(unseen)[0]
    out: dict = {}
    for target in TARGETS:
        frac = target != "E"
        ftr = feature_groups(train, elems, frac)
        fev = feature_groups(evalt, elems, frac)
        sets = {"SIZE": ["SIZE"], "ALL": ["SIZE", *GROUPS]}
        for g in GROUPS:
            sets[f"SIZE+{g}"] = ["SIZE", g]
            sets[f"ALL-{g}"] = ["SIZE", *[x for x in GROUPS if x != g]]
        preds: dict[tuple, np.ndarray] = {}
        for model in models:
            for sname, parts in sets.items():
                xtr = np.column_stack([ftr[p] for p in parts])
                xev = np.column_stack([fev[p] for p in parts])
                if model == "ridge":
                    lam = pick_lambda(xtr[sub], ytr[target][sub], train.parent[sub])
                    p = ridge_fit_predict(xtr[sub], ytr[target][sub], xev, lam)
                else:
                    p = gbm_fit_predict(xtr[sub], ytr[target][sub], xev, seed)
                preds[(model, sname)] = p
        for model in models:
            y = yev[target][ev]
            grp = evalt.parent[ev]
            rows = {s: r2(y, preds[(model, s)][ev]) for s in sets}
            entry = {"r2": rows, "unique": {}, "only": {}}
            for g in GROUPS:
                f = lambda i, g=g: r2(y[i], preds[(model, "ALL")][ev][i]) - r2(y[i], preds[(model, f"ALL-{g}")][ev][i])
                entry["unique"][g] = {"delta": rows["ALL"] - rows[f"ALL-{g}"], "ci95": boot_ci(grp, f, n_boot, seed)}
                fo = lambda i, g=g: r2(y[i], preds[(model, f"SIZE+{g}")][ev][i]) - r2(y[i], preds[(model, "SIZE")][ev][i])
                entry["only"][g] = {"delta": rows[f"SIZE+{g}"] - rows["SIZE"], "ci95": boot_ci(grp, fo, n_boot, seed)}
            out[f"{target}/{model}"] = entry
    return out


# ------------------------------------------------------------------------ 4 recoverability
def knn_predict(x_tr, y_tr, x_q, k: int = 25, chunk: int = 256, classify: bool = False):
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-8
    a, b = (x_tr - mu) / sd, (x_q - mu) / sd
    out = []
    k = min(k, len(a))
    for s in range(0, len(b), chunk):
        d = ((b[s : s + chunk, None, :] - a[None, :, :]) ** 2).sum(-1)
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        if classify:
            out.append(np.array([Counter(y_tr[i].tolist()).most_common(1)[0][0] for i in idx]))
        else:
            out.append(y_tr[idx].mean(1))
    return np.concatenate(out)


def recoverability(train: Table, evalt: Table, unseen: np.ndarray, n_boot: int, top_k: int = 15,
                   min_count: int = 10) -> dict:
    ev = np.where(unseen)[0]
    grp = evalt.parent[ev]
    inputs = {"E": lambda t: t.E[:, None], "E+N": lambda t: np.column_stack([t.E, t.N])}
    out: dict = {}
    for name, group, kind in DESCRIPTORS:
        row: dict = {"block": group, "type": kind}
        if kind == "cont":
            ytr, yev = train.col(name), evalt.col(name)[ev]
            for iname, fx in inputs.items():
                p = knn_predict(fx(train), ytr, fx(evalt)[ev])
                f = lambda i, p=p: r2(yev[i], p[i])
                row[iname] = {"r2": r2(yev, p), "ci95": boot_ci(grp, f, n_boot)}
        else:
            # only the common classes are scored (rare keys are unique per crystal and would
            # make "other" the majority); coverage = share of eval rows in a scored class
            tr_vals = [d[name] for d in train.d]
            ev_vals = [evalt.d[i][name] for i in ev]
            keep = [c for c, n in Counter(tr_vals).most_common(top_k) if n >= min_count]
            code = {c: i for i, c in enumerate(keep)}
            row["n_classes_train"] = len(set(tr_vals))
            row["n_classes_scored"] = len(keep)
            tr_m = np.array([v in code for v in tr_vals])
            ev_m = np.array([v in code for v in ev_vals])
            row["coverage"] = float(ev_m.mean())
            if len(keep) < 2 or ev_m.sum() < 10:
                out[name] = row
                continue
            ytr = np.array([code[v] for v, k in zip(tr_vals, tr_m) if k])
            yev_all = np.array([code.get(v, -1) for v in ev_vals])
            sel = np.where(ev_m)[0]
            yev, grp_c = yev_all[sel], grp[sel]
            maj = int(Counter(ytr.tolist()).most_common(1)[0][0])
            acc_maj = float((yev == maj).mean())
            row["majority_acc"] = acc_maj
            idx_ev = ev[sel]
            for iname, fx in inputs.items():
                p = knn_predict(fx(train)[tr_m], ytr, fx(evalt)[idx_ev], classify=True)
                f = lambda i, p=p: float((yev[i] == p[i]).mean() - (yev[i] == maj).mean())
                row[iname] = {"acc": float((yev == p).mean()), "gain_over_majority": float((yev == p).mean() - acc_maj),
                              "ci95": boot_ci(grp_c, f, n_boot)}
        out[name] = row
    return out


# ----------------------------------------------------------------------------- report
def report_subset(name: str, sub: dict) -> None:
    f = lambda x: f"{x:+.3f}"
    print(f"\n################ eval subset: {name}  ({sub['n_eval']} frames) ################")
    print("\n== 1. pair decomposition: dE = metal + linker + other + residual (eV) ==")
    print("(at matched energy dE is tiny, so 'share' is ill-conditioned there: read mean|term|;"
          " 'random_other_parent' shows the unconditioned scale)")
    print(f"{'pairs':26s} {'n':>6s} {'med|dE|':>8s} | mean|term|: {'metal':>7s} {'linker':>7s} {'other':>7s} {'resid':>7s} | share: {'metal':>6s} {'linker':>6s} {'other':>6s} {'resid':>6s}")
    for pname, v in sub["pairs"]["pair_types"].items():
        print(f"{pname:26s} {v['n_pairs']:6d} {v['median_abs_dE']:8.3f} |             {v['mean_abs_metal']:7.2f} {v['mean_abs_linker']:7.2f} {v['mean_abs_other']:7.2f} {v['mean_abs_residual']:7.2f} |        {v['share_metal']:6.2f} {v['share_linker']:6.2f} {v['share_other']:6.2f} {v['share_residual']:6.2f}")
        fd = v["frac_differ"]
        print(f"{'':26s} differ: metal {fd['metal']:.2f}  linker {fd['linker']:.2f}  topology {fd['topology']:.2f}  N {fd['N']:.2f}")
    print("\n== 3. retrieval pairs by which block differs ==")
    for sname, v in sorted(sub["pairs"]["strata_retrieval"].items(), key=lambda kv: -kv[1]["n_pairs"]):
        print(f"{sname:26s} {v['n_pairs']:6d} {v['median_abs_dE']:8.3f} |             {v['mean_abs_metal']:7.2f} {v['mean_abs_linker']:7.2f} {v['mean_abs_other']:7.2f} {v['mean_abs_residual']:7.2f} |        {v['share_metal']:6.2f} {v['share_linker']:6.2f} {v['share_other']:6.2f} {v['share_residual']:6.2f}")
    print("\n== 2. held-out explanatory power (R2; unique = R2(all) - R2(all w/o block)) ==")
    for key, e in sub["explanatory"].items():
        print(f"[{key}] R2 size-only {e['r2']['SIZE']:.3f}  all {e['r2']['ALL']:.3f}")
        for g in GROUPS:
            u, o = e["unique"][g], e["only"][g]
            print(f"   {g:7s} unique {f(u['delta'])} [{f(u['ci95'][0])},{f(u['ci95'][1])}]   alone-over-size {f(o['delta'])} [{f(o['ci95'][0])},{f(o['ci95'][1])}]")
    print("\n== 4. recoverability from energy (kNN) ==")
    for dname, v in sub["recoverability"].items():
        if v["type"] == "cont":
            a, b = v["E"], v["E+N"]
            print(f"{v['block']:7s} {dname:20s} R2  E {f(a['r2'])} [{f(a['ci95'][0])},{f(a['ci95'][1])}]   E+N {f(b['r2'])} [{f(b['ci95'][0])},{f(b['ci95'][1])}]")
        elif "E" not in v:
            print(f"{v['block']:7s} {dname:20s} not scored: {v['n_classes_scored']} common classes of {v['n_classes_train']} (coverage {v['coverage']:.2f})")
        else:
            a, b = v["E"], v["E+N"]
            print(f"{v['block']:7s} {dname:20s} acc E {a['acc']:.3f}  E+N {b['acc']:.3f}  majority {v['majority_acc']:.3f}  gain(E+N) {f(b['gain_over_majority'])} [{f(b['ci95'][0])},{f(b['ci95'][1])}]  common classes {v['n_classes_scored']}/{v['n_classes_train']}, coverage {v['coverage']:.2f}")
    print("\n== leaders (read with the tables above) ==")
    for k, v in sub["leaders"].items():
        print(f"  {k}: {v}")


def report(res: dict) -> None:
    print("\n== data ==")
    for s, v in res["counts"].items():
        print(f"{s:6s} crystals {v['kept']:6d} kept / {v['total']:6d}  (CO2 crystals dropped: {v['dropped']})")
    print(f"eps fit: composition explains R2 = {res['composition_r2_train']:.4f} of train total energy")
    print(f"eval frames: unseen parent {res['n_unseen_parent']}, of which structure-novel "
          f"(metal set + linker set + topology key all absent from train) {res['n_novel_structure']}")
    for name, sub in res["subsets"].items():
        report_subset(name, sub)


def leaders(sub: dict) -> dict:
    p = sub["pairs"]["pair_types"].get("retrieval_other_parent")
    out = {}
    if p:
        mags = {k: p[f"mean_abs_{k}"] for k in ("metal", "linker", "other", "residual")}
        out["largest mean |block mismatch| at matched energy"] = max(mags, key=mags.get)
    pref = "gbm" if any(k.endswith("/gbm") for k in sub["explanatory"]) else "ridge"
    for target in ("epa", "res_pa"):
        e = sub["explanatory"].get(f"{target}/{pref}")
        if e:
            u = {g: e["unique"][g]["delta"] for g in GROUPS}
            best = max(u, key=u.get)
            sig = e["unique"][best]["ci95"][0] > 0
            out[f"largest unique held-out R2 for {target} ({pref})"] = f"{best} (CI above 0: {sig})"
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True, help="dir with cg_{train,val,test}.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-molecules", default="CO2", help="comma list of MOLECULES keys, '' keeps everything")
    ap.add_argument("--models", default="ridge,gbm")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--max-train", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    drop = [m for m in args.drop_molecules.split(",") if m]
    models = [m for m in args.models.split(",") if m]
    if "gbm" in models and not have_sklearn():
        print("sklearn missing: gradient boosting skipped", flush=True)
        models.remove("gbm")
    cdir = Path(args.cache_dir)
    tabs = {s: Table(cdir / f"cg_{s}.pt", drop) for s in ("train", "val", "test")}
    train = tabs["train"]
    evalt = concat(tabs["val"], tabs["test"])
    train_parents = set(train.parent.tolist())
    unseen = np.array([p not in train_parents for p in evalt.parent])
    train_triples = set(zip(train.metal_key, train.linker_key, train.topo_key))
    novel = np.array([(m, l, t) not in train_triples
                      for m, l, t in zip(evalt.metal_key, evalt.linker_key, evalt.topo_key)])
    subsets = {"unseen_parent": (unseen, ~unseen), "novel_structure": (unseen & novel, None)}
    print(f"train {len(train)}  eval {len(evalt)}  unseen-parent {int(unseen.sum())}  "
          f"structure-novel {int((unseen & novel).sum())}", flush=True)
    if unseen.sum() < 10:
        raise SystemExit("too few unseen-parent eval frames")

    eps = fit_epsilon(train)
    res = {
        "args": vars(args),
        "counts": {s: {"total": t.n_total, "kept": len(t), "dropped": t.n_dropped} for s, t in tabs.items()},
        "composition_r2_train": r2(train.E, train.counts.sum(1) @ eps),
        "n_unseen_parent": int(unseen.sum()),
        "n_novel_structure": int((unseen & novel).sum()),
        "subsets": {},
    }
    for name, (mask, seen) in subsets.items():
        if mask.sum() < 30:
            print(f"subset {name}: only {int(mask.sum())} frames, skipped", flush=True)
            continue
        sub = {"n_eval": int(mask.sum())}
        sub["pairs"] = pair_analysis(evalt, train, eps, mask, args.seed, seen)
        sub["explanatory"] = explanatory(train, evalt, eps, mask, models, args.n_boot, args.max_train, args.seed)
        sub["recoverability"] = recoverability(train, evalt, mask, args.n_boot)
        sub["leaders"] = leaders(sub)
        res["subsets"][name] = sub
    report(res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
