#!/usr/bin/env python3
"""Can a retrieved neighbour be turned into the target by editing a few blocks?

Total energy is the property (Ablation 23 showed it is the only ODAC property that is
predictable from the metal / linker blocks). Two checks, unseen-parent queries only:

1. Block-additive energy. ``E ~ sum_node e(node)`` with ``e(node) = eps . atoms(node) + delta(type)``.
   ``eps`` are per-element reference energies, ``delta`` a ridge-shrunk correction per block
   type (kind + formula). RMSE on unseen parents for composition only vs composition + block
   types. This is the accuracy floor of any generator that edits blocks and trusts the
   additive energy.
2. Edit distance. Each crystal is a multiset of block types. For a query and each of its
   k energy-nearest train crystals (other parent) the number of block replacements
   ``max(|A-B|, |B-A|)`` (plus the symmetric difference) turns the neighbour into the query's
   block multiset. Compared with the best block-multiset match among the top-m energy
   neighbours and with a random train crystal.

    python after_break/ablation_23_block_energy/block_edit_feasibility.py \
        --cache-dir after_break/ablation_21_cg_gnn/cache --out after_break/ablation_23_block_energy/block_edit.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import block_energy as be  # noqa: E402


def node_types(t: be.Table) -> list[Counter]:
    return [Counter((int(k), key) for k, key in zip(d["kind"], d["node_key"])) for d in t.d]


def type_matrix(counters: list[Counter], vocab: dict) -> np.ndarray:
    x = np.zeros((len(counters), len(vocab)), dtype=np.float32)
    for i, c in enumerate(counters):
        for k, n in c.items():
            j = vocab.get(k)
            if j is not None:
                x[i, j] = n
    return x


def node_eps(types: list[tuple], eps: np.ndarray) -> np.ndarray:
    out = np.zeros(len(types))
    for i, (_, key) in enumerate(types):
        out[i] = sum(eps[z] * n for z, n in key)
    return out


def ridge_delta(x, y, lam):
    a = x.astype(np.float64)
    return np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ y)


def edit_ops(a: Counter, b: Counter) -> tuple[int, int]:
    only_a = sum((a - b).values())
    only_b = sum((b - a).values())
    return max(only_a, only_b), only_a + only_b  # replacements, add+remove operations


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-molecules", default="CO2")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--top-m", type=int, default=50)
    ap.add_argument("--min-type-count", type=int, default=3)
    ap.add_argument("--max-queries", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    drop = [m for m in args.drop_molecules.split(",") if m]
    cdir = Path(args.cache_dir)
    tabs = {s: be.Table(cdir / f"cg_{s}.pt", drop) for s in ("train", "val", "test")}
    train = tabs["train"]
    evalt = be.concat(tabs["val"], tabs["test"])
    parents = set(train.parent.tolist())
    unseen = np.array([p not in parents for p in evalt.parent])
    rng = np.random.default_rng(args.seed)
    qi_all = np.where(unseen)[0]
    qi = rng.choice(qi_all, size=min(args.max_queries, len(qi_all)), replace=False)

    eps = be.fit_epsilon(train)
    tr_nodes, ev_nodes = node_types(train), node_types(evalt)
    cnt = Counter(k for c in tr_nodes for k in c)
    types = [k for k, n in cnt.items() if n >= args.min_type_count]
    vocab = {k: i for i, k in enumerate(types)}
    xtr, xev = type_matrix(tr_nodes, vocab), type_matrix(ev_nodes, vocab)
    base_tr = train.counts.sum(1) @ eps
    base_ev = evalt.counts.sum(1) @ eps
    # node types below min count keep their composition-only energy (delta = 0)
    res_tr = train.E - base_tr
    out = {"n_queries": int(len(qi)), "n_types": len(types), "energy": {}}
    for lam in (1.0, 10.0, 100.0, 1000.0):
        delta = ridge_delta(xtr, res_tr, lam)
        pred = base_ev + xev @ delta
        e = evalt.E[qi_all] - pred[qi_all]
        out["energy"][f"block_delta_lam{lam:g}"] = {"rmse": float(np.sqrt((e**2).mean())), "mae": float(np.abs(e).mean())}
    e0 = evalt.E[qi_all] - base_ev[qi_all]
    out["energy"]["composition_only"] = {"rmse": float(np.sqrt((e0**2).mean())), "mae": float(np.abs(e0).mean())}
    out["energy"]["energy_std_unseen"] = float(evalt.E[qi_all].std())

    # edit distance: top-k energy neighbours (other parent), oracle among top-m, random
    ops_top1, ops_bestk, ops_bestm, ops_rand, add_rem_top1 = [], [], [], [], []
    nodes_q = []
    for i in qi:
        d = np.abs(evalt.E[i] - train.E)
        d[train.parent == evalt.parent[i]] = np.inf
        order = np.argsort(d)[: args.top_m]
        ops = [edit_ops(ev_nodes[i], tr_nodes[j]) for j in order]
        rep = [o[0] for o in ops]
        ops_top1.append(rep[0])
        add_rem_top1.append(ops[0][1])
        ops_bestk.append(min(rep[: args.k]))
        ops_bestm.append(min(rep))
        j = int(rng.integers(len(train)))
        ops_rand.append(edit_ops(ev_nodes[i], tr_nodes[j])[0])
        nodes_q.append(sum(ev_nodes[i].values()))
    nodes_q = np.array(nodes_q)

    def summ(a):
        a = np.array(a)
        return {"median": float(np.median(a)), "mean": float(a.mean()), "frac_le1": float((a <= 1).mean()),
                "frac_le2": float((a <= 2).mean()), "frac_le3": float((a <= 3).mean()),
                "median_frac_of_query_nodes": float(np.median(a / nodes_q))}

    out["edit_replacements"] = {"top1_energy": summ(ops_top1), f"best_of_top{args.k}_energy": summ(ops_bestk),
                                f"best_of_top{args.top_m}_energy": summ(ops_bestm), "random_train": summ(ops_rand)}
    out["edit_add_remove_top1"] = summ(add_rem_top1)
    out["median_query_nodes"] = float(np.median(nodes_q))
    print(json.dumps(out, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
