#!/usr/bin/env python3
"""Which ODAC property depends on the metal cluster or on the linker?

Candidates (all per MOF): energy per atom (every crystal; ODAC's
``formation_energy_per_atom`` column is identical to it) plus the Ablation-20 host labels: CO2 / H2O uptake and CO2 / H2O adsorption energies.
Two tests per property, no GPU:

A. Predictive dependence on unseen parents. Ridge and gradient boosting predict the
   MOF-level property from SIZE plus block feature groups (METAL, LINKER, TOPO, OTHER);
   ``unique(g) = R2(all) - R2(all without g)``, bootstrap over parents.
B. Block swap. Pairs of MOFs from different parents are compared by
   ``msd = E[(y_a - y_b)^2] / (2 var(y))`` (0 = same property, 1 = as different as a random pair):
   same linker set but different metal, same metal but different linker set, same metal and
   linker (topology / defects only), and random. A property is a good block-editing target
   when the "same linker, other metal" (or reverse) pairs are far apart while the pair type
   that is kept fixed stays close.

    python after_break/ablation_23_block_energy/property_blocks.py \
        --cache-dir after_break/ablation_21_cg_gnn/cache \
        --labels after_break/ablation_20_property_flow/labels/mof_labels.csv \
        --out after_break/ablation_23_block_energy/property_blocks.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import block_energy as be  # noqa: E402

LABELS = ["co2_up_20k", "co2_up_mean", "h2o_up_mean", "eads_co2_min", "eads_co2_mean", "eads_h2o_min", "eads_h2o_mean"]
LOG = {"co2_up_20k", "co2_up_mean", "h2o_up_mean"}
SETS = ["SIZE", "ALL"] + [f"SIZE+{g}" for g in be.GROUPS] + [f"ALL-{g}" for g in be.GROUPS]


def mof_table(tabs: dict[str, be.Table], elems) -> dict:
    """One row per MOF: mean block features over its frames, keys from the first frame."""
    rows = {k: [] for k in ("mof", "parent", "split", "metal", "linker", "N", "epa")}
    feats = {g: [] for g in ("SIZE", *be.GROUPS)}
    for split, t in tabs.items():
        fg = be.feature_groups(t, elems, True)
        mofs, first, inv = np.unique(t.mof, return_index=True, return_inverse=True)
        cnt = np.bincount(inv)
        for g in feats:
            x = fg[g]
            m = np.zeros((len(mofs), x.shape[1]))
            np.add.at(m, inv, x)
            feats[g].append(m / cnt[:, None])
        s = np.zeros(len(mofs))
        np.add.at(s, inv, t.E / t.N)
        rows["epa"].extend((s / cnt).tolist())
        rows["mof"].extend(mofs.tolist())
        rows["parent"].extend(t.parent[first].tolist())
        rows["split"].extend([split] * len(mofs))
        rows["metal"].extend([t.d[i]["primary_metal"] for i in first])
        rows["linker"].extend([t.d[i]["linker_set"] for i in first])
        rows["N"].extend(t.N[first].tolist())
    df = pd.DataFrame(rows)
    return {"df": df, "feats": {g: np.vstack(v) for g, v in feats.items()}}


def swap_analysis(df: pd.DataFrame, y: np.ndarray, rng, n_pairs: int = 200000) -> dict:
    ok = ~np.isnan(y)
    idx = np.where(ok)[0]
    var = float(np.var(y[idx])) or float("nan")
    metal, linker, parent = df["metal"].to_numpy(), df["linker"].to_numpy(), df["parent"].to_numpy()
    a = rng.choice(idx, size=n_pairs)
    b = rng.choice(idx, size=n_pairs)
    # also draw pairs inside linker / metal groups so the rarer pair types get coverage
    groups = {"linker": linker, "metal": metal}
    extra_a, extra_b = [], []
    for key in groups.values():
        by: dict = {}
        for i in idx:
            by.setdefault(key[i], []).append(i)
        multi = [v for v in by.values() if len(v) > 1]
        if multi:
            for _ in range(n_pairs):
                v = multi[rng.integers(len(multi))]
                i, j = rng.choice(v, size=2, replace=False)
                extra_a.append(i)
                extra_b.append(j)
    a = np.concatenate([a, np.array(extra_a, dtype=int)])
    b = np.concatenate([b, np.array(extra_b, dtype=int)])
    keep = parent[a] != parent[b]
    a, b = a[keep], b[keep]
    sm, sl = metal[a] == metal[b], linker[a] == linker[b]
    d2 = (y[a] - y[b]) ** 2 / (2 * var)
    out = {}
    for name, sel in (("same_linker_other_metal", sl & ~sm), ("same_metal_other_linker", sm & ~sl),
                      ("same_metal_same_linker", sm & sl), ("other_metal_other_linker", ~sm & ~sl)):
        out[name] = {"n_pairs": int(sel.sum()), "msd": float(d2[sel].mean()) if sel.sum() else float("nan"),
                     "n_mofs": int(len(set(a[sel].tolist()) | set(b[sel].tolist())))}
    return out


def predictive(df: pd.DataFrame, feats: dict, y: np.ndarray, models: list[str], n_boot: int, seed: int) -> dict:
    train_parents = set(df.loc[df["split"] == "train", "parent"])
    tr = np.where((df["split"] == "train").to_numpy() & ~np.isnan(y))[0]
    ev_all = np.where(df["split"].isin(["val", "test"]).to_numpy() & ~np.isnan(y))[0]
    unseen = np.array([df["parent"].iloc[i] not in train_parents for i in ev_all])
    ev = ev_all[unseen] if unseen.sum() >= 30 else ev_all
    note = "unseen parents" if unseen.sum() >= 30 else "all val+test (too few unseen parents)"
    if len(tr) < 80 or len(ev) < 20:
        return {"skipped": f"too few labelled MOFs (train {len(tr)}, eval {len(ev)})"}
    x = {s: np.column_stack([feats[p] for p in (["SIZE", *be.GROUPS] if s == "ALL" else
                                                 ["SIZE"] if s == "SIZE" else
                                                 ["SIZE", s.split("+")[1]] if s.startswith("SIZE+") else
                                                 ["SIZE", *[g for g in be.GROUPS if g != s.split("-")[1]]])]) for s in SETS}
    out = {"n_train": int(len(tr)), "n_eval": int(len(ev)), "eval_set": note, "models": {}}
    grp = df["parent"].to_numpy()[ev]
    for model in models:
        pred = {}
        for s in SETS:
            if model == "ridge":
                lam = be.pick_lambda(x[s][tr], y[tr], df["parent"].to_numpy()[tr], lams=(1.0, 10.0, 100.0, 1000.0, 1e4))
                pred[s] = be.ridge_fit_predict(x[s][tr], y[tr], x[s][ev], lam)
            else:
                pred[s] = be.gbm_fit_predict(x[s][tr], y[tr], x[s][ev], seed)
        yev = y[ev]
        r = {s: be.r2(yev, pred[s]) for s in SETS}
        uniq = {}
        for g in be.GROUPS:
            f = lambda i, g=g: be.r2(yev[i], pred["ALL"][i]) - be.r2(yev[i], pred[f"ALL-{g}"][i])
            uniq[g] = {"delta": r["ALL"] - r[f"ALL-{g}"], "ci95": be.boot_ci(grp, f, n_boot, seed)}
        only = {}
        for g in be.GROUPS:
            f = lambda i, g=g: be.r2(yev[i], pred[f"SIZE+{g}"][i]) - be.r2(yev[i], pred["SIZE"][i])
            only[g] = {"delta": r[f"SIZE+{g}"] - r["SIZE"], "ci95": be.boot_ci(grp, f, n_boot, seed)}
        out["models"][model] = {"r2": r, "unique": uniq, "only": only}
    return out


def report(res: dict) -> None:
    f = lambda x: f"{x:+.3f}"
    for prop, v in res["properties"].items():
        print(f"\n=== {prop} ===")
        p = v["predictive"]
        if "skipped" in p:
            print("predictive: skipped,", p["skipped"])
        else:
            print(f"labelled MOFs: train {p['n_train']}, eval {p['n_eval']} ({p['eval_set']})")
            for model, m in p["models"].items():
                print(f"[{model}] R2 size-only {m['r2']['SIZE']:+.3f}  all {m['r2']['ALL']:+.3f}")
                for g in be.GROUPS:
                    u, o = m["unique"][g], m["only"][g]
                    print(f"   {g:7s} unique {f(u['delta'])} [{f(u['ci95'][0])},{f(u['ci95'][1])}]   alone-over-size {f(o['delta'])} [{f(o['ci95'][0])},{f(o['ci95'][1])}]")
        print("block swap (different parents; msd 0 = same property, 1 = random pair):")
        for k, s in v["swap"].items():
            print(f"   {k:26s} msd {s['msd']:.3f}   pairs {s['n_pairs']:7d}  MOFs {s['n_mofs']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-molecules", default="CO2")
    ap.add_argument("--models", default="ridge,gbm")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    drop = [m for m in args.drop_molecules.split(",") if m]
    models = [m for m in args.models.split(",") if m]
    if "gbm" in models and not be.have_sklearn():
        models.remove("gbm")
    cdir = Path(args.cache_dir)
    tabs = {s: be.Table(cdir / f"cg_{s}.pt", drop) for s in ("train", "val", "test")}
    elems = be.used_elements(tabs["train"])
    mt = mof_table(tabs, elems)
    df, feats = mt["df"], mt["feats"]
    lab = pd.read_csv(args.labels).drop_duplicates("mof_name").set_index("mof_name")
    props = {"energy_per_atom": df["epa"].to_numpy()}
    for name in LABELS:
        v = lab[name].reindex(df["mof"]).to_numpy(dtype=np.float64)
        props[name] = np.log1p(np.clip(v, 0, None)) if name in LOG else v
    print(f"MOFs: {len(df)} (train {int((df.split == 'train').sum())})", flush=True)
    rng = np.random.default_rng(args.seed)
    res = {"args": vars(args), "n_mofs": int(len(df)), "properties": {}}
    for name, y in props.items():
        print(f"... {name} (labelled {int((~np.isnan(y)).sum())})", flush=True)
        res["properties"][name] = {
            "n_labelled": int((~np.isnan(y)).sum()),
            "predictive": predictive(df, feats, y, models, args.n_boot, args.seed),
            "swap": swap_analysis(df, y, rng),
        }
    report(res)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2, default=float))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
