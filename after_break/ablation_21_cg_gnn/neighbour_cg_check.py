#!/usr/bin/env python3
"""Does the retrieved neighbour's CG embedding say anything about the query beyond the neighbour's composition?

This is the check that decides whether Ablation 21 can be used as flow conditioning
(``ablation_21_cg_gnn/README.md``, option 2). Generation only knows the query's total
energy, so the only structural information available is the retrieved neighbour. For every
query frame (val / test, and train for fitting):

    neighbour = the train frame with the closest total energy whose parent MOF differs from
                the query's parent (so the neighbour never comes from the query's family;
                the same rule holds for train queries, so train and test are alike)

Feature sets, all built from quantities available at generation time:

    energy      query total energy, neighbour energy per atom
    base        energy + neighbour atom count + neighbour composition
    base+cg     base + neighbour CG embedding
    base+uma    base + neighbour mean-pooled UMA embedding (only with --uma-dir)

Targets: the query MOF's host labels (adsorbate energies, uptakes) and the query frame's
energy per atom. Ridge fitted on train queries (lambda by parent-grouped CV), evaluated on
val and test. Gains are R2 differences against ``base`` with a bootstrap over MOFs (frames
of one MOF are not independent). The decision rule is printed at the end:

    the CG embedding helps as conditioning only if base+cg beats base on the unseen-parent
    test queries with a 95% interval above 0 for the adsorbate-energy labels.

    python after_break/ablation_21_cg_gnn/neighbour_cg_check.py \
        --cache-dir <dir with cg_{train,val,test}.pt> --labels mof_labels.csv \
        --emb-dir <run dir with cg_embeddings_{split}.pt> [--uma-dir <uma embeddings>] \
        --out neighbour_cg_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from train_cg_encoder import (  # noqa: E402
    LABELS,
    Split,
    composition_matrix,
    load_labels,
    load_uma_mean,
    pick_lambda,
    r2,
    ridge,
)

ADSORBATE = {"eads_co2_min", "eads_co2_mean", "eads_h2o_min", "eads_h2o_mean"}


def nearest_other_parent(e_q: np.ndarray, par_q: np.ndarray, e_tr: np.ndarray, par_tr: np.ndarray,
                         chunk: int = 512) -> np.ndarray:
    """Index of the closest-energy train frame whose parent differs from the query's."""
    out = np.empty(len(e_q), dtype=np.int64)
    for s in range(0, len(e_q), chunk):
        d = np.abs(e_q[s : s + chunk, None] - e_tr[None, :])
        d[par_q[s : s + chunk, None] == par_tr[None, :]] = np.inf
        out[s : s + chunk] = d.argmin(1)
    return out


def boot_delta(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, groups: np.ndarray,
               n_boot: int = 1000, seed: int = 0) -> dict:
    """R2(a) - R2(b) on the same rows, bootstrap over MOF groups."""
    ids = np.unique(groups)
    rng = np.random.default_rng(seed)
    point = r2(y, p_a) - r2(y, p_b)
    members = {g: np.where(groups == g)[0] for g in ids}
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([members[g] for g in pick])
        diffs.append(r2(y[idx], p_a[idx]) - r2(y[idx], p_b[idx]))
    diffs = np.asarray(diffs)
    return {"delta": float(point), "ci95": [float(np.nanpercentile(diffs, 2.5)),
                                             float(np.nanpercentile(diffs, 97.5))]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--emb-dir", required=True, help="dir with cg_embeddings_{split}.pt")
    ap.add_argument("--uma-dir", default="")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = load_labels(Path(args.labels))
    splits = {s: Split(Path(args.cache_dir) / f"cg_{s}.pt", labels) for s in ("train", "val", "test")}
    tr = splits["train"]
    emb = {}
    for s, sp in splits.items():
        blob = torch.load(Path(args.emb_dir) / f"cg_embeddings_{s}.pt", map_location="cpu", weights_only=False)
        e = blob["emb"].numpy()
        assert len(e) == len(sp), f"{s}: {len(e)} embeddings vs {len(sp)} frames"
        emb[s] = e

    # composition of the neighbour (a train frame), so only train rows are needed
    comp_tr, _ = composition_matrix(tr.formula)
    uma = None
    if args.uma_dir:
        u = {s: load_uma_mean(Path(args.uma_dir) / f"{s}_uma_l012.pt", splits[s].mid) for s in splits}
        if all(v is not None for v in u.values()):
            uma = u
        else:
            print("UMA arm skipped (missing files)", flush=True)

    # neighbours and features, per query split
    feats: dict[str, dict[str, np.ndarray]] = {}
    qinfo: dict[str, dict] = {}
    for s, sp in splits.items():
        nb = nearest_other_parent(sp.energy, sp.parent, tr.energy, tr.parent)
        nb_epa = tr.epa[nb]
        base = np.column_stack([
            sp.energy,
            nb_epa,
            np.log(np.maximum(tr.natoms[nb], 1)),
            comp_tr[nb],
        ])
        energy = np.column_stack([sp.energy, nb_epa])
        f = {"energy": energy, "base": base, "base+cg": np.column_stack([base, emb["train"][nb]])}
        if uma is not None:
            f["base+uma"] = np.column_stack([base, uma["train"][nb]])
        feats[s] = f
        qinfo[s] = {
            "groups": sp.frame_mof,
            "parent_seen": np.isin(sp.parent, np.unique(tr.parent)),
        }
        print(f"{s}: {len(sp)} queries, neighbour energy gap median "
              f"{np.median(np.abs(sp.energy - tr.energy[nb])):.3f}", flush=True)

    # targets: MOF host labels (via the query's MOF) and the query frame's energy per atom
    targets = {}
    for c, name in enumerate(LABELS):
        targets[name] = {s: splits[s].y_mof[splits[s].frame_mof, c] for s in splits}
    targets["epa"] = {s: splits[s].epa for s in splits}

    arms = list(feats["train"].keys())
    result: dict = {"args": vars(args), "arms": arms, "targets": {}}
    for name, ys in targets.items():
        ok_tr = ~np.isnan(ys["train"])
        if ok_tr.sum() < 100:
            continue
        y_tr = ys["train"][ok_tr]
        row: dict = {}
        preds = {}
        for arm in arms:
            x_tr = feats["train"][arm][ok_tr]
            lam = pick_lambda(x_tr, y_tr, tr.parent[ok_tr])
            row[arm] = {}
            preds[arm] = {}
            for s in ("val", "test"):
                ok = ~np.isnan(ys[s])
                p = ridge(x_tr, y_tr, feats[s][arm], lam)
                preds[arm][s] = p
                unseen = ok & ~qinfo[s]["parent_seen"]
                row[arm][s] = {
                    "n": int(ok.sum()),
                    "r2": r2(ys[s][ok], p[ok]),
                    "n_unseen": int(unseen.sum()),
                    "r2_unseen": r2(ys[s][unseen], p[unseen]) if unseen.sum() >= 10 else float("nan"),
                    "lambda": lam,
                }
        for arm in arms:
            if arm in ("energy", "base"):
                continue
            ref = "base"
            for s in ("val", "test"):
                ok = (~np.isnan(ys[s])) & (~qinfo[s]["parent_seen"])
                if ok.sum() < 10:
                    continue
                row.setdefault("vs_base_unseen", {}).setdefault(arm, {})[s] = boot_delta(
                    ys[s][ok], preds[arm][s][ok], preds[ref][s][ok], qinfo[s]["groups"][ok]
                )
        result["targets"][name] = row

    Path(args.out).write_text(json.dumps(result, indent=2, default=float))

    # printed summary: test, unseen parents
    print("\n=== test, unseen-parent queries: R2 and gain over base (bootstrap over MOFs) ===")
    print(f"{'target':<16}{'energy':>9}{'base':>9}{'base+cg':>10}{'d(cg)':>26}"
          + (f"{'base+uma':>10}{'d(uma)':>26}" if uma is not None else ""))
    verdict = []
    for name, row in result["targets"].items():
        def g(arm):
            return row[arm]["test"]["r2_unseen"]
        vs = row.get("vs_base_unseen", {})
        dcg = vs.get("base+cg", {}).get("test")
        cg_txt = f"{dcg['delta']:+.3f} [{dcg['ci95'][0]:+.3f},{dcg['ci95'][1]:+.3f}]" if dcg else "-"
        line = f"{name:<16}{g('energy'):>9.3f}{g('base'):>9.3f}{g('base+cg'):>10.3f}{cg_txt:>26}"
        if uma is not None:
            du = vs.get("base+uma", {}).get("test")
            uma_txt = f"{du['delta']:+.3f} [{du['ci95'][0]:+.3f},{du['ci95'][1]:+.3f}]" if du else "-"
            line += f"{g('base+uma'):>10.3f}{uma_txt:>26}"
        print(line, flush=True)
        if dcg and name in ADSORBATE and dcg["ci95"][0] > 0:
            verdict.append(name)
    print()
    if verdict:
        print(f"CG adds beyond neighbour composition for: {', '.join(verdict)}. "
              "Worth a conditioning run (option 2), judged by generation.")
    else:
        print("CG does not add beyond neighbour composition on any adsorbate label (CI above 0 needed). "
              "Do not build option 2 on this evidence.")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
