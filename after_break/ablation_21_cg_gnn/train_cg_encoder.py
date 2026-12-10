#!/usr/bin/env python3
"""Train the coarse-grained crystal graph encoder and test whether it distinguishes crystals.

The encoder (``cg_model.CGEncoder``) is trained with

* a supervised contrastive loss: frames of the same MOF are positives, other MOFs are
  negatives, and every batch is built from seed MOFs plus MOFs of **similar total
  energy**, so the negatives are exactly the crystals a query-energy retrieval cannot
  tell apart;
* masked regression of host-property labels (adsorbate energies ``eads_*``, GCMC
  uptakes, energy per atom) taken from ``mof_labels.csv``.

It then answers the question the retrieval stage depends on: in a pool of the 48
train frames with energy closest to a query, are the pool members distinguishable from
each other and from the true structure, and does the representation predict host
properties beyond composition and beyond mean-pooled UMA features? Same-split
diagnostics are reported next to composition and UMA baselines (``cg_report.json``).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from after_break.families import parent_id  # noqa: E402
from cg_model import CGEncoder, collate, to_device  # noqa: E402

LABELS = ["eads_co2_min", "eads_co2_mean", "eads_h2o_min", "eads_h2o_mean", "co2_up_mean", "h2o_up_mean"]
LOG_LABELS = {"co2_up_mean", "h2o_up_mean"}
TARGETS = LABELS + ["epa"]  # epa = energy per atom, available for every frame
_ELEM = re.compile(r"([A-Z][a-z]?)(\d*)")


# ----------------------------------------------------------------------------- data
class Split:
    def __init__(self, path: Path, labels: pd.DataFrame):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        self.records = blob.get("records")
        self.mid = blob["material_id"]
        self.mof = blob["mof_name"]
        self.energy = np.asarray(blob["energy_total"], dtype=np.float64)
        self.natoms = np.asarray(blob["natoms"])
        self.formula = blob["formula"]
        self.parent = np.array([parent_id(m) for m in self.mof])
        self.mof_ids, self.frame_mof = np.unique(self.mof, return_inverse=True)
        self.mof_frames = [np.where(self.frame_mof == k)[0] for k in range(len(self.mof_ids))]
        self.mof_parent = np.array([parent_id(m) for m in self.mof_ids])
        lab = labels.reindex(self.mof_ids)
        y = np.full((len(self.mof_ids), len(LABELS)), np.nan)
        for c, name in enumerate(LABELS):
            v = lab[name].to_numpy(dtype=np.float64)
            y[:, c] = np.log1p(np.clip(v, 0, None)) if name in LOG_LABELS else v
        self.y_mof = y  # MOF-level labels, NaN = missing
        self.epa = self.energy / self.natoms

    def __len__(self):
        return len(self.mid)


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates("mof_name").set_index("mof_name")
    return df


def composition_matrix(formulas: list[str], elements: list[str] | None = None):
    comps = []
    for f in formulas:
        d: dict[str, float] = {}
        for el, n in _ELEM.findall(f):
            d[el] = d.get(el, 0.0) + (float(n) if n else 1.0)
        tot = sum(d.values()) or 1.0
        comps.append({k: v / tot for k, v in d.items()})
    if elements is None:
        elements = sorted({k for c in comps for k in c})
    idx = {e: i for i, e in enumerate(elements)}
    x = np.zeros((len(comps), len(elements)), dtype=np.float32)
    for r, c in enumerate(comps):
        for k, v in c.items():
            if k in idx:
                x[r, idx[k]] = v
    return x, elements


def load_uma_mean(path: Path, mids: list[str]) -> np.ndarray | None:
    if not path.is_file():
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    m = {str(k): v for k, v in zip(blob["material_ids"], blob["node_embeddings"])}
    out = []
    for mid in mids:
        e = torch.as_tensor(m[mid], dtype=torch.float32)
        out.append(e.reshape(e.shape[0], -1).mean(0).numpy())
    return np.stack(out)


# ------------------------------------------------------------------------------ batches
def make_batch(split: Split, stats, rng, n_seed: int, n_hard: int, frames: int, sorted_order, pos_in_sorted):
    nm = len(split.mof_ids)
    seeds = rng.choice(nm, size=n_seed, replace=False)
    mofs = list(seeds)
    for s in seeds:
        p = pos_in_sorted[s]
        lo, hi = max(0, p - 10), min(nm, p + 11)
        cand = [sorted_order[q] for q in range(lo, hi) if sorted_order[q] != s and sorted_order[q] not in mofs]
        if cand:
            mofs.extend(rng.choice(cand, size=min(n_hard, len(cand)), replace=False).tolist())
    idx, grp = [], []
    for m in mofs:
        fr = split.mof_frames[m]
        take = rng.choice(fr, size=min(frames, len(fr)), replace=False)
        idx.extend(take.tolist())
        grp.extend([m] * len(take))
    y = np.concatenate(
        [
            split.y_mof[grp],
            ((split.epa[idx] - stats["epa_mean"]) / stats["epa_std"])[:, None],
        ],
        1,
    )
    y[:, : len(LABELS)] = (y[:, : len(LABELS)] - stats["mean"]) / stats["std"]
    return idx, np.asarray(grp), y.astype(np.float32)


def label_stats(split: Split) -> dict:
    y = split.y_mof
    mean = np.nanmean(y, 0)
    std = np.nanstd(y, 0) + 1e-6
    return {"mean": mean, "std": std, "epa_mean": split.epa.mean(), "epa_std": split.epa.std() + 1e-6}


def supcon(z: torch.Tensor, grp: torch.Tensor, tau: float) -> torch.Tensor:
    n = z.shape[0]
    sim = z @ z.T / tau
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (grp[:, None] == grp[None, :]) & ~eye
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has = pos.any(1)
    loss = -(logp * pos).sum(1)[has] / pos.sum(1)[has]
    return loss.mean()


@torch.no_grad()
def embed(model, split: Split, idx: np.ndarray, device, bs: int = 48):
    model.eval()
    embs, props = [], []
    for s in range(0, len(idx), bs):
        sel = idx[s : s + bs]
        out = model(to_device(collate([split.records[i] for i in sel]), device))
        embs.append(out["emb"].float().cpu())
        props.append(out["prop"].float().cpu())
    return torch.cat(embs).numpy(), torch.cat(props).numpy()


# --------------------------------------------------------------------- diagnostics
def _norm(x: np.ndarray, centre: np.ndarray | None):
    x = torch.as_tensor(x, dtype=torch.float32)
    if centre is not None:
        x = x - torch.as_tensor(centre)
    return F.normalize(x, dim=-1)


def distinguish(x_tr, x_q, e_tr, e_q, par_tr, par_q, pool: int, device, centred: bool):
    """Pool/true spread and same-parent hits for one representation."""
    centre = x_tr.mean(0) if centred else None
    a = _norm(x_tr, centre).to(device)
    q = _norm(x_q, centre).to(device)
    e_tr_t = torch.as_tensor(e_tr, device=device)
    e_q_t = torch.as_tensor(e_q, device=device)
    pool_sd, true_sd, nn_hit, chance, n_eval = [], [], [], [], 0
    for s in range(0, len(q), 256):
        qq, ee = q[s : s + 256], e_q_t[s : s + 256]
        idx = (e_tr_t[None] - ee[:, None]).abs().topk(pool, dim=1, largest=False).indices
        pe = a[idx]  # [b, pool, d]
        pp = pe @ pe.transpose(1, 2)
        off = ~torch.eye(pool, dtype=torch.bool, device=device)
        pool_sd.append((1 - pp[:, off]).mean(1).cpu())
        tr = torch.einsum("bd,bpd->bp", qq, pe)
        true_sd.append((1 - tr).mean(1).cpu())
        near = tr.argmax(1)
        for r in range(len(qq)):
            same = np.array([par_tr[k] == par_q[s + r] for k in idx[r].cpu().tolist()])
            if same.any():
                nn_hit.append(float(same[int(near[r])]))
                chance.append(float(same.mean()))
    sims = q @ a.T
    top = sims.topk(5, dim=1).indices.cpu().numpy()
    seen = np.isin(par_q, np.unique(par_tr))
    hit1 = np.mean([par_tr[top[i, 0]] == par_q[i] for i in np.where(seen)[0]]) if seen.any() else float("nan")
    hit5 = np.mean([any(par_tr[k] == par_q[i] for k in top[i]) for i in np.where(seen)[0]]) if seen.any() else float("nan")
    ps, ts = torch.cat(pool_sd), torch.cat(true_sd)
    return {
        "pool_spread": float(ps.mean()),
        "true_spread": float(ts.mean()),
        "spread_ratio": float(ps.mean() / max(float(ts.mean()), 1e-9)),
        "pool_nn_same_parent": float(np.mean(nn_hit)) if nn_hit else float("nan"),
        "pool_same_parent_chance": float(np.mean(chance)) if chance else float("nan"),
        "n_pool_queries_with_family": len(nn_hit),
        "hit1_seen_parent": float(hit1),
        "hit5_seen_parent": float(hit5),
        "n_seen_parent_queries": int(seen.sum()),
    }


def ridge(x_tr, y_tr, x_te, lam):
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-8
    a, b = (x_tr - mu) / sd, (x_te - mu) / sd
    ym = y_tr.mean()
    w = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y_tr - ym))
    return b @ w + ym


def r2(y, p):
    ss = float(((y - y.mean()) ** 2).sum())
    return float(1 - ((y - p) ** 2).sum() / ss) if ss > 0 else float("nan")


def pick_lambda(x, y, groups, lams=(1.0, 10.0, 100.0, 1000.0)):
    ids = np.unique(groups)
    rng = np.random.default_rng(0)
    rng.shuffle(ids)
    folds = np.array_split(ids, 5)
    best, best_err = lams[0], 1e18
    for lam in lams:
        pred = np.zeros_like(y)
        for f in folds:
            te = np.isin(groups, f)
            pred[te] = ridge(x[~te], y[~te], x[te], lam)
        err = ((y - pred) ** 2).mean()
        if err < best_err:
            best, best_err = lam, err
    return best


def mof_mean(x: np.ndarray, sp: Split) -> np.ndarray:
    return np.stack([x[fr].mean(0) for fr in sp.mof_frames])


def property_probe(arms_mof: dict, splits: dict[str, Split], names: list[str] | None = None):
    """Ridge R^2 of host labels from MOF-level features (train -> val / test)."""
    tr = splits["train"]
    out: dict = {}
    for arm, feats in arms_mof.items():
        out[arm] = {}
        for c, name in enumerate(LABELS):
            if names and name not in names:
                continue
            m_tr = ~np.isnan(tr.y_mof[:, c])
            if m_tr.sum() < 50:
                continue
            lam = pick_lambda(feats["train"][m_tr], tr.y_mof[m_tr, c], tr.mof_parent[m_tr])
            row = {}
            for sname in ("val", "test"):
                sp = splits[sname]
                m = ~np.isnan(sp.y_mof[:, c])
                if m.sum() < 10:
                    continue
                pred = ridge(feats["train"][m_tr], tr.y_mof[m_tr, c], feats[sname][m], lam)
                row[f"{sname}_r2"] = r2(sp.y_mof[m, c], pred)
                row[f"{sname}_n"] = int(m.sum())
                unseen = ~np.isin(sp.mof_parent[m], np.unique(tr.mof_parent))
                if unseen.sum() >= 10:
                    row[f"{sname}_r2_unseen_parent"] = r2(sp.y_mof[m, c][unseen], pred[unseen])
                    row[f"{sname}_n_unseen_parent"] = int(unseen.sum())
            out[arm][name] = row
    return out


# --------------------------------------------------------------------------- training
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True, help="dir with cg_{train,val,test}.pt")
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--uma-dir", default="", help="dir with {split}_uma_l012.pt for the UMA baseline")
    ap.add_argument("--backbone", default="painn", choices=["painn", "scalar"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--cutoff", type=float, default=20.0)
    ap.add_argument("--kmax", type=int, default=24)
    ap.add_argument("--axis-init", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--steps", type=int, default=150, help="steps per epoch")
    ap.add_argument("--seed-mofs", type=int, default=8)
    ap.add_argument("--hard-mofs", type=int, default=2, help="energy-similar MOFs added per seed")
    ap.add_argument("--frames", type=int, default=2)
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--con-weight", type=float, default=1.0)
    ap.add_argument("--prop-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pool", type=int, default=48)
    ap.add_argument("--eval-queries", type=int, default=2000)
    ap.add_argument("--max-train-mofs", type=int, default=0, help="debug: truncate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    labels = load_labels(Path(args.labels))
    splits = {s: Split(Path(args.cache_dir) / f"cg_{s}.pt", labels) for s in ("train", "val", "test")}
    tr = splits["train"]
    stats = label_stats(tr)
    print({s: (len(sp), len(sp.mof_ids)) for s, sp in splits.items()}, flush=True)
    print("labelled train MOFs:", {n: int((~np.isnan(tr.y_mof[:, c])).sum()) for c, n in enumerate(LABELS)}, flush=True)

    mof_e = np.array([tr.energy[fr].mean() for fr in tr.mof_frames])
    sorted_order = np.argsort(mof_e)
    pos_in_sorted = np.empty_like(sorted_order)
    pos_in_sorted[sorted_order] = np.arange(len(sorted_order))

    model = CGEncoder(
        hidden=args.hidden, layers=args.layers, backbone=args.backbone, cutoff=args.cutoff,
        kmax=args.kmax, n_prop=len(TARGETS), axis_init=args.axis_init,
    ).to(device)
    print("params", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total = args.epochs * args.steps
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.05)

    # fixed validation frames (<= 4 per MOF) for the head-R2 model selection
    val = splits["val"]
    val_idx = np.concatenate([fr[np.linspace(0, len(fr) - 1, min(4, len(fr))).astype(int)] for fr in val.mof_frames])

    log, best, best_state = [], -1e9, None
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        run = {"con": 0.0, "prop": 0.0}
        for _ in range(args.steps):
            idx, grp, y = make_batch(tr, stats, rng, args.seed_mofs, args.hard_mofs, args.frames, sorted_order, pos_in_sorted)
            out_m = model(to_device(collate([tr.records[i] for i in idx]), device))
            loss = torch.zeros((), device=device)
            if args.con_weight > 0:
                lc = supcon(out_m["proj"], torch.as_tensor(grp, device=device), args.tau)
                loss = loss + args.con_weight * lc
                run["con"] += float(lc)
            if args.prop_weight > 0:
                yt = torch.as_tensor(y, device=device)
                mask = ~torch.isnan(yt)
                lp = ((out_m["prop"] - torch.nan_to_num(yt)) ** 2 * mask).sum() / mask.sum().clamp(min=1)
                loss = loss + args.prop_weight * lp
                run["prop"] += float(lp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        # validation head R2 (standardised space) per label, averaged
        _, pv = embed(model, val, val_idx, device)
        mof_of = val.frame_mof[val_idx]
        scores = []
        for c in range(len(LABELS)):
            ym = val.y_mof[mof_of, c]
            ok = ~np.isnan(ym)
            if ok.sum() < 20:
                continue
            z = (ym[ok] - stats["mean"][c]) / stats["std"][c]
            scores.append(r2(z, pv[ok, c]))
        head_r2 = float(np.mean(scores)) if scores else float("nan")
        rec = {"epoch": epoch + 1, "con": run["con"] / args.steps, "prop": run["prop"] / args.steps,
               "val_head_r2": head_r2, "seconds": time.time() - t0}
        log.append(rec)
        print(json.dumps(rec), flush=True)
        crit = head_r2 if args.prop_weight > 0 and np.isfinite(head_r2) else -rec["con"]
        if crit > best:
            best = crit
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "cfg": model.cfg, "stats": stats, "args": vars(args)}, out / "cg_encoder.pt")

    # ---- embed everything, diagnostics
    emb = {}
    for s, sp in splits.items():
        e, _ = embed(model, sp, np.arange(len(sp)), device)
        emb[s] = e
        torch.save({"material_id": sp.mid, "mof_name": sp.mof, "emb": torch.as_tensor(e)}, out / f"cg_embeddings_{s}.pt")
        print("embedded", s, e.shape, flush=True)

    comp_tr, elements = composition_matrix(tr.formula)
    comp = {"train": comp_tr}
    for s in ("val", "test"):
        comp[s], _ = composition_matrix(splits[s].formula, elements)
    arms_frame = {"cg": emb, "composition": comp}
    if args.uma_dir:
        uma = {s: load_uma_mean(Path(args.uma_dir) / f"{s}_uma_l012.pt", splits[s].mid) for s in splits}
        if all(v is not None for v in uma.values()):
            arms_frame["uma_meanpool"] = uma
        else:
            print("UMA baseline skipped (missing files)")

    report: dict = {"args": vars(args), "log": log, "elements": len(elements)}
    qrng = np.random.default_rng(1)
    report["distinguish"] = {}
    for sname in ("val", "test"):
        sp = splits[sname]
        qi = qrng.choice(len(sp), size=min(args.eval_queries, len(sp)), replace=False)
        report["distinguish"][sname] = {}
        for arm, feats in arms_frame.items():
            report["distinguish"][sname][arm] = {
                mode: distinguish(feats["train"], feats[sname][qi], tr.energy, sp.energy[qi], tr.parent,
                                  sp.parent[qi], args.pool, device, centred=(mode == "centred"))
                for mode in ("raw", "centred")
            }
    arms_mof = {arm: {s: mof_mean(feats[s], splits[s]) for s in splits} for arm, feats in arms_frame.items()}
    arms_mof["composition+cg"] = {s: np.concatenate([arms_mof["composition"][s], arms_mof["cg"][s]], 1) for s in splits}
    if "uma_meanpool" in arms_mof:
        arms_mof["composition+uma_meanpool"] = {
            s: np.concatenate([arms_mof["composition"][s], arms_mof["uma_meanpool"][s]], 1) for s in splits
        }
    report["property_ridge"] = property_probe(arms_mof, splits)
    (out / "cg_report.json").write_text(json.dumps(report, indent=2, default=float))
    print_report(report)


def print_report(rep: dict) -> None:
    print("\n=== distinguishability (query-energy pool of train frames) ===")
    for s, arms in rep["distinguish"].items():
        for arm, modes in arms.items():
            for mode, m in modes.items():
                print(
                    f"{s:4s} {arm:14s} {mode:7s} pool={m['pool_spread']:.3f} true={m['true_spread']:.3f} "
                    f"ratio={m['spread_ratio']:.2f} poolNN-sameparent={m['pool_nn_same_parent']:.3f} "
                    f"(chance {m['pool_same_parent_chance']:.3f}) hit1={m['hit1_seen_parent']:.3f} hit5={m['hit5_seen_parent']:.3f}"
                )
    print("\n=== property ridge R2 (test; unseen-parent in brackets) ===")
    for arm, rows in rep["property_ridge"].items():
        cells = []
        for name, r in rows.items():
            v = r.get("test_r2")
            u = r.get("test_r2_unseen_parent")
            if v is not None:
                cells.append(f"{name}={v:.2f}" + (f"[{u:.2f}]" if u is not None else ""))
        print(f"{arm:26s}", " ".join(cells))


if __name__ == "__main__":
    main()
