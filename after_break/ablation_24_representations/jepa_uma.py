#!/usr/bin/env python3
"""Teacher-student JEPA on frozen-UMA node features with an energy-GAP neighbour rule.

Differences to ``jepa_train.py`` (which keeps the covalent-graph MPNN and nearest-energy neighbours):

* encoder  : ``--encoder uma``  frozen UMA-s-1p2 (odac) invariant node features (l0, |l1|, |l2|; 384 per
             atom, cached by ``extract_uma_nodes.py``) -> trainable per-node adapter -> pooled embedding
             (sum/10 and mean). The teacher is the EMA copy of the adapter. ``--encoder mpnn`` reruns the
             old MPNN under the same gap rule as a control.
* neighbour: a neighbour is only used when its total energy is at least ``--gap`` eV away from the desired
             energy (other parent MOF, nearest beyond the gap, random among the nearest ``--rank-max``).
             Near-energy neighbours - almost all near-copies - are skipped, so the desired-energy condition
             is no longer redundant with the neighbour's own energy.
* eval     : regimes ``--eval-gaps`` (nearest beyond each gap), baselines copy / mean / energy prior, and the
             same decoded N, K and head-energy gap diagnostics.

    python jepa_uma.py --cache-dir /tmp/abl24 --encoder uma --gap 5 --mask 0.25 --tag demo
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jepa_premise import block_type_keys_cache, replacements, ridge_probe  # noqa: E402
from jepa_train import Jepa, energy_loss  # noqa: E402
from reps import REPS, Data, collate, to_device  # noqa: E402
from train_repr import seed_all, unseen_mask  # noqa: E402


class UmaStore:
    """All node features of one split on the GPU (fp16), batches gathered by frame index."""

    def __init__(self, path, mids, dev):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        table = dict(zip(blob["material_id"], blob["feats"]))
        feats = [table[m] for m in mids]
        self.len = np.array([len(f) for f in feats])
        self.off = np.concatenate([[0], np.cumsum(self.len)])
        self.x = torch.cat(feats).to(dev)
        self.dev = dev
        self.dim = self.x.shape[1]

    def batch(self, idx) -> dict:
        idx = np.asarray(idx)
        ni = np.concatenate([np.arange(self.off[i], self.off[i + 1]) for i in idx])
        gi = np.repeat(np.arange(len(idx)), self.len[idx])
        return {"feat": self.x[torch.from_numpy(ni).to(self.dev)].float(), "gi": torch.from_numpy(gi).to(self.dev),
                "n_graph": len(idx)}


class UmaAdapter(nn.Module):
    n_levels = 1

    def __init__(self, hidden: int, in_dim: int = 384):
        super().__init__()
        self.out_dim = 2 * hidden
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                                 nn.SiLU(), nn.Linear(hidden, hidden))

    def enc(self, b):
        return [(self.inp(b["feat"]), b["gi"])]


def topk_gap(e_q, par_q, e_tr, par_tr, k: int, gap: float, chunk: int = 256) -> np.ndarray:
    """k nearest-energy other-parent train frames whose |dE| >= gap."""
    out = np.zeros((len(e_q), k), dtype=np.int64)
    for s in range(0, len(e_q), chunk):
        d = np.abs(e_q[s : s + chunk, None] - e_tr[None, :])
        d[par_q[s : s + chunk, None] == par_tr[None, :]] = np.inf
        d[d < gap] = np.inf
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        pd_ = np.take_along_axis(d, part, 1)
        out[s : s + chunk] = np.take_along_axis(part, np.argsort(pd_, axis=1), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True, help="dir with rep_{split}.pt and uma_{split}.pt")
    ap.add_argument("--encoder", default="uma", choices=["uma", "mpnn"])
    ap.add_argument("--rep", default="atom", choices=list(REPS), help="representation when --encoder mpnn")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--gap", type=float, default=5.0, help="minimum |E_neighbour - E_desired| in eV")
    ap.add_argument("--rank-max", type=int, default=5, help="train neighbour drawn among the nearest R beyond the gap")
    ap.add_argument("--eval-gaps", default="0,2,10")
    ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--val-pairs", type=int, default=2000)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="runs_jepa_uma")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    seed_all(args.seed)
    dev = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    c = Path(args.cache_dir)
    tr, va, te = (Data(c / f"rep_{s}.pt", max_frames=args.max_frames) for s in ("train", "val", "test"))
    stores = {}
    if args.encoder == "uma":
        for name, d in (("train", tr), ("val", va), ("test", te)):
            stores[id(d)] = UmaStore(c / f"uma_{name}.pt", d.mid.tolist(), dev)

    def mk(d: Data, idx):
        return stores[id(d)].batch(idx) if args.encoder == "uma" else to_device(collate(d, idx), dev)

    e_mu, e_sd = float(tr.E.mean()), float(tr.E.std())
    parents = set(tr.parent.tolist())
    if args.encoder == "uma":
        student = UmaAdapter(args.hidden, stores[id(tr)].dim)
        model = Jepa("atom", args.hidden, args.mask, args.noise, "", args.residual, student=student).to(dev)
    else:
        model = Jepa(args.rep, args.hidden, args.mask, args.noise, "", args.residual).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    es = lambda e: torch.as_tensor((np.asarray(e) - e_mu) / e_sd, dtype=torch.float32, device=dev)
    nbr_tr = topk_gap(tr.E, tr.parent, tr.E, tr.parent, args.rank_max, args.gap)

    def pairs_gap(d: Data, gap: float):
        q = np.where(unseen_mask(d, parents))[0]
        return q, topk_gap(d.E[q], d.parent[q], tr.E, tr.parent, 1, gap)[:, 0]

    val_q, val_n = pairs_gap(va, args.gap)
    if len(val_q) > args.val_pairs:
        keep = rng.choice(len(val_q), size=args.val_pairs, replace=False)
        val_q, val_n = val_q[keep], val_n[keep]

    @torch.no_grad()
    def evaluate(d: Data, q, n, bs=128):
        model.eval()
        zt, zn_t, zhat = [], [], []
        for s in range(0, len(q), bs):
            bq, bn = mk(d, q[s : s + bs]), mk(tr, n[s : s + bs])
            zt.append(model.standardise(model.teacher_embed(bq)))
            zn_t.append(model.standardise(model.teacher_embed(bn)))
            z_s, _ = model.student_embed(bn, corrupt=False)
            zhat.append(model.predict(model.standardise(z_s), es(d.E[q[s : s + bs]])))
        return torch.cat(zt), torch.cat(zn_t), torch.cat(zhat)

    hist, best, best_state, bad = [], 1e9, None, 0
    t0 = time.time()
    tr_idx = np.arange(len(tr))
    for ep in range(args.epochs):
        model.train()
        model.teacher.eval()
        agg = {"lat": 0.0, "en_hat": 0.0, "anc_n": 0.0, "anc_t": 0.0, "zstd": 0.0}
        nb = 0
        perm = rng.permutation(tr_idx)
        for s in range(0, len(perm), args.batch):
            b = perm[s : s + args.batch]
            n = nbr_tr[b, rng.integers(0, args.rank_max, size=len(b))]
            bq, bn = mk(tr, b), mk(tr, n)
            z_t_raw = model.teacher_embed(bq)
            model.update_stats(z_t_raw)
            z_t = model.standardise(z_t_raw)
            z_s, z_sc = model.student_embed(bn, corrupt=True)
            z_s, z_sc = model.standardise(z_s), model.standardise(z_sc)
            e_q = torch.as_tensor(tr.E[b], dtype=torch.float32, device=dev)
            e_n = torch.as_tensor(tr.E[n], dtype=torch.float32, device=dev)
            zh = model.predict(z_sc, es(tr.E[b]))
            l_lat = F.smooth_l1_loss(zh, z_t)
            l_en = energy_loss(model.head(zh), e_q, e_mu, e_sd)
            l_an = energy_loss(model.head(z_s), e_n, e_mu, e_sd)
            l_at = energy_loss(model.head(z_t), e_q, e_mu, e_sd)
            loss = args.alpha * l_lat + args.beta * l_en + args.gamma * (l_an + l_at)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
            model.ema_update(args.ema)
            for k, v in (("lat", l_lat), ("en_hat", l_en), ("anc_n", l_an), ("anc_t", l_at)):
                agg[k] += float(v)
            agg["zstd"] += float(z_t_raw.std(0).mean())
            nb += 1
        sched.step()
        zt, zn, zh = evaluate(va, val_q, val_n)
        mse = lambda a, b_: float(((a - b_) ** 2).mean())
        zero = max(mse(torch.zeros_like(zt), zt), 1e-8)
        rec = {k: x / nb for k, x in agg.items()}
        rec.update({"epoch": ep, "val_rel_mse_vs_mean": mse(zh, zt) / zero, "val_copy_rel": mse(zn, zt) / zero, "sec": time.time() - t0})
        hist.append(rec)
        print(f"[{args.tag}] ep {ep:2d} lat {rec['lat']:.3f} enhat {rec['en_hat']:.3f} anc {rec['anc_n']:.3f}/{rec['anc_t']:.3f} "
              f"z-std {rec['zstd']:.3f} | val rel-MSE {rec['val_rel_mse_vs_mean']:.3f} (copy {rec['val_copy_rel']:.3f}) {rec['sec']:.0f}s", flush=True)
        if rec["val_rel_mse_vs_mean"] < best - 1e-4:
            best, bad = rec["val_rel_mse_vs_mean"], 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    # ------------------------------------------------------------------ final evaluation
    @torch.no_grad()
    def all_embed(d: Data, bs=256):
        return torch.cat([model.standardise(model.teacher_embed(mk(d, np.arange(s, min(s + bs, len(d))))))
                          for s in range(0, len(d), bs)]).cpu().numpy()

    ztr = all_embed(tr)
    probe = ridge_probe(ztr, np.column_stack([tr.E, tr.N, tr.K]))
    order = np.argsort(tr.E)
    es_sorted = tr.E[order]

    def energy_prior(eq, k=50):
        out = np.zeros((len(eq), ztr.shape[1]), dtype=np.float32)
        for i, e in enumerate(eq):
            j = np.searchsorted(es_sorted, e)
            out[i] = ztr[order[max(0, j - k // 2) : min(len(es_sorted), j + k // 2)]].mean(0)
        return out

    def head_e(z):
        with torch.no_grad():
            return (model.head(torch.as_tensor(z, device=dev)).squeeze(-1) * e_sd + e_mu).cpu().numpy()

    res = {"args": vars(args), "n_params": sum(p.numel() for p in params), "history": hist, "best_val_rel_mse": best,
           "teacher_z_std_train": float(ztr.std(0).mean()), "regimes": {}}
    for gap in [float(g) for g in args.eval_gaps.split(",")]:
        q, n = pairs_gap(te, gap)
        zt, zn_t, zh = (x.cpu().numpy() for x in evaluate(te, q, n))
        preds = {"copy": zn_t, "mean": np.zeros_like(zt), "energy_prior": energy_prior(te.E[q]), "jepa": zh}
        err = {k: ((p - zt) ** 2).mean(1) for k, p in preds.items()}
        ka, kb = block_type_keys_cache(te, q), block_type_keys_cache(tr, n)
        near = np.array([replacements(a, b_) <= 1 for a, b_ in zip(ka, kb)])
        groups = te.parent[q]
        out = {"gap": gap, "n_pairs": int(len(q)), "median_abs_dE": float(np.median(np.abs(te.E[q] - tr.E[n]))),
               "frac_near_copy": float(near.mean()), "z_mse": {}, "r2_vs_mean": {}, "paired": {}, "decode": {}}
        for mname, m in (("all", np.ones(len(q), bool)), ("near_copy", near), ("novel", ~near)):
            if m.sum() < 20:
                continue
            out["z_mse"][mname] = {k: float(e[m].mean()) for k, e in err.items()}
            out["r2_vs_mean"][mname] = {k: float(1 - e[m].mean() / err["mean"][m].mean()) for k, e in err.items()}
            idx = np.where(m)[0]
            ids = np.unique(groups[idx])
            mem = {g: idx[groups[idx] == g] for g in ids}
            rb = np.random.default_rng(2)
            out["paired"][mname] = {}
            for other in ("copy", "energy_prior", "mean"):
                dd = err["jepa"] - err[other]
                vals = [dd[np.concatenate([mem[g] for g in rb.choice(ids, size=len(ids))])].mean() for _ in range(args.n_boot)]
                out["paired"][mname][f"jepa-{other}"] = {"delta": float(dd[idx].mean()),
                                                        "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}
        t_true = np.column_stack([te.E[q], te.N[q], te.K[q]])
        for k, p in preds.items():
            dec = probe(p)
            for mname, m in (("all", np.ones(len(q), bool)), ("novel", ~near)):
                if m.sum() < 20:
                    continue
                out["decode"].setdefault(k, {})[mname] = {
                    "mae_N": float(np.abs(dec[m, 1] - t_true[m, 1]).mean()), "mae_K": float(np.abs(dec[m, 2] - t_true[m, 2]).mean()),
                    "head_energy_gap_eV": float(np.abs(head_e(p)[m] - te.E[q][m]).mean())}
        dec_true = probe(zt)
        out["decode"]["true_z"] = {"all": {"mae_N": float(np.abs(dec_true[:, 1] - t_true[:, 1]).mean()),
                                           "mae_K": float(np.abs(dec_true[:, 2] - t_true[:, 2]).mean()),
                                           "head_energy_gap_eV": float(np.abs(head_e(zt) - te.E[q]).mean())}}
        res["regimes"][f"gap{gap:g}"] = out
        print(f"\n=== [{args.tag}] gap>={gap:g} eV: {out['n_pairs']} test pairs, median |dE| {out['median_abs_dE']:.2f}, near-copy {out['frac_near_copy']:.2f} ===")
        for mname, v in out["z_mse"].items():
            print(f"[{mname}] z-MSE " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()) + "   R2 vs mean: " +
                  "  ".join(f"{k} {x:+.3f}" for k, x in out["r2_vs_mean"][mname].items()))
            for k, p in out["paired"][mname].items():
                print(f"      {k:20s} {p['delta']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]")
        for k, v in out["decode"].items():
            a = v.get("novel", v.get("all"))
            print(f"   decode {k:13s} N MAE {a['mae_N']:.2f}  K MAE {a['mae_K']:.2f}  head-energy gap {a['head_energy_gap_eV']:.2f} eV")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"{args.tag}.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"wrote {Path(args.out_dir) / (args.tag + '.json')}")


if __name__ == "__main__":
    main()
