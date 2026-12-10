#!/usr/bin/env python3
"""Teacher-student JEPA with fully trainable 3D periodic atom-graph MPNNs (PaiNN / GemNet-OC).

Reuses the training/evaluation protocol and JSON schema of ``jepa_uma.py``:
* student encoder  : trainable PaiNN or GemNet-OC on an energy-gap other-parent neighbour
* teacher encoder  : EMA copy of the student on the true structure (no gradient)
* corruption       : node scalar masking (``--mask``) + Gaussian noise (``--noise``)
* pooling          : ``sum/10`` + ``mean`` per crystal (same ``Jepa`` module as ``jepa_train.py``)
* eval             : unseen-parent test pairs at ``--eval-gaps`` vs copy / mean / 50-NN energy prior,
                     decoded N/K, paired bootstrap CIs, and true-structure head-energy gap.

    python after_break/ablation_24_representations/jepa_geom.py \
        --cache-dir /media/user/New/Jatin/abl24_cache --encoder painn --tag painn_base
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
from jepa_uma import topk_gap  # noqa: E402
from models_geom import GemNetOCEncoder, PaiNNEncoder  # noqa: E402
from reps import Data  # noqa: E402
from train_repr import seed_all, unseen_mask  # noqa: E402


class GeomStore:
    """CSR geometry + periodic radius-graph store aligned with ``Data`` (CO2 frames dropped)."""

    def __init__(self, path: str | Path, mids: list[str], dev: torch.device):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        id_to_row = {str(m): i for i, m in enumerate(blob["material_id"])}
        self.frame_map = np.array([id_to_row[str(m)] for m in mids], dtype=np.int64)
        self.atom_ptr = blob["atom_ptr"].numpy()
        self.edge_ptr = blob["edge_ptr"].numpy()
        self.Z = blob["Z"].long()
        self.pos = blob["pos"]
        self.cell = blob["cell"]
        self.src = blob["src"].long()
        self.dst = blob["dst"].long()
        self.cell_offset = blob["cell_offset"]
        self.cutoff = float(blob["cutoff"])
        self.max_neighbors = int(blob["max_neighbors"])
        self.dev = dev

    def batch(self, idx, need_gemnet: bool = False) -> dict:
        idx = np.asarray(idx, dtype=np.int64)
        rows = self.frame_map[idx]
        a0 = self.atom_ptr[rows]
        a1 = self.atom_ptr[rows + 1]
        e0 = self.edge_ptr[rows]
        e1 = self.edge_ptr[rows + 1]
        natoms = a1 - a0
        nedges = e1 - e0

        z = torch.cat([self.Z[s:e] for s, e in zip(a0, a1)])
        pos = torch.cat([self.pos[s:e] for s, e in zip(a0, a1)], dim=0)
        cell = self.cell[torch.from_numpy(rows)]

        atom_off = np.concatenate([[0], np.cumsum(natoms[:-1])]) if len(natoms) > 1 else np.zeros(1, dtype=np.int64)
        edge_off = torch.from_numpy(np.repeat(atom_off, nedges))

        src = torch.cat([self.src[s:e] for s, e in zip(e0, e1)]) + edge_off
        dst = torch.cat([self.dst[s:e] for s, e in zip(e0, e1)]) + edge_off
        cell_offset = torch.cat([self.cell_offset[s:e] for s, e in zip(e0, e1)], dim=0)

        n_graph = len(idx)
        batch_idx = torch.from_numpy(np.repeat(np.arange(n_graph, dtype=np.int64), natoms))
        edge_batch = torch.from_numpy(np.repeat(np.arange(n_graph, dtype=np.int64), nedges))

        out = {
            "n_graph": n_graph,
            "z": z.to(self.dev, non_blocking=True),
            "pos": pos.to(self.dev, non_blocking=True),
            "cell": cell.to(self.dev, non_blocking=True),
            "src": src.to(self.dev, non_blocking=True),
            "dst": dst.to(self.dev, non_blocking=True),
            "cell_offset": cell_offset.to(self.dev, non_blocking=True),
            "batch": batch_idx.to(self.dev, non_blocking=True),
            "edge_batch": edge_batch.to(self.dev, non_blocking=True),
        }
        if need_gemnet:
            out["natoms"] = torch.from_numpy(natoms.astype(np.int64)).to(self.dev, non_blocking=True)
            out["neighbors"] = torch.from_numpy(nedges.astype(np.int64)).to(self.dev, non_blocking=True)
            out["edge_index"] = torch.stack([out["src"], out["dst"]], dim=0)
            out["cell_offset_f"] = out["cell_offset"].float()
            out["pbc"] = torch.ones((n_graph, 3), dtype=torch.bool, device=self.dev)
            out["tags"] = torch.zeros(len(z), dtype=torch.long, device=self.dev)
        return out


def build_student(args, cache_cutoff: float, cache_max_neighbors: int) -> nn.Module:
    cutoff = args.cutoff if args.cutoff > 0 else cache_cutoff
    if args.encoder == "painn":
        return PaiNNEncoder(hidden=args.hidden, layers=args.layers, cutoff=cutoff)
    if args.encoder == "gemnet_oc":
        max_n = args.max_neighbors if args.max_neighbors > 0 else cache_max_neighbors
        return GemNetOCEncoder(
            hidden=args.hidden,
            num_blocks=args.layers,
            cutoff=cutoff,
            max_neighbors=max_n,
            max_neighbors_qint=args.max_neighbors_qint,
            use_bf16=not args.no_bf16,
        )
    raise ValueError(f"Unknown encoder {args.encoder}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True, help="dir with rep_{split}.pt and geom_{split}.pt")
    ap.add_argument("--encoder", default="painn", choices=["painn", "gemnet_oc"])
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4, help="interaction layers/blocks")
    ap.add_argument("--cutoff", type=float, default=6.0)
    ap.add_argument("--max-neighbors", type=int, default=32)
    ap.add_argument("--max-neighbors-qint", type=int, default=8)
    ap.add_argument("--no-bf16", action="store_true", help="disable bf16 autocast for gemnet_oc")
    ap.add_argument("--gap", type=float, default=5.0, help="minimum |E_neighbour - E_desired| in eV")
    ap.add_argument("--rank-max", type=int, default=5, help="train neighbour drawn among the nearest R beyond the gap")
    ap.add_argument("--eval-gaps", default="0,2,5,10,20")
    ap.add_argument("--mask", type=float, default=0.25)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--eval-batch", type=int, default=0, help="0 = 128 for painn, 2*batch for gemnet_oc")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--val-pairs", type=int, default=2000)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="runs_jepa_geom")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    seed_all(args.seed)
    dev = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    c = Path(args.cache_dir)
    tr, va, te = (Data(c / f"rep_{s}.pt", max_frames=args.max_frames) for s in ("train", "val", "test"))
    stores = {id(d): GeomStore(c / f"geom_{name}.pt", d.mid.tolist(), dev) for name, d in (("train", tr), ("val", va), ("test", te))}
    need_gemnet = args.encoder == "gemnet_oc"
    eval_bs = args.eval_batch if args.eval_batch > 0 else (max(16, min(32, args.batch * 2)) if need_gemnet else 128)

    def mk(d: Data, idx):
        return stores[id(d)].batch(idx, need_gemnet=need_gemnet)

    e_mu, e_sd = float(tr.E.mean()), float(tr.E.std())
    parents = set(tr.parent.tolist())
    st = stores[id(tr)]
    student = build_student(args, st.cutoff, st.max_neighbors)
    model = Jepa("atom", args.hidden, args.mask, args.noise, "", args.residual, student=student).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    print(f"[{args.tag}] encoder={args.encoder} params={n_params:,} batch={args.batch}x{args.grad_accum} eval_bs={eval_bs}", flush=True)

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    es = lambda e: torch.as_tensor((np.asarray(e) - e_mu) / e_sd, dtype=torch.float32, device=dev)
    nbr_tr = topk_gap(tr.E, tr.parent, tr.E, tr.parent, min(args.rank_max, len(tr)), args.gap)

    def pairs_gap(d: Data, gap: float):
        q = np.where(unseen_mask(d, parents))[0]
        return q, topk_gap(d.E[q], d.parent[q], tr.E, tr.parent, 1, gap)[:, 0]

    val_q, val_n = pairs_gap(va, args.gap)
    if len(val_q) > args.val_pairs:
        keep = rng.choice(len(val_q), size=args.val_pairs, replace=False)
        val_q, val_n = val_q[keep], val_n[keep]

    @torch.no_grad()
    def evaluate(d: Data, q, n, bs: int = eval_bs):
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
    rank_k = nbr_tr.shape[1]
    val_eq = torch.as_tensor(va.E[val_q], dtype=torch.float32, device=dev)

    for ep in range(args.epochs):
        ep_t0 = time.time()
        model.train()
        model.teacher.eval()
        agg = {"lat": 0.0, "en_hat": 0.0, "anc_n": 0.0, "anc_t": 0.0, "zstd": 0.0}
        nb = 0
        perm = rng.permutation(tr_idx)
        opt.zero_grad()
        micro_batches = [perm[s : s + args.batch] for s in range(0, len(perm), args.batch)]
        for step_i, b in enumerate(micro_batches):
            n = nbr_tr[b, rng.integers(0, rank_k, size=len(b))]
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
            loss = (args.alpha * l_lat + args.beta * l_en + args.gamma * (l_an + l_at)) / args.grad_accum
            loss.backward()
            if (step_i + 1) % args.grad_accum == 0 or (step_i + 1) == len(micro_batches):
                nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                opt.zero_grad()
                model.ema_update(args.ema)
            for k, v in (("lat", l_lat), ("en_hat", l_en), ("anc_n", l_an), ("anc_t", l_at)):
                agg[k] += float(v)
            agg["zstd"] += float(z_t_raw.std(0).mean())
            nb += 1
        sched.step()
        zt, zn, zh = evaluate(va, val_q, val_n)
        with torch.no_grad():
            val_true_de = float(((model.head(zt).squeeze(-1) * e_sd + e_mu) - val_eq).abs().mean())
        mse = lambda a, b_: float(((a - b_) ** 2).mean())
        zero = max(mse(torch.zeros_like(zt), zt), 1e-8)
        ep_sec = time.time() - ep_t0
        rec = {k: x / nb for k, x in agg.items()}
        rec.update({
            "epoch": ep,
            "val_rel_mse_vs_mean": mse(zh, zt) / zero,
            "val_copy_rel": mse(zn, zt) / zero,
            "val_true_z_dE_gap": val_true_de,
            "ep_sec": ep_sec,
            "sec": time.time() - t0,
        })
        hist.append(rec)
        print(
            f"[{args.tag}] ep {ep:2d} lat {rec['lat']:.3f} enhat {rec['en_hat']:.3f} anc {rec['anc_n']:.3f}/{rec['anc_t']:.3f} "
            f"z-std {rec['zstd']:.3f} | val rel-MSE {rec['val_rel_mse_vs_mean']:.3f} (copy {rec['val_copy_rel']:.3f}) "
            f"trueZ dE {val_true_de:.2f}eV | {ep_sec:.1f}s (tot {rec['sec']:.0f}s)",
            flush=True,
        )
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
    def all_embed(d: Data, bs: int = eval_bs):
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

    res = {
        "args": vars(args),
        "n_params": n_params,
        "epoch_sec_mean": float(np.mean([h["ep_sec"] for h in hist])),
        "total_sec": float(time.time() - t0),
        "history": hist,
        "best_val_rel_mse": best,
        "teacher_z_std_train": float(ztr.std(0).mean()),
        "regimes": {},
    }
    for gap in [float(g) for g in args.eval_gaps.split(",")]:
        q, n = pairs_gap(te, gap)
        zt, zn_t, zh = (x.cpu().numpy() for x in evaluate(te, q, n))
        preds = {"copy": zn_t, "mean": np.zeros_like(zt), "energy_prior": energy_prior(te.E[q]), "jepa": zh}
        err = {k: ((p - zt) ** 2).mean(1) for k, p in preds.items()}
        ka, kb = block_type_keys_cache(te, q), block_type_keys_cache(tr, n)
        near = np.array([replacements(a, b_) <= 1 for a, b_ in zip(ka, kb)])
        groups = te.parent[q]
        out = {
            "gap": gap,
            "n_pairs": int(len(q)),
            "median_abs_dE": float(np.median(np.abs(te.E[q] - tr.E[n]))),
            "frac_near_copy": float(near.mean()),
            "z_mse": {},
            "r2_vs_mean": {},
            "paired": {},
            "decode": {},
        }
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
                out["paired"][mname][f"jepa-{other}"] = {
                    "delta": float(dd[idx].mean()),
                    "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                }
        t_true = np.column_stack([te.E[q], te.N[q], te.K[q]])
        for k, p in preds.items():
            dec = probe(p)
            for mname, m in (("all", np.ones(len(q), bool)), ("novel", ~near)):
                if m.sum() < 20:
                    continue
                out["decode"].setdefault(k, {})[mname] = {
                    "mae_N": float(np.abs(dec[m, 1] - t_true[m, 1]).mean()),
                    "mae_K": float(np.abs(dec[m, 2] - t_true[m, 2]).mean()),
                    "head_energy_gap_eV": float(np.abs(head_e(p)[m] - te.E[q][m]).mean()),
                }
        dec_true = probe(zt)
        out["decode"]["true_z"] = {
            "all": {
                "mae_N": float(np.abs(dec_true[:, 1] - t_true[:, 1]).mean()),
                "mae_K": float(np.abs(dec_true[:, 2] - t_true[:, 2]).mean()),
                "head_energy_gap_eV": float(np.abs(head_e(zt) - te.E[q]).mean()),
            }
        }
        res["regimes"][f"gap{gap:g}"] = out
        print(f"\n=== [{args.tag}] gap>={gap:g} eV: {out['n_pairs']} test pairs, median |dE| {out['median_abs_dE']:.2f}, near-copy {out['frac_near_copy']:.2f} ===")
        for mname, v in out["z_mse"].items():
            print(
                f"[{mname}] z-MSE " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()) + "   R2 vs mean: "
                + "  ".join(f"{k} {x:+.3f}" for k, x in out["r2_vs_mean"][mname].items())
            )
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
