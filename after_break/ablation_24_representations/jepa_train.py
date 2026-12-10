#!/usr/bin/env python3
"""JEPA-style training: move a masked / corrupted neighbour embedding toward the true structure's.

* student encoder  : MPNN on the NEIGHBOUR structure (energy-nearest other-parent train frame,
                     or a random one among the nearest ``--rank-max``).
* teacher encoder  : EMA copy of the student on the TRUE (query) structure, no gradient.
* corruption       : a fraction ``--mask`` of the student's node states is replaced by a learned
                     mask token, Gaussian noise ``--noise`` (relative to the state std) is added.
* predictor        : MLP(corrupted pooled neighbour embedding, embedding of the DESIRED total energy
                     E_q) -> predicted teacher embedding. The only condition is E_q.
* losses           : latent  smooth-L1(z_hat, sg z_teacher)                       (alpha)
                     energy  (head(z_hat) - E_q)^2, the "reconstruction" is an energy gap (beta)
                     anchor  head(z_student(neighbour)) -> E_n and head(z_teacher) -> E_q  (gamma);
                             they keep the encoder grounded in real energies (no collapse).
* eval             : on unseen-parent val/test pairs in two neighbour regimes (nearest: |dE| ~ 0.03 eV;
                     offset: ranks 50-200, |dE| ~ eV) against copy, train mean and an energy-only prior;
                     z-MSE in the teacher space, decoded N / K (ridge probe on teacher z) and the
                     head-energy gap.

    python after_break/ablation_24_representations/jepa_train.py --cache-dir <rep_*.pt dir> --rep atom \
        --init-ckpt runs_seeds/atom_energy_s0.pt --mask 0.5 --noise 0.1 --out-dir runs_jepa --tag base
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
from models import ReprNet, mlp, scatter_sum  # noqa: E402
from reps import REPS, Data, collate, to_device  # noqa: E402
from train_repr import seed_all, topk_other_parent, unseen_mask  # noqa: E402

E_UNIT = 10.0  # eV; the energy loss is measured in units of 10 eV


def pool(levels, n_graph: int) -> torch.Tensor:
    parts = []
    for x, gi in levels:
        s = scatter_sum(x, gi, n_graph)
        cnt = scatter_sum(torch.ones(len(gi), 1, device=x.device), gi, n_graph).clamp(min=1)
        parts += [s / 10.0, s / cnt]
    return torch.cat(parts, 1)


class Jepa(nn.Module):
    def __init__(self, rep: str, hidden: int, mask: float, noise: float, init_ckpt: str = "", residual: bool = False,
                 student: nn.Module | None = None):
        super().__init__()
        self.student = student if student is not None else ReprNet(rep, hidden)
        if init_ckpt and student is None:
            ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
            assert ck["rep"] == rep and ck["hidden"] == hidden, "checkpoint rep/hidden mismatch"
            self.student.load_state_dict(ck["state_dict"])
        self.teacher = copy.deepcopy(self.student)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        d = self.student.out_dim
        self.d, self.mask, self.noise, self.residual = d, mask, noise, residual
        self.mask_tokens = nn.ParameterList([nn.Parameter(torch.zeros(hidden)) for _ in range(self.student.n_levels)])
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))
        self.register_buffer("stats_ready", torch.zeros(1))
        self.register_buffer("freqs", torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0]))
        self.cond = mlp(1 + 12, 128, 128)
        self.pred = nn.Sequential(nn.Linear(d + 128, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, d))
        self.head = mlp(d, 256, 1)

    # --- helpers
    def fourier(self, e_std: torch.Tensor) -> torch.Tensor:
        a = e_std[:, None] * self.freqs[None] * math.pi / 4.0
        return self.cond(torch.cat([e_std[:, None], torch.sin(a), torch.cos(a)], 1))

    def standardise(self, z):
        return (z - self.mu) / self.sd

    @torch.no_grad()
    def update_stats(self, z_t: torch.Tensor, m: float = 0.99):
        mu, sd = z_t.mean(0), z_t.std(0) + 1e-4
        if self.stats_ready.item() == 0:
            self.mu.copy_(mu)
            self.sd.copy_(sd)
            self.stats_ready.fill_(1.0)
        else:
            self.mu.mul_(m).add_((1 - m) * mu)
            self.sd.mul_(m).add_((1 - m) * sd)

    def corrupt(self, levels, mask: float, noise: float):
        out = []
        for (x, gi), tok in zip(levels, self.mask_tokens):
            if mask > 0:
                drop = torch.rand(len(x), device=x.device) < mask
                x = torch.where(drop[:, None], tok[None].expand_as(x), x)
            if noise > 0:
                x = x + noise * x.detach().std() * torch.randn_like(x)
            out.append((x, gi))
        return out

    @torch.no_grad()
    def teacher_embed(self, batch) -> torch.Tensor:
        self.teacher.eval()
        return pool(self.teacher.enc(batch), batch["n_graph"])

    def student_embed(self, batch, corrupt: bool, mask=None, noise=None):
        levels = self.student.enc(batch)
        z = pool(levels, batch["n_graph"])
        if not corrupt:
            return z, z
        zc = pool(self.corrupt(levels, self.mask if mask is None else mask, self.noise if noise is None else noise), batch["n_graph"])
        return z, zc

    def predict(self, z_nc_std: torch.Tensor, e_q_std: torch.Tensor) -> torch.Tensor:
        out = self.pred(torch.cat([z_nc_std, self.fourier(e_q_std)], 1))
        return z_nc_std + out if self.residual else out

    @torch.no_grad()
    def ema_update(self, m: float):
        for ps, pt in zip(self.student.parameters(), self.teacher.parameters()):
            pt.mul_(m).add_((1 - m) * ps.detach())


def energy_loss(head_out, e_true, e_mu, e_sd):
    """Huber on the energy gap in units of 10 eV."""
    pred = head_out.squeeze(-1) * e_sd + e_mu
    return F.huber_loss((pred - e_true) / E_UNIT, torch.zeros_like(pred), delta=1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--rep", default="atom", choices=list(REPS))
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--mask", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.99)
    ap.add_argument("--alpha", type=float, default=1.0, help="latent loss")
    ap.add_argument("--beta", type=float, default=1.0, help="energy loss on the predicted embedding")
    ap.add_argument("--gamma", type=float, default=1.0, help="anchor energy losses")
    ap.add_argument("--rank-max", type=int, default=5, help="train neighbour drawn among the nearest R other-parent frames")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--val-pairs", type=int, default=2000)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="run")
    ap.add_argument("--out-dir", default="runs_jepa")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    seed_all(args.seed)
    dev = torch.device(args.device)
    rng = np.random.default_rng(args.seed)
    c = Path(args.cache_dir)
    tr, va, te = (Data(c / f"rep_{s}.pt", max_frames=args.max_frames) for s in ("train", "val", "test"))
    e_mu, e_sd = float(tr.E.mean()), float(tr.E.std())
    parents = set(tr.parent.tolist())
    nbr_tr = topk_other_parent(tr.E, tr.parent, tr.E, tr.parent, args.rank_max)
    model = Jepa(args.rep, args.hidden, args.mask, args.noise, args.init_ckpt, args.residual).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    es = lambda e: torch.as_tensor((np.asarray(e) - e_mu) / e_sd, dtype=torch.float32, device=dev)

    def pairs_for(d: Data, lo: int, hi: int, seed: int):
        r = np.random.default_rng(seed)
        q = np.where(unseen_mask(d, parents))[0]
        top = topk_other_parent(d.E[q], d.parent[q], tr.E, tr.parent, max(hi, 1))
        n = top[:, 0] if hi == 1 else top[np.arange(len(q)), r.integers(lo, hi, size=len(q))]
        return q, n

    val_q, val_n = pairs_for(va, 0, 1, 0)
    if len(val_q) > args.val_pairs:
        keep = rng.choice(len(val_q), size=args.val_pairs, replace=False)
        val_q, val_n = val_q[keep], val_n[keep]

    @torch.no_grad()
    def evaluate(d: Data, q, n, bs=128):
        """Pooled outputs for pairs (q in d, n in train); returns dict of standardised arrays."""
        model.eval()
        zt, zn_t, zhat, ehat_true = [], [], [], []
        for s in range(0, len(q), bs):
            bq = to_device(collate(d, q[s : s + bs]), dev)
            bn = to_device(collate(tr, n[s : s + bs]), dev)
            z_t = model.standardise(model.teacher_embed(bq))
            z_nt = model.standardise(model.teacher_embed(bn))
            z_s, _ = model.student_embed(bn, corrupt=False)
            zh = model.predict(model.standardise(z_s), es(d.E[q[s : s + bs]]))
            zt.append(z_t)
            zn_t.append(z_nt)
            zhat.append(zh)
        return torch.cat(zt), torch.cat(zn_t), torch.cat(zhat)

    hist, best, best_state, bad = [], 1e9, None, 0
    t0 = time.time()
    tr_idx = np.arange(len(tr))
    for ep in range(args.epochs):
        model.train()
        model.teacher.eval()
        agg = {"lat": 0.0, "en_hat": 0.0, "anc_n": 0.0, "anc_t": 0.0, "zstd": 0.0}
        nb = 0
        for b in (rng.permutation(tr_idx)[s : s + args.batch] for s in range(0, len(tr_idx), args.batch)):
            n = nbr_tr[b, rng.integers(0, args.rank_max, size=len(b))]
            bq = to_device(collate(tr, b), dev)
            bn = to_device(collate(tr, n), dev)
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
        v_rel = mse(zh, zt) / max(mse(torch.zeros_like(zt), zt), 1e-8)
        rec = {k: x / nb for k, x in agg.items()}
        rec.update({"epoch": ep, "val_rel_mse_vs_mean": v_rel, "val_copy_rel": mse(zn, zt) / max(mse(torch.zeros_like(zt), zt), 1e-8),
                    "sec": time.time() - t0})
        hist.append(rec)
        print(f"[{args.tag}] ep {ep:2d} lat {rec['lat']:.3f} enhat {rec['en_hat']:.3f} anc {rec['anc_n']:.3f}/{rec['anc_t']:.3f} "
              f"z-std {rec['zstd']:.3f} | val rel-MSE {v_rel:.3f} (copy {rec['val_copy_rel']:.3f}) {rec['sec']:.0f}s", flush=True)
        if v_rel < best - 1e-4:
            best, bad = v_rel, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= args.patience:
                break
    model.load_state_dict(best_state)

    # ------------------------------------------------------------------ final evaluation
    model.eval()

    @torch.no_grad()
    def all_embed(d: Data, bs=128):
        return torch.cat([model.standardise(model.teacher_embed(to_device(collate(d, np.arange(s, min(s + bs, len(d)))), dev)))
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
    for regime, (lo, hi) in (("nearest", (0, 1)), ("offset", (50, 200))):
        q, n = pairs_for(te, lo, hi, 1)
        zt, zn_t, zh = (x.cpu().numpy() for x in evaluate(te, q, n))
        preds = {"copy": zn_t, "mean": np.zeros_like(zt), "energy_prior": energy_prior(te.E[q]), "jepa": zh}
        err = {k: ((p - zt) ** 2).mean(1) for k, p in preds.items()}
        ka, kb = block_type_keys_cache(te, q), block_type_keys_cache(tr, n)
        near = np.array([replacements(a, b_) <= 1 for a, b_ in zip(ka, kb)])
        groups = te.parent[q]
        out = {"n_pairs": int(len(q)), "median_abs_dE": float(np.median(np.abs(te.E[q] - tr.E[n]))), "frac_near_copy": float(near.mean()),
               "z_mse": {}, "r2_vs_mean": {}, "paired": {}, "decode": {}}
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
        res["regimes"][regime] = out
        print(f"\n=== [{args.tag}] regime {regime}: {out['n_pairs']} test pairs, median |dE| {out['median_abs_dE']:.3f}, near-copy {out['frac_near_copy']:.2f} ===")
        for mname, v in out["z_mse"].items():
            print(f"[{mname}] z-MSE " + "  ".join(f"{k} {x:.3f}" for k, x in v.items()) + "   R2 vs mean: " +
                  "  ".join(f"{k} {x:+.3f}" for k, x in out["r2_vs_mean"][mname].items()))
            for k, p in out["paired"][mname].items():
                print(f"      {k:20s} {p['delta']:+.3f} [{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}]")
        for k, v in out["decode"].items():
            a = v.get("all")
            print(f"   decode {k:13s} N MAE {a['mae_N']:.2f}  K MAE {a['mae_K']:.2f}  head-energy gap {a['head_energy_gap_eV']:.2f} eV")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.out_dir) / f"{args.tag}.json").write_text(json.dumps(res, indent=2, default=float))
    print(f"wrote {Path(args.out_dir) / (args.tag + '.json')}")


if __name__ == "__main__":
    main()
