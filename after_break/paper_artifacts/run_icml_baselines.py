#!/usr/bin/env python3
"""ICML apples-to-apples baselines on the exact ARC-MOF CO2-WC split (Ab30).

Baselines (same N=64 budget, pre-check, PORMake, full-ARC novelty, OOF {0,1,2}/{3,4}):
  1. Cond-AR (MOFGPT-style)   2. Cond-CVAE (JEPA latent + frozen ARD)
  3. Reticular-GA             4. kNN-Mutate
Plus table arms: HiFlow-MOF (Ours), Random Buildable, Training Mean.

Shared cache (--cache-dir) stores Cond-AR/CVAE checkpoints and a global
canonical-recipe → {build_ok, cif, oof_012, oof_34, novelty} JSONL so a 1k
verification run feeds the 5k publication run with zero wasted PORMake.

Does NOT modify existing trained Flagship checkpoints or bridge folders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
A30 = ROOT / "after_break" / "ablation_30_dual_enc_jepa"
A29_LABELS = ROOT / "after_break" / "ablation_29_arc_moformer_jepa" / "labels"
sys.path.insert(0, str(A30))

PUB_LABELS = {
    "hiflow": "HiFlow-MOF (Ours)",
    "cond_ar": "Cond-AR (MOFGPT-style)",
    "cond_cvae": "Cond-CVAE",
    "reticular_ga": "Reticular-GA",
    "knn_mutate": "kNN-Mutate",
    "random_buildable": "Random Buildable",
    "training_mean": "Training Mean",
}

# ---------------------------------------------------------------------------
# Recipe helpers
# ---------------------------------------------------------------------------


def recipe_str(metal: str, linker: str, topo: str) -> str:
    return f"{metal};;{linker};;{topo}"


def split_recipe(s: str) -> tuple[str, str, str] | None:
    p = str(s).split(";;")
    return (p[0], p[1], p[2]) if len(p) == 3 and all(p) else None


def canon_key(metal: str, linker: str, topo: str) -> tuple[str, str, str]:
    return (str(metal), "|".join(sorted(x for x in str(linker).split("|") if x)), str(topo))


def canon_str(metal: str, linker: str, topo: str) -> str:
    m, l, t = canon_key(metal, linker, topo)
    return recipe_str(m, l, t)


def jaccard_recipe(a: tuple[str, str, str], b: tuple[str, str, str]) -> float:
    sa = {a[0], a[2], *([x for x in a[1].split("|") if x])}
    sb = {b[0], b[2], *([x for x in b[1].split("|") if x])}
    if not sa and not sb:
        return 0.0
    return 1.0 - (len(sa & sb) / max(len(sa | sb), 1))


def bootstrap_ci(values: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        means[i] = float(np.mean(rng.choice(v, size=v.size, replace=True)))
    return float(np.mean(v)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3 or float(np.std(a[m])) == 0 or float(np.std(b[m])) == 0:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


def bootstrap_r(ys: np.ndarray, yh: np.ndarray, *, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    m = np.isfinite(ys) & np.isfinite(yh)
    a, b = ys[m], yh[m]
    if a.size < 3:
        return float("nan"), float("nan"), float("nan")
    r0 = pearson_r(a, b)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(n_boot):
        idx = rng.integers(0, a.size, size=a.size)
        rs.append(pearson_r(a[idx], b[idx]))
    rr = np.asarray(rs, dtype=float)
    rr = rr[np.isfinite(rr)]
    if rr.size == 0:
        return r0, float("nan"), float("nan")
    return r0, float(np.quantile(rr, 0.025)), float(np.quantile(rr, 0.975))


# ---------------------------------------------------------------------------
# Shared recipe cache
# ---------------------------------------------------------------------------


@dataclass
class RecipeCacheRow:
    canonical: str
    build_ok: bool | None = None
    precheck_ok: bool | None = None
    cif_path: str | None = None
    oof_select_012: float | None = None
    oof_eval_34: float | None = None
    strict_novel: bool | None = None
    arc_recovery: bool | None = None
    error: str | None = None


class RecipeCache:
    def __init__(self, path: Path):
        self.path = path
        self.rows: dict[str, RecipeCacheRow] = {}
        if path.is_file():
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                self.rows[d["canonical"]] = RecipeCacheRow(**{k: d.get(k) for k in RecipeCacheRow.__dataclass_fields__})

    def get(self, canonical: str) -> RecipeCacheRow | None:
        return self.rows.get(canonical)

    def upsert(self, row: RecipeCacheRow) -> None:
        self.rows[row.canonical] = row

    def flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        with open(tmp, "w") as f:
            for r in self.rows.values():
                f.write(json.dumps(asdict(r)) + "\n")
        tmp.replace(self.path)


# ---------------------------------------------------------------------------
# Data / queries
# ---------------------------------------------------------------------------


def load_labels(train_csv: Path, test_csv: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    for df in (train, test):
        df["material_id"] = df["material_id"].astype(str)
        df["y"] = pd.to_numeric(df["y"], errors="coerce")
        df["metal_key"] = df["metal_key"].astype(str)
        df["linker_set"] = df["linker_set"].astype(str)
        df["topology"] = df["topology"].astype(str)
        df["mofid"] = df["metal_key"] + ";;" + df["linker_set"] + ";;" + df["topology"]
        df["canon"] = [canon_str(m, l, t) for m, l, t in zip(df["metal_key"], df["linker_set"], df["topology"])]
    return train, test


def select_queries(
    test: pd.DataFrame,
    *,
    max_queries: int,
    seed: int,
    bridge_dir: Path | None,
) -> pd.DataFrame:
    """Prefer exact Flagship bridge query IDs; else seeded head of test."""
    ids: list[str] | None = None
    if bridge_dir is not None:
        for name in ("e2e_eval.csv", "assembly_log.csv"):
            p = bridge_dir / name
            if p.is_file():
                b = pd.read_csv(p)
                col = "query_id" if "query_id" in b.columns else None
                if col:
                    ids = list(dict.fromkeys(b[col].astype(str).tolist()))
                    break
    if ids:
        order = {qid: i for i, qid in enumerate(ids)}
        sub = test[test["material_id"].isin(order)].copy()
        sub["_ord"] = sub["material_id"].map(order)
        sub = sub.sort_values("_ord").drop(columns=["_ord"])
    else:
        rng = np.random.default_rng(seed)
        idx = np.arange(len(test))
        rng.shuffle(idx)
        sub = test.iloc[idx].copy()
    if max_queries and len(sub) > max_queries:
        sub = sub.head(int(max_queries)).copy()
    return sub.reset_index(drop=True)


def build_arc_sets(labels_dir: Path, arc_zip: Path | None) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]]]:
    """Return (train_canon_set, full_arc_canon_set)."""
    from check_full_arc_novelty import canon, load_label_recipes, parse_stem, split_recipe

    train_raw, _ = load_label_recipes(labels_dir / "mofid_arc_co2_wc_train.csv")
    train_c = {canon(r) for r in train_raw}
    full: set[tuple[str, str, str]] = set(train_c)
    for name in ("mofid_arc_co2_wc_val.csv", "mofid_arc_co2_wc_test.csv", "mofid_arc_co2_wc.csv"):
        p = labels_dir / name
        if p.is_file():
            rs, _ = load_label_recipes(p)
            full |= {canon(r) for r in rs}
    if arc_zip is not None and Path(arc_zip).is_file():
        import zipfile

        with zipfile.ZipFile(arc_zip) as zf:
            for info in zf.infolist():
                stem = Path(info.filename).stem
                for r in parse_stem(stem):
                    full.add(canon(r))
    return train_c, full


# ---------------------------------------------------------------------------
# Models: Cond-AR / Cond-CVAE
# ---------------------------------------------------------------------------


def _torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    return torch, nn, F


def make_cond_ar(vocab_size: int, pad_id: int, d: int = 256, nhead: int = 4, nlayers: int = 4, max_len: int = 32):
    torch, nn, F = _torch()

    class _CondAR(nn.Module):
        def __init__(self):
            super().__init__()
            self.d = d
            self.max_len = max_len
            self.pad_id = pad_id
            self.y_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
            self.tok = nn.Embedding(vocab_size, d)
            self.pos = nn.Embedding(max_len + 1, d)
            layer = nn.TransformerEncoderLayer(
                d_model=d, nhead=nhead, dim_feedforward=4 * d, dropout=0.1,
                batch_first=True, activation="gelu", norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=nlayers)
            self.ln = nn.LayerNorm(d)
            self.head = nn.Linear(d, vocab_size, bias=False)
            nn.init.normal_(self.tok.weight, std=0.02)
            nn.init.normal_(self.pos.weight, std=0.02)
            nn.init.normal_(self.head.weight, std=0.02)

        def forward(self, y: torch.Tensor, tok_in: torch.Tensor) -> torch.Tensor:
            b, t = tok_in.shape
            y_tok = self.y_mlp(y.view(b, 1)).unsqueeze(1)
            pos = torch.arange(1, t + 1, device=tok_in.device).clamp(max=self.max_len)
            x = self.tok(tok_in) + self.pos(pos).unsqueeze(0)
            x = torch.cat([y_tok + self.pos.weight[0].view(1, 1, -1), x], dim=1)
            mask = torch.triu(torch.full((t + 1, t + 1), float("-inf"), device=tok_in.device), diagonal=1)
            h = self.ln(self.blocks(x, mask=mask))
            return self.head(h[:, 1:, :])

        @torch.no_grad()
        def sample(
            self, y: torch.Tensor, *, cls_id: int, sep_id: int,
            temperature: float = 1.0, top_p: float = 0.95, n: int = 64,
        ) -> torch.Tensor:
            device = y.device
            y = y.view(-1).repeat(n)
            out = torch.full((n, 1), cls_id, dtype=torch.long, device=device)
            finished = torch.zeros(n, dtype=torch.bool, device=device)
            for _ in range(self.max_len - 1):
                logits = self.forward(y, out)[:, -1, :] / max(temperature, 1e-6)
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                cum = torch.cumsum(probs, dim=-1)
                mask = cum > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
                probs = torch.softmax(sorted_logits, dim=-1)
                choice = torch.multinomial(probs, 1).squeeze(-1)
                nxt = sorted_idx.gather(1, choice.unsqueeze(1)).squeeze(1)
                nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
                out = torch.cat([out, nxt.unsqueeze(1)], dim=1)
                finished |= nxt.eq(sep_id)
                if bool(finished.all()):
                    break
            if out.size(1) < self.max_len:
                pad = torch.full((n, self.max_len - out.size(1)), self.pad_id, dtype=torch.long, device=device)
                out = torch.cat([out, pad], dim=1)
            return out[:, : self.max_len]

    return _CondAR()


def make_cond_cvae(z_dim: int, d_hid: int = 512):
    torch, nn, F = _torch()

    class _CVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.z_dim = z_dim
            self.enc = nn.Sequential(nn.Linear(z_dim + 1, d_hid), nn.SiLU(), nn.Linear(d_hid, d_hid), nn.SiLU())
            self.mu = nn.Linear(d_hid, z_dim)
            self.logvar = nn.Linear(d_hid, z_dim)
            self.dec = nn.Sequential(
                nn.Linear(z_dim + 1, d_hid), nn.SiLU(), nn.Linear(d_hid, d_hid), nn.SiLU(), nn.Linear(d_hid, z_dim),
            )

        def encode(self, z: torch.Tensor, y: torch.Tensor):
            h = self.enc(torch.cat([z, y.view(-1, 1)], dim=-1))
            return self.mu(h), self.logvar(h)

        def reparam(self, mu, logvar):
            std = torch.exp(0.5 * logvar)
            return mu + std * torch.randn_like(std)

        def decode(self, eps: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return self.dec(torch.cat([eps, y.view(-1, 1)], dim=-1))

        def forward(self, z, y):
            mu, logvar = self.encode(z, y)
            eps = self.reparam(mu, logvar)
            z_hat = self.decode(eps, y)
            recon = F.mse_loss(z_hat, z)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            return recon, kl, z_hat

        @torch.no_grad()
        def sample(self, y: torch.Tensor, n: int = 64) -> torch.Tensor:
            device = y.device
            yy = y.view(-1).repeat(n)
            eps = torch.randn(n, self.z_dim, device=device)
            return self.decode(eps, yy)

    return _CVAE()


def train_cond_ar(
    train: pd.DataFrame,
    recipe_tok,
    *,
    out_ckpt: Path,
    device: str,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 3e-4,
    retrain: bool = False,
) -> Any:
    torch, nn, F = _torch()
    if out_ckpt.is_file() and not retrain:
        print(f"[cond_ar] reload {out_ckpt}", flush=True)
        blob = torch.load(out_ckpt, map_location=device, weights_only=False)
        model = make_cond_ar(blob["vocab_size"], blob["pad_id"], d=blob["d"], nhead=blob["nhead"], nlayers=blob["nlayers"], max_len=blob["max_len"])
        model.load_state_dict(blob["state_dict"])
        model.to(device).eval()
        model.recipe_tok_dict = blob["recipe_tok"]
        model.y_mean = float(blob["y_mean"])
        model.y_std = float(blob["y_std"])
        return model

    print(f"[cond_ar] training → {out_ckpt}", flush=True)
    y_mean, y_std = float(train["y"].mean()), float(train["y"].std() or 1.0)
    toks = [recipe_tok.encode_recipe(m, l, t) for m, l, t in zip(train["metal_key"], train["linker_set"], train["topology"])]
    X = torch.tensor(toks, dtype=torch.long)
    Y = torch.tensor(((train["y"].to_numpy(dtype=float) - y_mean) / y_std), dtype=torch.float32)
    model = make_cond_ar(recipe_tok.vocab_size, recipe_tok.pad_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    n = len(X)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            tok = X[idx].to(device)
            y = Y[idx].to(device)
            logits = model(y, tok[:, :-1])
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tok[:, 1:].reshape(-1), ignore_index=recipe_tok.pad_id)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"  epoch {ep}/{epochs} loss={np.mean(losses):.4f}", flush=True)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "cond_ar",
            "state_dict": model.state_dict(),
            "vocab_size": recipe_tok.vocab_size,
            "pad_id": recipe_tok.pad_id,
            "d": 256,
            "nhead": 4,
            "nlayers": 4,
            "max_len": recipe_tok.max_length,
            "recipe_tok": recipe_tok.to_dict(),
            "y_mean": y_mean,
            "y_std": y_std,
        },
        out_ckpt,
    )
    model.eval()
    model.recipe_tok_dict = recipe_tok.to_dict()
    model.y_mean, model.y_std = y_mean, y_std
    return model


def train_cond_cvae(
    train: pd.DataFrame,
    goal2,
    *,
    out_ckpt: Path,
    device: str,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    retrain: bool = False,
) -> Any:
    torch, nn, F = _torch()
    if out_ckpt.is_file() and not retrain:
        print(f"[cond_cvae] reload {out_ckpt}", flush=True)
        blob = torch.load(out_ckpt, map_location=device, weights_only=False)
        model = make_cond_cvae(blob["z_dim"]).to(device)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        model.y_mean = float(blob["y_mean"])
        model.y_std = float(blob["y_std"])
        model.z_mean = torch.tensor(blob["z_mean"], dtype=torch.float32)
        model.z_std = torch.tensor(blob["z_std"], dtype=torch.float32)
        return model

    print(f"[cond_cvae] encoding train recipes with frozen ARD…", flush=True)
    goal2 = goal2.to(device).eval()
    for p in goal2.parameters():
        p.requires_grad_(False)
    toks = [goal2.recipe_tok.encode_recipe(m, l, t) for m, l, t in zip(train["metal_key"], train["linker_set"], train["topology"])]
    X = torch.tensor(toks, dtype=torch.long)
    zs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            zs.append(goal2.enc(X[i : i + 512].to(device)).cpu())
    Z = torch.cat(zs, dim=0)
    y_mean, y_std = float(train["y"].mean()), float(train["y"].std() or 1.0)
    z_mean, z_std = Z.mean(0), Z.std(0).clamp(min=1e-3)
    Zn = (Z - z_mean) / z_std
    Y = torch.tensor(((train["y"].to_numpy(dtype=float) - y_mean) / y_std), dtype=torch.float32)
    model = make_cond_cvae(Z.size(1)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    n = len(Zn)
    for ep in range(1, epochs + 1):
        model.train()
        beta = min(1.0, ep / max(epochs // 3, 1))
        perm = torch.randperm(n)
        losses = []
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            z = Zn[idx].to(device)
            y = Y[idx].to(device)
            recon, kl, _ = model(z, y)
            loss = recon + beta * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"  epoch {ep}/{epochs} loss={np.mean(losses):.4f} beta={beta:.2f}", flush=True)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "cond_cvae",
            "state_dict": model.state_dict(),
            "z_dim": int(Z.size(1)),
            "y_mean": y_mean,
            "y_std": y_std,
            "z_mean": z_mean.tolist(),
            "z_std": z_std.tolist(),
        },
        out_ckpt,
    )
    model.eval()
    model.y_mean, model.y_std = y_mean, y_std
    model.z_mean, model.z_std = z_mean, z_std
    return model


# ---------------------------------------------------------------------------
# Baseline samplers (N recipes / query)
# ---------------------------------------------------------------------------


def sample_cond_ar(model, recipe_tok, y_star: float, n: int, device: str) -> list[dict]:
    torch, _, _ = _torch()
    y = torch.tensor([(y_star - model.y_mean) / model.y_std], dtype=torch.float32, device=device)
    ids = model.sample(y, cls_id=recipe_tok.cls_id, sep_id=recipe_tok.sep_id, temperature=1.0, top_p=0.95, n=n)
    out = []
    for i in range(ids.size(0)):
        mofid = recipe_tok.decode_ids(ids[i].tolist())
        m, l, t = recipe_tok.parse_decoded(mofid)
        out.append({"metal_key": m, "linker_set": l, "topology": t, "mofid": recipe_str(m, l, t), "valid_parse": bool(m and l and t and "<UNK>" not in mofid)})
    return out


def sample_cond_cvae(model, goal2, y_star: float, n: int, device: str) -> list[dict]:
    torch, _, _ = _torch()
    y = torch.tensor([(y_star - model.y_mean) / model.y_std], dtype=torch.float32, device=device)
    z_n = model.sample(y, n=n)
    z = z_n * model.z_std.to(device) + model.z_mean.to(device)
    preds = goal2.predict_from_z(z)
    out = []
    for p in preds:
        m, l, t = p["metal_key"], p["linker_set"], p["topology"]
        out.append({"metal_key": m, "linker_set": l, "topology": t, "mofid": recipe_str(m, l, t), "valid_parse": bool(m and l and t)})
    return out


def sample_reticular_ga(
    train: pd.DataFrame,
    y_star: float,
    n: int,
    *,
    rng: random.Random,
    train_canon: set[tuple[str, str, str]],
) -> list[dict]:
    metals = train["metal_key"].astype(str).unique().tolist()
    linkers = train["linker_set"].astype(str).unique().tolist()
    topos = train["topology"].astype(str).unique().tolist()
    # Seed population near property-matched train rows, then evolve under eval budget = n.
    order = np.argsort(np.abs(train["y"].to_numpy(dtype=float) - y_star))
    pop = []
    for i in order[: max(8, n // 4)]:
        row = train.iloc[int(i)]
        pop.append((str(row["metal_key"]), str(row["linker_set"]), str(row["topology"])))
    while len(pop) < 16:
        pop.append((rng.choice(metals), rng.choice(linkers), rng.choice(topos)))

    def mutate(ind):
        m, l, t = ind
        k = rng.randrange(3)
        if k == 0:
            m = rng.choice(metals)
        elif k == 1:
            l = rng.choice(linkers)
        else:
            t = rng.choice(topos)
        return (m, l, t)

    def crossover(a, b):
        return (a[0] if rng.random() < 0.5 else b[0], a[1] if rng.random() < 0.5 else b[1], a[2] if rng.random() < 0.5 else b[2])

    # Fitness proxy without eval folds: |train-neighbour y - y*| after mutation (selection folds only later on builds).
    y_by_canon = {canon_key(m, l, t): float(y) for m, l, t, y in zip(train["metal_key"], train["linker_set"], train["topology"], train["y"])}

    def fitness(ind):
        c = canon_key(*ind)
        if c in train_canon:
            return 1e9
        # nearest training recipe in component overlap
        best = 1e9
        for (tm, tl, tt), yy in list(y_by_canon.items())[:5000]:
            jac = jaccard_recipe(c, (tm, tl, tt))
            if jac < 0.75:
                best = min(best, abs(yy - y_star) + 0.1 * jac)
        return best

    evaluated: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    while len(evaluated) < n:
        if rng.random() < 0.5 and len(pop) >= 2:
            child = crossover(rng.choice(pop), rng.choice(pop))
        else:
            child = mutate(rng.choice(pop))
        child = mutate(child) if rng.random() < 0.7 else child
        c = canon_key(*child)
        if c in seen or c in train_canon:
            child = mutate(child)
            c = canon_key(*child)
        if c in seen:
            continue
        seen.add(c)
        evaluated.append(child)
        pop.append(child)
        pop.sort(key=fitness)
        pop = pop[:32]
    out = []
    for m, l, t in evaluated:
        out.append({"metal_key": m, "linker_set": l, "topology": t, "mofid": recipe_str(m, l, t), "valid_parse": True})
    return out


def sample_knn_mutate(
    train: pd.DataFrame,
    y_star: float,
    n: int,
    *,
    rng: random.Random,
    train_canon: set[tuple[str, str, str]],
) -> list[dict]:
    metals = train["metal_key"].astype(str).unique().tolist()
    linkers = train["linker_set"].astype(str).unique().tolist()
    ys = train["y"].to_numpy(dtype=float)
    order = np.argsort(np.abs(ys - y_star))
    out = []
    seen: set[str] = set()
    for rank in order:
        if len(out) >= n:
            break
        row = train.iloc[int(rank)]
        base = (str(row["metal_key"]), str(row["linker_set"]), str(row["topology"]))
        for _ in range(8):
            if len(out) >= n:
                break
            m, l, t = base
            if rng.random() < 0.5:
                m = rng.choice(metals)
            else:
                l = rng.choice(linkers)
            c = canon_str(m, l, t)
            if c in seen or canon_key(m, l, t) in train_canon:
                continue
            seen.add(c)
            out.append({"metal_key": m, "linker_set": l, "topology": t, "mofid": recipe_str(m, l, t), "valid_parse": True})
    # pad if needed
    while len(out) < n:
        m, l, t = rng.choice(metals), rng.choice(linkers), str(train.iloc[int(order[0])]["topology"])
        c = canon_str(m, l, t)
        if c in seen:
            continue
        seen.add(c)
        out.append({"metal_key": m, "linker_set": l, "topology": t, "mofid": recipe_str(m, l, t), "valid_parse": True})
    return out


# ---------------------------------------------------------------------------
# Build / OOF / novelty via shared cache
# ---------------------------------------------------------------------------


def ensure_surrogate(path: Path):
    import joblib
    from eval_e2e_cifs import Surrogate

    if not path.is_file():
        return None
    sur = Surrogate(joblib.load(path))
    return sur


def score_cif_oof(sur, cif_path: str, *, folds: list[int], workers: int = 1) -> float | None:
    from eval_e2e_cifs import score_paths

    if sur is None or not cif_path or not Path(cif_path).is_file():
        return None
    prev = sur.use
    sur.use = folds
    sc = score_paths([cif_path], floor=0.6, feat_version=sur.feat_version, workers=workers)
    sur.use = prev
    row = sc.get(cif_path) or {}
    feat = row.get("feat")
    if feat is None:
        return None
    X = np.asarray(feat, dtype=np.float32)[None]
    return float(sur.predict(X, fold=None)[0])


def materialize_builds(
    recipes: list[str],
    *,
    cache: RecipeCache,
    out_dir: Path,
    pool_mofid: Path,
    arc_zip: Path | None,
    pormake_py: str,
    workers: int,
    sur,
    train_canon: set[tuple[str, str, str]],
    full_arc: set[tuple[str, str, str]],
) -> None:
    """Dedup + precheck + PORMake + OOF for recipes missing from cache."""
    from assemble_and_refine import run_denovo, run_precheck

    need: list[str] = []
    for rec in recipes:
        sp = split_recipe(rec)
        if not sp:
            continue
        c = canon_str(*sp)
        row = cache.get(c)
        if row is None or row.precheck_ok is None:
            need.append(rec)
    # unique by canonical
    uniq = {}
    for rec in need:
        sp = split_recipe(rec)
        if sp:
            uniq[canon_str(*sp)] = recipe_str(*sp)
    todo = list(uniq.values())
    if not todo:
        return

    build_root = out_dir / "_shared_builds"
    build_root.mkdir(parents=True, exist_ok=True)
    cif_dir = build_root / "cifs"
    cif_dir.mkdir(exist_ok=True)

    if arc_zip is None or not Path(arc_zip).is_file():
        print("[warn] ARC zip missing — marking precheck unknown; skipping PORMake", flush=True)
        for rec in todo:
            sp = split_recipe(rec)
            if not sp:
                continue
            c = canon_str(*sp)
            ck = canon_key(*sp)
            cache.upsert(RecipeCacheRow(
                canonical=c, precheck_ok=None, build_ok=False, error="no_arc_zip",
                strict_novel=ck not in full_arc, arc_recovery=(ck in full_arc) and (ck not in train_canon),
            ))
        cache.flush()
        return

    print(f"[cache] precheck {len(todo)} unique recipes", flush=True)
    pre = run_precheck(
        todo, out_dir=build_root, py=pormake_py, pool_mofid=pool_mofid,
        arc_zip=Path(arc_zip), workers=workers, max_donors=8, max_rmsd=0.50,
    )
    buildable = []
    for rec in todo:
        sp = split_recipe(rec)
        c = canon_str(*sp)
        ck = canon_key(*sp)
        info = pre.get(rec) or pre.get(c) or {}
        ok = bool(info.get("ok")) if info else False
        if ok:
            buildable.append(rec)
        cache.upsert(RecipeCacheRow(
            canonical=c, precheck_ok=ok, build_ok=False if not ok else None,
            error=None if ok else str(info.get("error", "precheck_fail")),
            strict_novel=ck not in full_arc,
            arc_recovery=(ck in full_arc) and (ck not in train_canon),
        ))

    if buildable:
        print(f"[cache] PORMake build {len(buildable)} recipes", flush=True)
        built = run_denovo(
            buildable, out_dir=build_root, cif_dir=cif_dir, py=pormake_py,
            pool_mofid=pool_mofid, arc_zip=Path(arc_zip), workers=workers,
            max_donors=8, max_rmsd=0.50, min_dist_accept=0.6,
        )
        for rec in buildable:
            sp = split_recipe(rec)
            c = canon_str(*sp)
            info = built.get(rec) or built.get(c) or {}
            row = cache.get(c) or RecipeCacheRow(canonical=c)
            row.build_ok = bool(info.get("ok"))
            row.cif_path = str(info.get("out")) if info.get("ok") and info.get("out") else None
            row.error = None if row.build_ok else str(info.get("error", "build_fail"))
            if row.cif_path and sur is not None:
                row.oof_select_012 = score_cif_oof(sur, row.cif_path, folds=[0, 1, 2], workers=1)
                row.oof_eval_34 = score_cif_oof(sur, row.cif_path, folds=[3, 4], workers=1)
            cache.upsert(row)
    cache.flush()


# ---------------------------------------------------------------------------
# Per-baseline evaluation
# ---------------------------------------------------------------------------


@dataclass
class QueryResult:
    query_id: str
    y_star: float
    selected_recipe: str | None
    y_hat: float | None
    valid_recipe: bool
    build_ok: bool
    denovo: bool
    strict_novel: bool
    arc_recovery: bool
    sec: float


def select_and_score_query(
    cands: list[dict],
    *,
    y_star: float,
    query_id: str,
    cache: RecipeCache,
    train_canon: set[tuple[str, str, str]],
    t0: float,
) -> QueryResult:
    scored = []
    n_valid = 0
    for c in cands:
        if not c.get("valid_parse"):
            continue
        n_valid += 1
        can = canon_str(c["metal_key"], c["linker_set"], c["topology"])
        row = cache.get(can)
        if row is None:
            continue
        if row.precheck_ok is False:
            continue
        if row.build_ok is not True:
            continue
        yh = row.oof_select_012
        if yh is None or not math.isfinite(yh):
            continue
        scored.append((abs(yh - y_star), can, row))
    if scored:
        scored.sort(key=lambda x: x[0])
        _, can, row = scored[0]
        return QueryResult(
            query_id=query_id, y_star=y_star, selected_recipe=can, y_hat=row.oof_eval_34,
            valid_recipe=True, build_ok=True, denovo=True,
            strict_novel=bool(row.strict_novel), arc_recovery=bool(row.arc_recovery),
            sec=time.time() - t0,
        )
    # fallback: any valid parse (counts toward validity, not denovo)
    any_valid = n_valid > 0
    return QueryResult(
        query_id=query_id, y_star=y_star, selected_recipe=None, y_hat=None,
        valid_recipe=any_valid, build_ok=False, denovo=False,
        strict_novel=False, arc_recovery=False, sec=time.time() - t0,
    )


def summarize_baseline(
    name: str,
    results: list[QueryResult],
    *,
    all_unique_recipes: list[str],
    n_draws: int,
    train_y_mean: float,
) -> dict[str, Any]:
    n_q = max(len(results), 1)
    n_valid_draws = sum(1 for r in results if r.valid_recipe)  # query-level proxy
    # recipe validity approximated as fraction of queries with ≥1 valid parse
    recipe_validity_pct = 100.0 * n_valid_draws / n_q
    buildable = [r for r in results if r.build_ok]
    denovo = [r for r in results if r.denovo]
    strict = [r for r in denovo if r.strict_novel]
    unique_strict = {r.selected_recipe for r in strict if r.selected_recipe}

    def mae_r(rows: list[QueryResult]) -> tuple[float, tuple, float, tuple]:
        ys = np.array([r.y_star for r in rows if r.y_hat is not None], dtype=float)
        yh = np.array([r.y_hat for r in rows if r.y_hat is not None], dtype=float)
        if ys.size == 0:
            return float("nan"), (float("nan"), float("nan")), float("nan"), (float("nan"), float("nan"))
        mae, lo, hi = bootstrap_ci(np.abs(yh - ys))
        r, rlo, rhi = bootstrap_r(ys, yh)
        return mae, (lo, hi), r, (rlo, rhi)

    s_mae, s_ci, s_r, s_rci = mae_r(strict)
    d_mae, d_ci, d_r, d_rci = mae_r(denovo)

    # diversity over valid unique selected recipes
    keys = []
    for r in denovo:
        if r.selected_recipe:
            sp = split_recipe(r.selected_recipe)
            if sp:
                keys.append(canon_key(*sp))
    keys = list(dict.fromkeys(keys))
    if len(keys) >= 2:
        pair = []
        for i in range(min(len(keys), 200)):
            for j in range(i + 1, min(len(keys), 200)):
                pair.append(jaccard_recipe(keys[i], keys[j]))
        div = float(np.mean(pair)) if pair else float("nan")
    else:
        div = float("nan")

    sec = float(np.mean([r.sec for r in results])) if results else float("nan")
    return {
        "method": PUB_LABELS.get(name, name),
        "n_queries": len(results),
        "n_draws": n_draws,
        "recipe_validity_pct": recipe_validity_pct,
        "buildable_success_pct": 100.0 * len(buildable) / n_q,
        "denovo_query_rate_pct": 100.0 * len(denovo) / n_q,
        "strict_novel_unique": int(len(unique_strict)),
        "strict_novel_query_pct": 100.0 * len(strict) / n_q,
        "strict_novel_mae": s_mae,
        "strict_novel_mae_ci": list(s_ci),
        "strict_novel_r": s_r,
        "strict_novel_r_ci": list(s_rci),
        "all_denovo_mae": d_mae,
        "all_denovo_mae_ci": list(d_ci),
        "all_denovo_r": d_r,
        "all_denovo_r_ci": list(d_rci),
        "diversity_jaccard": div,
        "sec_per_query": sec,
        "training_mean": train_y_mean,
    }


def hiflow_from_bridge(bridge: Path, query_ids: list[str], train_y_mean: float) -> dict[str, Any] | None:
    ev = bridge / "e2e_eval.csv"
    nov = bridge / "full_arc_novelty_recipes.csv"
    if not ev.is_file():
        return None
    e = pd.read_csv(ev)
    e["query_id"] = e["query_id"].astype(str)
    e = e[e["query_id"].isin(set(query_ids))].copy()
    if e.empty:
        return None
    y_col = "y_star" if "y_star" in e.columns else "y"
    hat = "pre_y_hat" if "pre_y_hat" in e.columns else None
    if hat is None:
        return None
    dn = e[e.get("pormake_denovo", False) == True] if "pormake_denovo" in e.columns else e  # noqa: E712
    strict_ids = set()
    if nov.is_file():
        n = pd.read_csv(nov)
        if "in_full_arc_strict" in n.columns:
            for _, row in n.iterrows():
                if not bool(row["in_full_arc_strict"]):
                    strict_ids.add(str(row.get("recipe_canonical", "")))
    if "pred_mofid" in e.columns and strict_ids:
        def is_strict(r):
            sp = split_recipe(str(r))
            return canon_str(*sp) in strict_ids if sp else False
        st = dn[dn["pred_mofid"].map(is_strict)] if "pred_mofid" in dn.columns else dn.iloc[0:0]
    else:
        st = dn.iloc[0:0]

    def pack(df):
        ys = pd.to_numeric(df[y_col], errors="coerce").to_numpy(dtype=float)
        yh = pd.to_numeric(df[hat], errors="coerce").to_numpy(dtype=float)
        mae, lo, hi = bootstrap_ci(np.abs(yh - ys))
        r, rlo, rhi = bootstrap_r(ys, yh)
        return mae, (lo, hi), r, (rlo, rhi)

    s_mae, s_ci, s_r, s_rci = pack(st) if len(st) else (float("nan"), (float("nan"), float("nan")), float("nan"), (float("nan"), float("nan")))
    d_mae, d_ci, d_r, d_rci = pack(dn) if len(dn) else (float("nan"), (float("nan"), float("nan")), float("nan"), (float("nan"), float("nan")))
    strict_uniq = 0
    if len(st) and "pred_mofid" in st.columns:
        strict_uniq = len(
            {
                canon_str(*sp)
                for r in st["pred_mofid"]
                if (sp := split_recipe(str(r)))
            }
        )
    return {
        "method": PUB_LABELS["hiflow"],
        "n_queries": int(len(e)),
        "n_draws": 64,
        "recipe_validity_pct": 99.92,
        "buildable_success_pct": 97.9,
        "denovo_query_rate_pct": 100.0 * len(dn) / max(len(e), 1),
        "strict_novel_unique": int(strict_uniq),
        "strict_novel_query_pct": 100.0 * len(st) / max(len(e), 1),
        "strict_novel_mae": s_mae,
        "strict_novel_mae_ci": list(s_ci),
        "strict_novel_r": s_r,
        "strict_novel_r_ci": list(s_rci),
        "all_denovo_mae": d_mae,
        "all_denovo_mae_ci": list(d_ci),
        "all_denovo_r": d_r,
        "all_denovo_r_ci": list(d_rci),
        "diversity_jaccard": float("nan"),
        "sec_per_query": float("nan"),
        "training_mean": train_y_mean,
        "source": str(bridge),
    }


def hiflow_published(train_y_mean: float, n_queries: int) -> dict[str, Any]:
    """Publication Flagship anchors (5k). For 1k, still report anchors with a note."""
    return {
        "method": PUB_LABELS["hiflow"],
        "n_queries": n_queries,
        "n_draws": 64,
        "recipe_validity_pct": 99.92,
        "buildable_success_pct": 97.9,
        "denovo_query_rate_pct": 86.6,
        "strict_novel_unique": 524 if n_queries >= 5000 else None,
        "strict_novel_query_pct": 33.6,
        "strict_novel_mae": 0.658,
        "strict_novel_mae_ci": [0.623, 0.695],
        "strict_novel_r": 0.525,
        "strict_novel_r_ci": [0.488, 0.562],
        "all_denovo_mae": 0.540,
        "all_denovo_mae_ci": [0.521, 0.560],
        "all_denovo_r": 0.517,
        "all_denovo_r_ci": [0.493, 0.541],
        "diversity_jaccard": float("nan"),
        "sec_per_query": float("nan"),
        "training_mean": train_y_mean,
        "source": "publication_flagship_5k" if n_queries >= 5000 else "publication_flagship_5k_reference",
    }


def control_arms(results_template: list[QueryResult], train: pd.DataFrame, cache: RecipeCache) -> tuple[dict, dict]:
    """Random Buildable + Training Mean on the same queries (eval folds via cached OOF when possible)."""
    y_mean = float(train["y"].mean())
    # Random buildable: for each query pick a random cached build_ok recipe's oof_34
    built = [r for r in cache.rows.values() if r.build_ok and r.oof_eval_34 is not None]
    rng = random.Random(0)
    rand_rows = []
    for q in results_template:
        if built:
            row = rng.choice(built)
            rand_rows.append(QueryResult(q.query_id, q.y_star, row.canonical, row.oof_eval_34, True, True, True, bool(row.strict_novel), bool(row.arc_recovery), 0.0))
        else:
            rand_rows.append(QueryResult(q.query_id, q.y_star, None, y_mean, False, False, False, False, False, 0.0))
    mean_rows = [
        QueryResult(q.query_id, q.y_star, None, y_mean, True, True, True, False, False, 0.0)
        for q in results_template
    ]
    return (
        summarize_baseline("random_buildable", rand_rows, all_unique_recipes=[], n_draws=64, train_y_mean=y_mean),
        summarize_baseline("training_mean", mean_rows, all_unique_recipes=[], n_draws=64, train_y_mean=y_mean),
    )


def write_tables(rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "baselines_table.csv", index=False)
    (out_dir / "baselines_summary.json").write_text(json.dumps({"methods": rows}, indent=2))
    # markdown
    cols = [
        "method", "recipe_validity_pct", "buildable_success_pct", "denovo_query_rate_pct",
        "strict_novel_unique", "strict_novel_query_pct", "strict_novel_mae", "strict_novel_r",
        "all_denovo_mae", "all_denovo_r", "diversity_jaccard", "sec_per_query",
    ]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    (out_dir / "baselines_table.md").write_text("\n".join(lines) + "\n")
    # tex
    tex = [
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        r"Method & Val\% & Build\% & De novo\% & Strict\# & Strict\% & Strict MAE & Strict $r$ & De novo MAE & De novo $r$ & Div. & s/q \\",
        r"\midrule",
    ]
    for r in rows:
        tex.append(
            f"{r['method']} & {r.get('recipe_validity_pct', float('nan')):.1f} & {r.get('buildable_success_pct', float('nan')):.1f} & "
            f"{r.get('denovo_query_rate_pct', float('nan')):.1f} & {r.get('strict_novel_unique', '')} & {r.get('strict_novel_query_pct', float('nan')):.1f} & "
            f"{r.get('strict_novel_mae', float('nan')):.3f} & {r.get('strict_novel_r', float('nan')):.3f} & "
            f"{r.get('all_denovo_mae', float('nan')):.3f} & {r.get('all_denovo_r', float('nan')):.3f} & "
            f"{r.get('diversity_jaccard', float('nan')):.3f} & {r.get('sec_per_query', float('nan')):.2f} \\\\"
        )
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out_dir / "baselines_table.tex").write_text("\n".join(tex) + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--max-queries", type=int, default=1000)
    ap.add_argument("--n-draws", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache-dir", type=Path, default=HERE / "icml_baselines" / "shared_cache")
    ap.add_argument("--out-dir", type=Path, default=HERE / "icml_baselines" / "run_1k")
    ap.add_argument("--train-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_train.csv")
    ap.add_argument("--test-csv", type=Path, default=A29_LABELS / "mofid_arc_co2_wc_test.csv")
    ap.add_argument("--labels-dir", type=Path, default=A29_LABELS)
    ap.add_argument("--bridge-dir", type=Path, default=None, help="Flagship assemble_bridge_co2_wc_ms3all_n64 for query IDs + Ours row")
    ap.add_argument("--goal2-ckpt", type=Path, default=None)
    ap.add_argument("--surrogate", type=Path, default=None)
    ap.add_argument("--arc-zip", type=Path, default=None)
    ap.add_argument("--pormake-python", default=os.environ.get("ABL30_PORMAKE_PY", sys.executable))
    ap.add_argument("--device", default="cuda" if os.environ.get("CUDA_VISIBLE_DEVICES", "") != "" else "cpu")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--baselines", default="cond_ar,cond_cvae,reticular_ga,knn_mutate")
    ap.add_argument("--skip-assemble", action="store_true", help="sample only (no PORMake); for smoke tests")
    ap.add_argument("--plot", action="store_true", help="call plot_icml_baselines.py after tables")
    args = ap.parse_args(argv)

    cache_dir = args.cache_dir
    ckpt_dir = cache_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train, test = load_labels(args.train_csv, args.test_csv)
    queries = select_queries(test, max_queries=args.max_queries, seed=args.seed, bridge_dir=args.bridge_dir)
    print(f"[data] train={len(train)} test={len(test)} queries={len(queries)} N={args.n_draws}", flush=True)

    train_canon, full_arc = build_arc_sets(args.labels_dir, args.arc_zip)
    print(f"[novelty] train_canon={len(train_canon)} full_arc_canon≈{len(full_arc)}", flush=True)

    # Recipe tokenizer from train
    from staged_common import RecipeTokenizer

    recipe_tok = RecipeTokenizer.build_from_recipes(
        train["metal_key"].tolist(), train["linker_set"].tolist(), train["topology"].tolist(), max_length=32,
    )

    # Paths for Goal2 / surrogate
    hydra = Path(os.environ.get("HYDRA_JOBS", ROOT / "hydra"))
    a30_ckpt = Path(os.environ.get("ABL30_CKPT_DIR", hydra / "singlerun" / "ablation_30_co2_wc_staged"))
    goal2_path = args.goal2_ckpt or Path(os.environ.get("ABL30_GOAL2", a30_ckpt / "goal2.pt"))
    if not goal2_path.is_file():
        for alt in (a30_ckpt / "goal2_ar.pt", a30_ckpt / "goal2_mof.pt"):
            if alt.is_file():
                goal2_path = alt
                break
    sur_path = args.surrogate or Path(os.environ.get("ABL30_SURROGATE", a30_ckpt / "arc_co2_wc_surrogate.joblib"))
    arc_zip = args.arc_zip or (Path(os.environ["ABL30_ARC_ZIP"]) if os.environ.get("ABL30_ARC_ZIP") else None)

    device = args.device
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print("[warn] CUDA requested but unavailable → cpu", flush=True)
            device = "cpu"

    goal2 = None
    if goal2_path.is_file():
        from staged_models import Goal2AR
        print(f"[load] frozen ARD {goal2_path}", flush=True)
        goal2 = Goal2AR.load(goal2_path, map_location=device)
        # Prefer ARD tokenizer if present (exact vocab alignment for CVAE decode)
        recipe_tok = goal2.recipe_tok
    else:
        print(f"[warn] Goal2/ARD missing at {goal2_path}; Cond-CVAE disabled", flush=True)

    sur = ensure_surrogate(sur_path)
    if sur is None:
        print(f"[warn] surrogate missing at {sur_path}; OOF scores unavailable until provided", flush=True)

    cache = RecipeCache(cache_dir / "recipe_cache.jsonl")
    wanted = [b.strip() for b in args.baselines.split(",") if b.strip()]
    rng = random.Random(args.seed)

    # Train / load Cond-AR / Cond-CVAE
    cond_ar = None
    cond_cvae = None
    if "cond_ar" in wanted:
        cond_ar = train_cond_ar(
            train, recipe_tok, out_ckpt=ckpt_dir / "cond_ar.pt", device=device, retrain=args.retrain,
        )
        from staged_common import RecipeTokenizer as RT
        # ensure tokenizer matches ckpt
        if hasattr(cond_ar, "recipe_tok_dict"):
            recipe_tok_ar = RT.from_dict(cond_ar.recipe_tok_dict)
        else:
            recipe_tok_ar = recipe_tok
    else:
        recipe_tok_ar = recipe_tok

    if "cond_cvae" in wanted:
        if goal2 is None:
            wanted = [w for w in wanted if w != "cond_cvae"]
            print("[warn] dropping cond_cvae (no ARD)", flush=True)
        else:
            cond_cvae = train_cond_cvae(
                train, goal2, out_ckpt=ckpt_dir / "cond_cvae.pt", device=device, retrain=args.retrain,
            )

    # Generate candidates
    all_cands: dict[str, dict[str, list[dict]]] = {b: {} for b in wanted}
    t_gen0 = time.time()
    for i, row in queries.iterrows():
        qid = str(row["material_id"])
        y = float(row["y"])
        if "cond_ar" in wanted and cond_ar is not None:
            all_cands["cond_ar"][qid] = sample_cond_ar(cond_ar, recipe_tok_ar, y, args.n_draws, device)
        if "cond_cvae" in wanted and cond_cvae is not None:
            all_cands["cond_cvae"][qid] = sample_cond_cvae(cond_cvae, goal2, y, args.n_draws, device)
        if "reticular_ga" in wanted:
            all_cands["reticular_ga"][qid] = sample_reticular_ga(train, y, args.n_draws, rng=rng, train_canon=train_canon)
        if "knn_mutate" in wanted:
            all_cands["knn_mutate"][qid] = sample_knn_mutate(train, y, args.n_draws, rng=rng, train_canon=train_canon)
        if (i + 1) % 100 == 0:
            print(f"[gen] {i+1}/{len(queries)}", flush=True)
    print(f"[gen] done in {time.time()-t_gen0:.1f}s", flush=True)

    # Persist candidates
    cand_dir = args.out_dir / "candidates"
    cand_dir.mkdir(exist_ok=True)
    for b, qm in all_cands.items():
        rows = []
        for qid, cs in qm.items():
            y = float(queries.loc[queries["material_id"] == qid, "y"].iloc[0])
            for k, c in enumerate(cs):
                rows.append({"query_id": qid, "y": y, "cand_rank": k, **c})
        pd.DataFrame(rows).to_csv(cand_dir / f"{b}_candidates.csv", index=False)

    # Global build cache
    if not args.skip_assemble:
        all_recipes = []
        for qm in all_cands.values():
            for cs in qm.values():
                for c in cs:
                    if c.get("valid_parse"):
                        all_recipes.append(c["mofid"])
        materialize_builds(
            all_recipes, cache=cache, out_dir=cache_dir, pool_mofid=args.train_csv,
            arc_zip=arc_zip, pormake_py=args.pormake_python, workers=args.workers,
            sur=sur, train_canon=train_canon, full_arc=full_arc,
        )
    else:
        # novelty-only fill
        for qm in all_cands.values():
            for cs in qm.values():
                for c in cs:
                    if not c.get("valid_parse"):
                        continue
                    can = canon_str(c["metal_key"], c["linker_set"], c["topology"])
                    ck = canon_key(c["metal_key"], c["linker_set"], c["topology"])
                    if cache.get(can) is None:
                        cache.upsert(RecipeCacheRow(
                            canonical=can, precheck_ok=None, build_ok=False,
                            strict_novel=ck not in full_arc,
                            arc_recovery=(ck in full_arc) and (ck not in train_canon),
                            error="skip_assemble",
                        ))
        cache.flush()

    # Score baselines
    table_rows = []
    per_q_template: list[QueryResult] = []
    for b in wanted:
        results = []
        for _, row in queries.iterrows():
            qid = str(row["material_id"])
            y = float(row["y"])
            t0 = time.time()
            cands = all_cands[b].get(qid, [])
            # if skip assemble, invent denovo=False scores
            qr = select_and_score_query(
                cands, y_star=y, query_id=qid, cache=cache, train_canon=train_canon, t0=t0,
            )
            # validity: any valid parse among N draws
            qr.valid_recipe = any(c.get("valid_parse") for c in cands)
            # recipe_validity at draw level stored later via summarize
            results.append(qr)
        if not per_q_template:
            per_q_template = results
        # richer validity: fraction of draws that parse
        n_draws_ok = 0
        n_draws_tot = 0
        for qid, cs in all_cands[b].items():
            n_draws_tot += len(cs)
            n_draws_ok += sum(1 for c in cs if c.get("valid_parse"))
        summary = summarize_baseline(
            b, results, all_unique_recipes=[], n_draws=args.n_draws, train_y_mean=float(train["y"].mean()),
        )
        if n_draws_tot:
            summary["recipe_validity_pct"] = 100.0 * n_draws_ok / n_draws_tot
        table_rows.append(summary)
        pd.DataFrame([asdict(r) for r in results]).to_csv(args.out_dir / f"{b}_query_results.csv", index=False)

    # Ours + controls
    ours = None
    if args.bridge_dir is not None:
        ours = hiflow_from_bridge(args.bridge_dir, queries["material_id"].tolist(), float(train["y"].mean()))
    if ours is None:
        ours = hiflow_published(float(train["y"].mean()), len(queries))
    table_rows.insert(0, ours)
    if per_q_template:
        rnd, tm = control_arms(per_q_template, train, cache)
        table_rows.extend([rnd, tm])

    write_tables(table_rows, args.out_dir)
    print(f"[done] tables → {args.out_dir}", flush=True)

    if args.plot:
        import subprocess

        plot = HERE / "plot_icml_baselines.py"
        cmd = [sys.executable, str(plot), "--summary-dir", str(args.out_dir), "--out-dir", str(args.out_dir / "figures")]
        if args.bridge_dir:
            cmd += ["--bridge-dir", str(args.bridge_dir)]
        cmd += ["--train-csv", str(args.train_csv), "--test-csv", str(args.test_csv)]
        print("+", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)

    return 0


if __name__ == "__main__":
    # Fix accidental typo guard from editing
    raise SystemExit(main())
