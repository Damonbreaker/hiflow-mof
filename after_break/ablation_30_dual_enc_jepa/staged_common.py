"""Shared helpers for Ab30 staged Goal1 / Goal2 / finetune."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.utils.data import TensorDataset

# RecipeTokenizer defined below; used by Goal2AR

HERE = Path(__file__).resolve().parent
A29 = HERE.parent / "ablation_29_arc_moformer_jepa"
A27 = HERE.parent / "ablation_27_chunk_flow"
ROOT = HERE.parents[1]
sys.path.insert(0, str(A29))
sys.path.insert(0, str(A27))

from mof_tokenizer_lite import recipe_to_moformer_mofid  # noqa: E402
from mofid_model import Vocab, build_vocab  # noqa: E402

DEFAULT_PRETRAIN = ROOT / "third_party" / "MOFormer" / "ckpt" / "pretraining" / "model_transformer_14.pth"


class RecipeTokenizer:
    """ARC/LEMO recipe tokenizer: ``metal;;linker|parts;;topo`` (pormake-ready).

    MOFormer SMILES vocab drops codes like ``m2``/``o1``; this keeps them atomic.
    """

    PAD, CLS, SEP, UNK = "[PAD]", "[CLS]", "[SEP]", "[UNK]"
    SPECIALS = (PAD, CLS, SEP, UNK, ";;", "|")

    def __init__(self, tokens: list[str], *, max_length: int = 32):
        self.max_length = int(max_length)
        self.token_to_id = {t: i for i, t in enumerate(tokens)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self.pad_id = self.token_to_id[self.PAD]
        self.cls_id = self.token_to_id[self.CLS]
        self.sep_id = self.token_to_id[self.SEP]
        self.unk_id = self.token_to_id[self.UNK]

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    @classmethod
    def build_from_recipes(
        cls,
        metals: list[str],
        linkers: list[str],
        topos: list[str],
        *,
        max_length: int = 32,
    ) -> "RecipeTokenizer":
        toks = list(cls.SPECIALS)
        seen = set(toks)
        for seq in (metals, topos):
            for x in seq:
                x = str(x)
                if x not in seen:
                    toks.append(x)
                    seen.add(x)
        for link in linkers:
            for part in str(link).split("|"):
                if part and part not in seen:
                    toks.append(part)
                    seen.add(part)
        return cls(toks, max_length=max_length)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tokens": [self.id_to_token[i] for i in range(len(self.id_to_token))],
            "max_length": self.max_length,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RecipeTokenizer":
        return cls(list(d["tokens"]), max_length=int(d.get("max_length", 32)))

    @staticmethod
    def recipe_string(metal: str, linker: str, topo: str) -> str:
        return f"{metal};;{linker};;{topo}"

    def tokenize_recipe(self, metal: str, linker: str, topo: str) -> list[str]:
        parts = [str(metal), ";;"]
        links = [x for x in str(linker).split("|") if x]
        if not links:
            parts.append("none" if "none" in self.token_to_id else self.UNK)
        else:
            for i, x in enumerate(links):
                if i:
                    parts.append("|")
                parts.append(x)
        parts.extend([";;", str(topo)])
        return parts

    def encode_recipe(self, metal: str, linker: str, topo: str) -> list[int]:
        ids = [self.cls_id]
        for t in self.tokenize_recipe(metal, linker, topo):
            ids.append(self.token_to_id.get(t, self.unk_id))
        ids.append(self.sep_id)
        if len(ids) > self.max_length:
            ids = ids[: self.max_length - 1] + [self.sep_id]
        ids += [self.pad_id] * (self.max_length - len(ids))
        return ids

    def decode_ids(self, ids: list[int] | tuple[int, ...]) -> str:
        pieces: list[str] = []
        for i in ids:
            ii = int(i)
            if ii in (self.pad_id, self.cls_id):
                continue
            if ii == self.sep_id:
                break
            pieces.append(self.id_to_token.get(ii, self.UNK))
        return "".join(pieces)

    def parse_decoded(self, s: str) -> tuple[str, str, str]:
        parts = str(s).split(";;")
        if len(parts) < 3:
            return (parts[0] if parts else "unknown"), "none", "unknown"
        return parts[0], parts[1], parts[2]


def build_vocab_from_pairs(train_df: pd.DataFrame, min_count: int = 2) -> Vocab:
    y_mean = float(train_df["y"].mean())
    y_std = float(train_df["y"].std()) or 1.0
    return build_vocab(
        train_df["true_metal"].astype(str).tolist() + train_df["neigh_metal"].astype(str).tolist(),
        train_df["true_linker"].astype(str).tolist() + train_df["neigh_linker"].astype(str).tolist(),
        train_df["true_topo"].astype(str).tolist() + train_df["neigh_topo"].astype(str).tolist(),
        y_mean=y_mean,
        y_std=y_std,
        min_count=min_count,
    )


def save_vocab(vocab: Vocab, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(vocab.to_dict(), indent=2))


def load_vocab(path: Path) -> Vocab:
    return Vocab.from_dict(json.loads(path.read_text()))


def class_weights(
    indices: list[int], n_class: int, *, max_w: float = 50.0, power: float = 0.5
) -> torch.Tensor:
    counts = torch.zeros(n_class, dtype=torch.float64)
    for i in indices:
        if 0 <= int(i) < n_class:
            counts[int(i)] += 1.0
    counts = counts.clamp(min=1.0)
    w = (counts.sum() / (n_class * counts)).pow(power)
    w = w / w.mean()
    w = w.clamp(max=max_w)
    w[0] = min(float(w[0]), 1.0)
    return w.float()


def build_recipe_tok_from_pairs(df: pd.DataFrame, *, max_length: int = 32) -> RecipeTokenizer:
    metals = df["true_metal"].astype(str).tolist() + df["neigh_metal"].astype(str).tolist()
    linkers = df["true_linker"].astype(str).tolist() + df["neigh_linker"].astype(str).tolist()
    topos = df["true_topo"].astype(str).tolist() + df["neigh_topo"].astype(str).tolist()
    return RecipeTokenizer.build_from_recipes(metals, linkers, topos, max_length=max_length)


def pretokenize_recipe_pairs(
    df: pd.DataFrame, vocab: Vocab, recipe_tok: RecipeTokenizer
) -> TensorDataset:
    """Neigh/true as RecipeTokenizer ids (ARC-safe) + y + class indices."""
    n = len(df)
    L = recipe_tok.max_length
    neigh = torch.empty((n, L), dtype=torch.long)
    true = torch.empty((n, L), dtype=torch.long)
    y = torch.empty(n, dtype=torch.float32)
    metal = torch.empty(n, dtype=torch.long)
    linker = torch.empty(n, dtype=torch.long)
    topo = torch.empty(n, dtype=torch.long)
    cache: dict[str, list[int]] = {}

    def tok(m, l, t):
        key = f"{m}|{l}|{t}"
        if key not in cache:
            cache[key] = recipe_tok.encode_recipe(m, l, t)
        return cache[key]

    nm = df["neigh_metal"].astype(str).tolist()
    nl = df["neigh_linker"].astype(str).tolist()
    nt = df["neigh_topo"].astype(str).tolist()
    tm = df["true_metal"].astype(str).tolist()
    tl = df["true_linker"].astype(str).tolist()
    tt = df["true_topo"].astype(str).tolist()
    ys = df["y"].astype(float).tolist()
    # neighbour property (optional column); fall back to target y → delta=0
    if "neigh_y" in df.columns:
        yns = df["neigh_y"].astype(float).tolist()
    elif "y_src" in df.columns:
        yns = df["y_src"].astype(float).tolist()
    else:
        yns = list(ys)
    y_neigh = torch.empty(n, dtype=torch.float32)
    for i in range(n):
        neigh[i] = torch.tensor(tok(nm[i], nl[i], nt[i]), dtype=torch.long)
        true[i] = torch.tensor(tok(tm[i], tl[i], tt[i]), dtype=torch.long)
        y[i] = ys[i]
        y_neigh[i] = yns[i]
        metal[i] = vocab.encode_field(vocab.metal, tm[i])
        linker[i] = vocab.encode_field(vocab.linker, tl[i])
        topo[i] = vocab.encode_field(vocab.topo, tt[i])
        if (i + 1) % 50000 == 0:
            print(f"  recipe-tokenized {i+1}/{n}", flush=True)
    print(f"  recipe-pairs n={n} cache={len(cache)} rtok_v={recipe_tok.vocab_size}", flush=True)
    return TensorDataset(neigh, true, y, y_neigh, metal, linker, topo)


def pretokenize_pairs(
    df: pd.DataFrame, vocab: Vocab, tokenizer, max_length: int
) -> TensorDataset:
    n = len(df)
    L = max_length
    neigh = torch.empty((n, L), dtype=torch.long)
    true = torch.empty((n, L), dtype=torch.long)
    y = torch.empty(n, dtype=torch.float32)
    metal = torch.empty(n, dtype=torch.long)
    linker = torch.empty(n, dtype=torch.long)
    topo = torch.empty(n, dtype=torch.long)
    cache: dict[str, list[int]] = {}

    def tok(m, l, t):
        key = f"{m}|{l}|{t}"
        if key not in cache:
            s = recipe_to_moformer_mofid(m, l, t)
            cache[key] = tokenizer.encode(
                s, max_length=max_length, truncation=True, padding="max_length"
            )
        return cache[key]

    nm = df["neigh_metal"].astype(str).tolist()
    nl = df["neigh_linker"].astype(str).tolist()
    nt = df["neigh_topo"].astype(str).tolist()
    tm = df["true_metal"].astype(str).tolist()
    tl = df["true_linker"].astype(str).tolist()
    tt = df["true_topo"].astype(str).tolist()
    ys = df["y"].astype(float).tolist()
    for i in range(n):
        neigh[i] = torch.tensor(tok(nm[i], nl[i], nt[i]), dtype=torch.long)
        true[i] = torch.tensor(tok(tm[i], tl[i], tt[i]), dtype=torch.long)
        y[i] = ys[i]
        metal[i] = vocab.encode_field(vocab.metal, tm[i])
        linker[i] = vocab.encode_field(vocab.linker, tl[i])
        topo[i] = vocab.encode_field(vocab.topo, tt[i])
        if (i + 1) % 50000 == 0:
            print(f"  tokenized {i+1}/{n}", flush=True)
    print(f"  tokenized n={n} unique={len(cache)}", flush=True)
    return TensorDataset(neigh, true, y, metal, linker, topo)


def pretokenize_true_only(
    df: pd.DataFrame, vocab: Vocab, tokenizer, max_length: int
) -> TensorDataset:
    """Deduped true recipes for Goal 2."""
    sub = df[["true_metal", "true_linker", "true_topo"]].drop_duplicates()
    if "y" in df.columns:
        # keep a y per recipe (mean) for optional conditioning later — not required for G2
        pass
    n = len(sub)
    L = max_length
    true = torch.empty((n, L), dtype=torch.long)
    metal = torch.empty(n, dtype=torch.long)
    linker = torch.empty(n, dtype=torch.long)
    topo = torch.empty(n, dtype=torch.long)
    cache: dict[str, list[int]] = {}
    tm = sub["true_metal"].astype(str).tolist()
    tl = sub["true_linker"].astype(str).tolist()
    tt = sub["true_topo"].astype(str).tolist()
    for i in range(n):
        key = f"{tm[i]}|{tl[i]}|{tt[i]}"
        if key not in cache:
            s = recipe_to_moformer_mofid(tm[i], tl[i], tt[i])
            cache[key] = tokenizer.encode(
                s, max_length=max_length, truncation=True, padding="max_length"
            )
        true[i] = torch.tensor(cache[key], dtype=torch.long)
        metal[i] = vocab.encode_field(vocab.metal, tm[i])
        linker[i] = vocab.encode_field(vocab.linker, tl[i])
        topo[i] = vocab.encode_field(vocab.topo, tt[i])
    print(f"  goal2 unique recipes n={n}", flush=True)
    return TensorDataset(true, metal, linker, topo)


def recipe_ce(
    logits: dict[str, torch.Tensor],
    metal_idx: torch.Tensor,
    linker_idx: torch.Tensor,
    topo_idx: torch.Tensor,
    w_metal: torch.Tensor | None,
    w_linker: torch.Tensor | None,
    w_topo: torch.Tensor | None,
) -> torch.Tensor:
    import torch.nn.functional as F

    return (
        F.cross_entropy(logits["metal"], metal_idx, weight=w_metal)
        + F.cross_entropy(logits["linker"], linker_idx, weight=w_linker)
        + F.cross_entropy(logits["topo"], topo_idx, weight=w_topo)
    )


def decode_batch(decode, vocab: Vocab, z: torch.Tensor) -> list[dict[str, Any]]:
    from mofid_model import recipe_to_mofid

    logits = decode(z)
    out = []
    for i in range(z.size(0)):
        mi = int(logits["metal"][i].argmax())
        li = int(logits["linker"][i].argmax())
        ti = int(logits["topo"][i].argmax())
        metal = vocab.decode_field(vocab.metal, mi)
        linker = vocab.decode_field(vocab.linker, li)
        topo = vocab.decode_field(vocab.topo, ti)
        out.append(
            {
                "metal_key": metal,
                "linker_set": linker,
                "topology": topo,
                "mofid": recipe_to_mofid(metal, linker, topo),
            }
        )
    return out
