"""MOFormer-compatible MOFid tokenizer without HuggingFace BertTokenizer.

Official ``MOFTokenizer`` breaks on newer ``transformers`` (``vocab`` attr).
This mirrors the same SMILES regex + ``&&`` topo split + vocab_full.txt ids.
"""
from __future__ import annotations

import collections
import re
from pathlib import Path

SMI_REGEX = re.compile(
    r"(\[[^\]]+]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|\/|:|~|@|\?|>>?|\*|\$|\%[0-9]{2}|[0-9]+)"
)

DEFAULT_VOCAB = (
    Path(__file__).resolve().parents[2]
    / "third_party"
    / "MOFormer"
    / "tokenizer"
    / "vocab_full.txt"
)


def load_vocab(vocab_file: str | Path) -> collections.OrderedDict:
    vocab: collections.OrderedDict = collections.OrderedDict()
    with open(vocab_file, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            vocab[line.rstrip("\n")] = i
    return vocab


class MOFTokenizerLite:
    def __init__(self, vocab_file: str | Path | None = None, max_length: int = 512):
        self.vocab_file = Path(vocab_file or DEFAULT_VOCAB)
        self.vocab = load_vocab(self.vocab_file)
        self.ids_to_tokens = {i: t for t, i in self.vocab.items()}
        self.max_length = int(max_length)
        self.pad_token_id = self.vocab["[PAD]"]
        self.unk_token_id = self.vocab["[UNK]"]
        self.cls_token_id = self.vocab["[CLS]"]
        self.sep_token_id = self.vocab["[SEP]"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def _smiles_tokenize(self, text: str) -> list[str]:
        return SMI_REGEX.findall(text)

    def _topo_tokenize(self, text: str) -> list[str]:
        parts = text.split(".")
        if len(parts) < 2:
            return parts[0].split(",") if parts[0] else []
        topos, cat = parts[0], parts[1]
        return topos.split(",") + [cat]

    def tokenize(self, text: str) -> list[str]:
        if "&&" not in text:
            # allow LEMO metal;;linker;;topo → MOFormer-ish string
            text = lemo_to_moformer_mofid(text)
        smiles, topo = text.split("&&", 1)
        return self._smiles_tokenize(smiles) + ["&&"] + self._topo_tokenize(topo)

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        unk = self.unk_token_id
        return [self.vocab.get(t, unk) for t in tokens]

    def encode(
        self,
        text: str,
        *,
        max_length: int | None = None,
        truncation: bool = True,
        padding: str | bool = "max_length",
    ) -> list[int]:
        max_length = int(max_length or self.max_length)
        ids = [self.cls_token_id] + self.convert_tokens_to_ids(self.tokenize(text)) + [
            self.sep_token_id
        ]
        if truncation and len(ids) > max_length:
            ids = ids[: max_length - 1] + [self.sep_token_id]
        if padding == "max_length" or padding is True:
            ids = ids + [self.pad_token_id] * (max_length - len(ids))
        return ids

    def decode_ids(self, ids: list[int] | tuple[int, ...]) -> str:
        """Token ids → MOFormer MOFid string (drops CLS/PAD; stops at SEP)."""
        pieces: list[str] = []
        for i in ids:
            ii = int(i)
            if ii == self.pad_token_id or ii == self.cls_token_id:
                continue
            if ii == self.sep_token_id:
                break
            pieces.append(self.ids_to_tokens.get(ii, ""))
        return "".join(pieces)


def parse_moformer_mofid(mofid: str) -> tuple[str, str, str]:
    """``metal.linker...&&topo.cat`` → (metal, linker_set, topo)."""
    s = str(mofid).strip()
    if "&&" not in s:
        return s, "none", "unknown"
    smiles, topo_part = s.split("&&", 1)
    topo = topo_part.split(".", 1)[0] if topo_part else "unknown"
    parts = [p for p in smiles.split(".") if p]
    if not parts:
        return "unknown", "none", topo
    metal = parts[0]
    linker = "|".join(parts[1:]) if len(parts) > 1 else "none"
    return metal, linker, topo


def lemo_to_moformer_mofid(mofid_or_lemo: str, cat: str = "cat0") -> str:
    """``metal;;linker_set;;topo`` → ``metal.linker1.linker2&&topo.cat0``."""
    s = str(mofid_or_lemo).strip()
    if "&&" in s:
        return s
    if ";;" in s:
        metal, linker, topo = s.split(";;", 2)
        linkers = [x for x in str(linker).split("|") if x and x != "none"]
        smiles = ".".join([metal] + linkers) if linkers else metal
        return f"{smiles}&&{topo}.{cat}"
    return s


def recipe_to_moformer_mofid(metal: str, linker: str, topo: str, cat: str = "cat0") -> str:
    linkers = [x for x in str(linker).split("|") if x and x != "none"]
    smiles = ".".join([str(metal)] + linkers) if linkers else str(metal)
    return f"{smiles}&&{topo}.{cat}"
