"""Dataset and batching for the Ablation-24 MOF representations.

``Data`` loads one ``rep_{split}.pt`` (see ``build_repr_cache.py``); ``collate`` turns a list of
frame indices into one batch holding BOTH levels (atoms and blocks) so every model picks
what its representation allows:

======== ============================================================ ==================
rep      graph                                                       model
======== ============================================================ ==================
atom     atoms, periodic covalent bond graph                          AtomMPNN
block    coarse graph: metal clusters / linkers, bonded block pairs   BlockMPNN
hier     atoms + blocks + atom<->block inter-level messages           HierMPNN
net      block topology only (kind, degree, bond count; no chemistry) BlockMPNN
bag_block blocks as a multiset (no connectivity)                      DeepSets
bag_atom atoms as a multiset (composition)                            DeepSets
======== ============================================================ ==================
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from after_break.families import parent_id  # noqa: E402

ZDIM = 119
REPS = ("atom", "block", "hier", "net", "bag_block", "bag_atom")


class Data:
    def __init__(self, path: str | Path, drop_co2: bool = True, max_frames: int = 0):
        blob = torch.load(path, map_location="cpu", weights_only=False)
        recs = blob["records"]
        keep = np.array([not (drop_co2 and r.get("has_co2", False)) for r in recs])
        sel = np.where(keep)[0]
        if max_frames:
            sel = sel[:max_frames]
        self.n_dropped = int(len(recs) - keep.sum())
        self.recs = [recs[i] for i in sel]
        self.mid = np.asarray(blob["material_id"])[sel]
        self.E = np.asarray(blob["energy_total"], dtype=np.float64)[sel]
        self.mof = np.asarray(blob["mof_name"])[sel]
        self.parent = np.array([parent_id(m) for m in self.mof])
        self.N = np.array([len(r["Z"]) for r in self.recs], dtype=np.float64)
        self.K = np.array([len(r["kind"]) for r in self.recs], dtype=np.float64)
        self.n_metal = np.array([(r["kind"] == 0).sum() for r in self.recs], dtype=np.float64)
        self.n_linker = np.array([(r["kind"] == 1).sum() for r in self.recs], dtype=np.float64)
        # per-block element counts and degree, once
        self.comp, self.deg = [], []
        for r in self.recs:
            m = len(r["kind"])
            c = np.zeros((m, ZDIM), dtype=np.float32)
            np.add.at(c, (r["sbu"].astype(np.int64), r["Z"].astype(np.int64)), 1.0)
            self.comp.append(c)
            self.deg.append(np.bincount(r["b_src"].astype(np.int64), minlength=m).astype(np.float32))
        # total element counts per frame (composition baseline / reference energies)
        self.counts = np.stack([c.sum(0) for c in self.comp]).astype(np.float64)

    def __len__(self) -> int:
        return len(self.recs)


def collate(data: Data, idx) -> dict[str, torch.Tensor]:
    z, a_src, a_dst, a_len, a_batch, a2b = [], [], [], [], [], []
    kind, comp, deg, b_src, b_dst, b_len, b_cnt, b_batch = [], [], [], [], [], [], [], []
    ao = bo = 0
    for g, i in enumerate(idx):
        r = data.recs[i]
        n, m = len(r["Z"]), len(r["kind"])
        z.append(r["Z"].astype(np.int64))
        a_src.append(r["a_src"].astype(np.int64) + ao)
        a_dst.append(r["a_dst"].astype(np.int64) + ao)
        a_len.append(r["a_len"])
        a_batch.append(np.full(n, g, dtype=np.int64))
        a2b.append(r["sbu"].astype(np.int64) + bo)
        kind.append(r["kind"].astype(np.int64))
        comp.append(data.comp[i])
        deg.append(data.deg[i])
        b_src.append(r["b_src"].astype(np.int64) + bo)
        b_dst.append(r["b_dst"].astype(np.int64) + bo)
        b_len.append(np.linalg.norm(r["b_vec"], axis=1).astype(np.float32) if len(r["b_src"]) else np.zeros(0, np.float32))
        b_cnt.append(r["b_cnt"].astype(np.float32))
        b_batch.append(np.full(m, g, dtype=np.int64))
        ao += n
        bo += m
    cat = lambda xs, dt=None: torch.from_numpy(np.concatenate(xs) if len(xs) > 1 else xs[0])
    return {
        "n_graph": len(idx),
        "z": cat(z), "a_src": cat(a_src), "a_dst": cat(a_dst), "a_len": cat(a_len), "a_batch": cat(a_batch), "a2b": cat(a2b),
        "kind": cat(kind), "comp": cat(comp), "deg": cat(deg),
        "b_src": cat(b_src), "b_dst": cat(b_dst), "b_len": cat(b_len), "b_cnt": cat(b_cnt), "b_batch": cat(b_batch),
    }


def to_device(batch: dict, device) -> dict:
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def size_stats(data: Data) -> dict[str, float]:
    """Mean nodes / directed edges per crystal for each representation."""
    na = float(np.mean([len(r["Z"]) for r in data.recs]))
    ea = float(np.mean([len(r["a_src"]) for r in data.recs]))
    nb = float(np.mean([len(r["kind"]) for r in data.recs]))
    eb = float(np.mean([len(r["b_src"]) for r in data.recs]))
    return {"atom": na + ea, "block": nb + eb, "hier": na + ea + nb + eb, "net": nb + eb, "bag_block": nb, "bag_atom": na,
            "atoms": na, "atom_edges": ea, "blocks": nb, "block_edges": eb}
