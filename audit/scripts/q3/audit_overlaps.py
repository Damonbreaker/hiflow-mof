"""Q3 leakage audit: exact set intersections for E / ARD / LRF training data vs. the 5,000 test queries
and vs. ARC-MOF structures outside the labelled 40k train split.  READ-ONLY on the workspace."""
from __future__ import annotations

import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
import torch

ROOT = Path("/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline")
LAB = ROOT / "after_break/ablation_29_arc_moformer_jepa/labels"
ZIP = ROOT / "after_break/ablation_29_arc_moformer_jepa/data_arc/ARCMOF_20230516.zip"
CK = ROOT / "release_repo/hiflow-mof/checkpoints"
OUT = Path("/tmp/audit_q3")

# exact copy of the parser used by the paper's novelty check (check_full_arc_novelty.py L44-70)
NAME = re.compile(
    r"^DB\d+-(m\d+)((?:_o\d+)+)(?:_f\d+)?_([A-Za-z0-9\-]+?)(?:\.sym\.\d+)?(?:_\d+(?:\.\d+)?_[A-Za-z0-9\-]+)?_repeat$"
)


def parse_stem(stem):
    m = NAME.match(stem)
    if not m:
        return []
    metal, linkers, topo = m.group(1), "|".join(t for t in m.group(2).split("_") if t), m.group(3)
    out = [(metal, linkers, topo)]
    if "-" in topo:
        out.append((metal, linkers, topo.replace("-", "")))
    return out


def canon(m, l, t):
    return (str(m), "|".join(sorted(p for p in str(l).split("|") if p)), str(t))


def rec(m, l, t):
    return (str(m), str(l), str(t))


def P(*a):
    print(*a, flush=True)


res: dict = {}

# ---------------------------------------------------------------- splits
tab = pd.read_csv(LAB / "mofid_arc_co2_wc.csv", low_memory=False)
sp = {s: pd.read_csv(LAB / f"mofid_arc_co2_wc_{s}.csv", low_memory=False) for s in ("train", "val", "test")}
for s, d in sp.items():
    d["material_id"] = d["material_id"].astype(str)
P("== split files")
for s, d in sp.items():
    P(f"  {s}: rows={len(d)} unique_ids={d.material_id.nunique()} unique_parents={d.parent.nunique()} "
      f"split_col={dict(Counter(d.split))}")
P(f"  full table rows={len(tab)} split counts={dict(Counter(tab.split))}")
res["split_sizes"] = {s: len(d) for s, d in sp.items()}

ids = {s: set(d.material_id) for s, d in sp.items()}
par = {s: set(d.parent.astype(str)) for s, d in sp.items()}
rcs = {s: set(map(rec, d.metal_key, d.linker_set, d.topology)) for s, d in sp.items()}
cns = {s: set(map(canon, d.metal_key, d.linker_set, d.topology)) for s, d in sp.items()}
P("  train∩test ids", len(ids["train"] & ids["test"]), " train∩val ids", len(ids["train"] & ids["val"]),
  " val∩test ids", len(ids["val"] & ids["test"]))

# ---------------------------------------------------------------- training sets (pairs)
pt = pd.read_csv(LAB / "jepa_pairs_train_co2_wc.csv", low_memory=False)
pv = pd.read_csv(LAB / "jepa_pairs_val_co2_wc.csv", low_memory=False)
for d in (pt, pv):
    d["true_id"] = d["true_id"].astype(str)
    d["neigh_id"] = d["neigh_id"].astype(str)


def pair_sets(d):
    sid = set(d.true_id) | set(d.neigh_id)
    tr = set(map(rec, d.true_metal, d.true_linker, d.true_topo))
    nr = set(map(rec, d.neigh_metal, d.neigh_linker, d.neigh_topo))
    tc = set(map(canon, d.true_metal, d.true_linker, d.true_topo))
    nc = set(map(canon, d.neigh_metal, d.neigh_linker, d.neigh_topo))
    return dict(ids=sid, true_ids=set(d.true_id), neigh_ids=set(d.neigh_id), true_rec=tr, all_rec=tr | nr,
                true_can=tc, all_can=tc | nc)


S_tr, S_va = pair_sets(pt), pair_sets(pv)
P("\n== pairs files")
P(f"  jepa_pairs_train rows={len(pt)} unique_true={len(S_tr['true_ids'])} unique_neigh={len(S_tr['neigh_ids'])} "
  f"unique_struct(true∪neigh)={len(S_tr['ids'])} true_recipes={len(S_tr['true_rec'])} canon_true={len(S_tr['true_can'])}")
P(f"  jepa_pairs_val   rows={len(pv)} unique_true={len(S_va['true_ids'])} unique_struct={len(S_va['ids'])} "
  f"true_recipes={len(S_va['true_rec'])}")
P(f"  pairs_train ids ⊆ train split: {S_tr['ids'] <= ids['train']}  (|diff|={len(S_tr['ids'] - ids['train'])}); "
  f"== train split: {S_tr['ids'] == ids['train']}")
P(f"  pairs_val ids ⊆ val split: {S_va['ids'] <= ids['val']}  == val split: {S_va['ids'] == ids['val']}")

# ---------------------------------------------------------------- (a)/(b) vs 5,000 test queries
test = sp["test"]
Q_ids, Q_par = ids["test"], par["test"]
Q_rec, Q_can = rcs["test"], cns["test"]
q_can_row = list(map(canon, test.metal_key, test.linker_set, test.topology))
q_rec_row = list(map(rec, test.metal_key, test.linker_set, test.topology))
P(f"\n== 5,000 test queries: rows={len(test)} ids={len(Q_ids)} parents={len(Q_par)} recipes={len(Q_rec)} canon={len(Q_can)}")


def vs_test(name, S, val_too=None):
    r = {
        "train_struct_ids": len(S["ids"]),
        "id_overlap": len(S["ids"] & Q_ids),
        "parent_overlap": len({i.split('.sym')[0] for i in S["ids"]} & Q_par),
        "true_recipe_set": len(S["true_rec"]),
        "recipe_overlap_exact(true)": len(S["true_rec"] & Q_rec),
        "recipe_overlap_exact(true+neigh)": len(S["all_rec"] & Q_rec),
        "canon_overlap(true)": len(S["true_can"] & Q_can),
        "canon_overlap(true+neigh)": len(S["all_can"] & Q_can),
        "test_rows_whose_canon_in_train(true)": sum(c in S["true_can"] for c in q_can_row),
        "test_rows_whose_exact_recipe_in_train(true)": sum(c in S["true_rec"] for c in q_rec_row),
    }
    P(f"  [{name}] " + json.dumps(r))
    return r


P("\n== (a)/(b) training sets vs test queries")
res["train_pairs_vs_test"] = vs_test("E/ARD/LRF train pairs", S_tr)
res["val_pairs_vs_test"] = vs_test("val pairs (model selection + tokenizer)", S_va)
# parents: test parent ids vs train parents (multiple .sym variants of the same parent framework)
P(f"  train-split parents ∩ test parents = {len(par['train'] & Q_par)} (of {len(Q_par)} test parents)")
res["parent_train_test"] = len(par["train"] & Q_par)

# ---------------------------------------------------------------- tokenizer / vocab fingerprint
P("\n== checkpoint fingerprint (lrf.pt → embedded goal2 = frozen E + ARD actually used by LRF)")
lrf = torch.load(CK / "lrf.pt", map_location="cpu", weights_only=False)
ard = torch.load(CK / "ard.pt", map_location="cpu", weights_only=False)
ck_tokens = list(lrf["goal2"]["recipe_tok"]["tokens"])


def build_rtok(frames):
    a = pd.concat(frames, ignore_index=True)
    metals = a["true_metal"].astype(str).tolist() + a["neigh_metal"].astype(str).tolist()
    linkers = a["true_linker"].astype(str).tolist() + a["neigh_linker"].astype(str).tolist()
    topos = a["true_topo"].astype(str).tolist() + a["neigh_topo"].astype(str).tolist()
    toks = ["[PAD]", "[CLS]", "[SEP]", "[UNK]", ";;", "|"]
    seen = set(toks)
    for seq in (metals, topos):
        for x in seq:
            if x not in seen:
                toks.append(x); seen.add(x)
    for l in linkers:
        for p in str(l).split("|"):
            if p and p not in seen:
                toks.append(p); seen.add(p)
    if "none" not in seen:
        toks.append("none")
    return toks


tok_tv = build_rtok([pt, pv])
tok_t = build_rtok([pt])
P(f"  ckpt recipe_tok size={len(ck_tokens)}; rebuilt(train+val pairs) size={len(tok_tv)}; rebuilt(train only) size={len(tok_t)}")
P(f"  ckpt tokens == rebuilt(train+val) EXACT ORDERED: {ck_tokens == tok_tv}")
P(f"  ckpt tokens == rebuilt(train only) EXACT ORDERED: {ck_tokens == tok_t}")
test_parts = set(test.metal_key.astype(str)) | set(test.topology.astype(str)) | {
    p for l in test.linker_set.astype(str) for p in l.split("|") if p}
trval_parts = set(tok_tv)
test_only = test_parts - trval_parts
P(f"  test recipe tokens not in train+val pairs: {len(test_only)}; of those present in ckpt tokenizer: "
  f"{len(test_only & set(ck_tokens))}")
res["tokenizer"] = dict(ckpt=len(ck_tokens), rebuilt_trval=len(tok_tv), equal_trval=ck_tokens == tok_tv,
                        equal_train_only=ck_tokens == tok_t, test_only_tokens=len(test_only),
                        test_only_in_ckpt=len(test_only & set(ck_tokens)))

# y-stat fingerprint of the LRF training file (vocab.y_mean = train_df.y.mean() in cfm mode)
for nm, blob in (("lrf.pt", lrf), ("lrf.pt/goal2", lrf["goal2"]), ("ard.pt", ard)):
    v = blob["vocab"]
    P(f"  {nm}: vocab.y_mean={v['y_mean']:.6f} y_std={v['y_std']:.6f} |metal|={len(v['metal'])} "
      f"|linker|={len(v['linker'])} |topo|={len(v['topo'])}")
P(f"  pairs_train y mean={pt.y.mean():.6f} std={pt.y.std():.6f};  train split y mean={sp['train'].y.mean():.6f}; "
  f"test split y mean={test.y.mean():.6f}")


def build_vocab_tab(vals, min_count=2):
    c = Counter(str(v) for v in vals)
    t = {"<UNK>": 0}
    for k, n in c.most_common():
        if n >= min_count and k not in t:
            t[k] = len(t)
    return t


vm = build_vocab_tab(pt.true_metal.tolist() + pt.neigh_metal.tolist())
vl = build_vocab_tab(pt.true_linker.tolist() + pt.neigh_linker.tolist())
vt = build_vocab_tab(pt.true_topo.tolist() + pt.neigh_topo.tolist())
for nm, blob in (("lrf.pt/goal2", lrf["goal2"]), ("ard.pt", ard)):
    v = blob["vocab"]
    P(f"  {nm} Vocab keys == rebuilt from train pairs (min_count=2): metal={set(v['metal'])==set(vm)} "
      f"linker={set(v['linker'])==set(vl)} topo={set(v['topo'])==set(vt)}")

# ---------------------------------------------------------------- (c) vs ARC-MOF outside labelled 40k train
P("\n== (c) ARC-MOF zip")
with zipfile.ZipFile(ZIP) as zf:
    stems = [n.rsplit("/", 1)[-1][:-4] for n in zf.namelist() if n.endswith(".cif")]
stems_set = set(stems)
parsed = {s: parse_stem(s) for s in stems}
parsed_ok = {s: r for s, r in parsed.items() if r}
P(f"  zip cifs={len(stems)} unique_stems={len(stems_set)} parsed_to_recipe={len(parsed_ok)}")
lab50 = set(tab.material_id.astype(str))
P(f"  labelled table ids in zip: {len(lab50 & stems_set)} / {len(lab50)}")
outside_train = stems_set - ids["train"]
outside_lab = stems_set - lab50
P(f"  zip structures outside 40k train split: {len(outside_train)} (parseable {len([s for s in outside_train if s in parsed_ok])})")
P(f"  zip structures outside all 50k labelled (train/val/test): {len(outside_lab)} (parseable {len([s for s in outside_lab if s in parsed_ok])})")
U_par = {s: parsed_ok[s] for s in outside_lab if s in parsed_ok}
U_rec = {r for rs in U_par.values() for r in rs}
U_can = {canon(*r) for r in U_rec}
r_c = {
    "unlab_struct_total": len(outside_lab),
    "unlab_struct_parseable": len(U_par),
    "E_ARD_train_ids ∩ unlab_ids": len(S_tr["ids"] & outside_lab),
    "E_ARD_val_ids ∩ unlab_ids": len(S_va["ids"] & outside_lab),
    "unlab_distinct_recipes(incl. de-hyphen variants)": len(U_rec),
    "unlab_distinct_canon": len(U_can),
    "train_true_recipe ∩ unlab_recipe": len(S_tr["true_rec"] & U_rec),
    "train_canon ∩ unlab_canon": len(S_tr["all_can"] & U_can),
    "unlab_structs_whose_canon_in_train": sum(any(canon(*r) in S_tr["all_can"] for r in rs) for rs in U_par.values()),
    "unlab_canon_not_in_train": len(U_can - S_tr["all_can"]),
}
for k, v in r_c.items():
    P(f"  {k}: {v}")
res["c"] = r_c
# full-ARC canonical recipe universe (paper's 203,024 entries)
full_can = {canon(*r) for rs in parsed_ok.values() for r in rs}
P(f"  full-ARC parseable distinct canon recipes: {len(full_can)}; train canon ⊆ full-ARC: "
  f"{len(S_tr['all_can'] - full_can)} train canon not in zip")
res["full_arc_canon"] = len(full_can)

# ---------------------------------------------------------------- flagship query list (if present locally)
P("\n== Flagship query-id files present locally")
for p in sorted(ROOT.glob("pragya_pull/**/e2e_eval.csv")) + sorted(ROOT.glob("after_break/**/assemble_bridge*ms3all*/e2e_eval.csv")):
    e = pd.read_csv(p, usecols=lambda c: c == "query_id")
    if "query_id" in e:
        q = set(e.query_id.astype(str))
        P(f"  {p.relative_to(ROOT)}: n_unique_query_ids={len(q)}  ⊆ test={q <= Q_ids}  ∩train={len(q & ids['train'])}")

(OUT / "audit_overlaps.json").write_text(json.dumps(res, indent=2, default=str))
P("\nwrote", OUT / "audit_overlaps.json")
