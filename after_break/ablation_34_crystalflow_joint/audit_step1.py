#!/usr/bin/env python3
"""Step 1 audit (READ-ONLY): what does SHCF (Ab32 ChunkFlowNet) take / train on, and which atoms could a joint
atom-type flow safely touch?

Part A  code + training-pair contract (static checks of ablation_32_seq_phys_chunk_cfm + a runtime probe)
Part B  element / site census on
          (i)  ARC-MOF TRAIN split (random sample, seeded)           -- what SHCF was trained on
          (ii) strictly-novel PORMake builds (seeded sample)           -- local proxy of the n=60 UMA panel
          (iii) the EXACT n=60 UMA panel if --bridge-dir is given (PRAGYA)  -- uses run_uma_scaled_panel's own selector

  python audit_step1.py --out results/step1_audit.json --n-arc 2000 --n-novel 600
  python audit_step1.py --bridge-dir $PAPER_BRIDGE_MS3ALL --n-arc 0 --n-novel 0 --out results/step1_audit_panel60.json   # PRAGYA

Nothing outside ablation_34_crystalflow_joint/ is written.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
import warnings
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
AFTER_BREAK = HERE.parent
A32 = AFTER_BREAK / "ablation_32_seq_phys_chunk_cfm"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(AFTER_BREAK / "ablation_21_cg_gnn"))
import elements as E  # noqa: E402
import sandbox as SB  # noqa: E402

DEFAULT_ZIP = Path("/media/user/New/Jatin/phd/obj1/ARCMOF_20230516.zip")
DEFAULT_TRAIN = AFTER_BREAK / "ablation_29_arc_moformer_jepa" / "labels" / "mofid_arc_co2_wc_train.csv"
DEFAULT_RECIPES = AFTER_BREAK / "paper_artifacts" / "icml_baselines" / "shared_cache" / "recipe_cache.jsonl"
DEFAULT_CIFS = AFTER_BREAK / "paper_artifacts" / "icml_baselines" / "shared_cache" / "_shared_builds" / "cifs"


# ======================================================================================================================
# Part A - code / training-pair contract
# ======================================================================================================================
def audit_code() -> dict:
    out: dict = {}
    net_src = (A32 / "seq_net.py").read_text()
    flow_src = (A32 / "seq_flow.py").read_text()
    data_src = (A32 / "halo_data.py").read_text()
    cache_src = (A32 / "build_halo_cache.py").read_text()

    m = re.search(r"MAX_ATOMIC_NUM\s*=\s*(\d+)", net_src)
    out["node_features"] = {
        "atom_type": f"nn.Embedding({int(m.group(1)) + 1 if m else '?'}, hidden) on integer Z (categorical, hard lookup)"
        if "self.atom_emb = nn.Embedding(MAX_ATOMIC_NUM + 1, hidden)" in net_src
        else "UNEXPECTED: atom_emb definition changed",
        "other_node_inputs": ["halo flag embedding (2)", "chunk-kind embedding (3: metal/linker/guest)",
                              "sinusoidal time", "y* MLP + learned null (CFG)"],
        "edge_features": "RBF(24) of |r_ij| (r_cut 4.5 A); no raw coordinates -> E(3)-equivariant velocity",
        "atom_type_is_output": "vel head returns ONE scalar per directed pair -> (B,N,3) coordinates only; no type head",
    }
    # Where do z0 and z1 come from? (static: make_x0 only touches coordinates)
    mk = re.search(r"def make_x0.*?return \(x0, sig\.view\(B\)\) if return_sigma else x0", flow_src, re.S)
    body = mk.group(0) if mk else ""
    out["training_pair"] = {
        "x1": "ARC chunk coordinates (HaloChunkDataset 'x'), halo = true ARC neighbours",
        "x0": "make_x0(x1): rotation<=max_rot_deg about centroid + rigid shift N(0,shift_sigma) + zero-mean jitter sigma~U(0,sigma_local_max)",
        "x0_uses_PORMake": bool(re.search(r"pormake|PORMake", body)) or "pormake" in flow_src.lower(),
        "pair_type": "(noisy_relaxed -> relaxed)  i.e. synthetic strain of the ARC geometry; NOT (PORMake -> relaxed)",
        "z_in_training": "single tensor batch['z'] is fed to the network for both x0 and x1 (types are never corrupted or predicted)",
        "make_x0_touches_z": bool(re.search(r"\bz\b", body)),
        "data_source": "build_halo_cache.py: ARC CSV cif TEXT (data/arc_co2_wc_mean_fd/train.csv), re-decomposed by sbu.decompose; "
        "true types, true halos",
        "inference_gap": "at inference the halo / active atoms are PORMake atoms, i.e. a distribution shift never seen in training "
        "(documented in ablation_32 README 'Known limits')",
    }
    out["ast_confirms"] = {
        "halo_data_collate_keys": sorted(set(re.findall(r'"(\w+)":', data_src.split("def collate_halo")[1].split("def to_device")[0]))),
        "cache_has_atom_type_targets": "no: sample_dict stores z (int16) once; hz for halo",
    }
    # checkpoint recipe actually used for the paper's SHCF ("ablation_32_abl_no_strain_prior")
    pbs = (A32 / "pragya" / "ab32_ablation_stage.pbs").read_text()
    mm = re.search(r"no_strain_prior\)\s*EXTRA=\(([^)]*)\)", pbs)
    out["paper_shcf_recipe"] = {
        "tag": "ablation_32_abl_no_strain_prior",
        "train_flags": mm.group(1).strip() if mm else "not found",
        "consequence": "x0 = x1 + zero-mean jitter sigma~U(0,0.12 A) per chunk, NO rotation / rigid shift, centred L_cfm "
        "-> pure internal-strain denoiser of ARC geometry",
    }
    # runtime probe (needs torch)
    try:
        import torch

        sys.path.insert(0, str(A32))
        from halo_data import collate_halo
        from seq_flow import FlowConfig, SeqPhysFlow

        torch.manual_seed(0)
        cfg = FlowConfig(hidden=32, layers=2, n_rbf=8)
        model = SeqPhysFlow(cfg)
        rng = np.random.default_rng(0)
        items = []
        for _ in range(3):
            n, h = int(rng.integers(5, 9)), int(rng.integers(3, 6))
            items.append(
                {"z": rng.integers(1, 30, n), "x": rng.normal(size=(n, 3)) * 1.5, "hz": rng.integers(1, 30, h),
                 "hx": rng.normal(size=(h, 3)) * 2.0 + 3.0, "kind": int(rng.integers(0, 2)), "y_std": 0.1}
            )
        batch = collate_halo(items)
        seen = {}
        orig = model.net.forward

        def spy(z, *a, **k):
            seen["z"] = z.clone()
            return orig(z, *a, **k)

        model.net.forward = spy  # type: ignore[assignment]
        model.forward_loss(batch)
        out["runtime_probe"] = {
            "network_z_equals_batch_z": bool(torch.equal(seen["z"], batch["z"])),
            "atom_emb_rows": int(model.net.atom_emb.num_embeddings),
            "n_params": int(sum(p.numel() for p in model.parameters())),
        }
    except Exception as e:  # noqa: BLE001
        out["runtime_probe"] = {"skipped": f"{type(e).__name__}: {e}"}
    return out


# ======================================================================================================================
# Part B - element / site census
# ======================================================================================================================
_ZF = None
_BY_STEM: dict[str, str] | None = None


def _init_zip(zpath: str) -> None:
    global _ZF, _BY_STEM
    _ZF = zipfile.ZipFile(zpath)
    _BY_STEM = {Path(n).stem: n for n in _ZF.namelist() if n.endswith(".cif")}


def _zip_text(mid: str) -> str | None:
    assert _ZF is not None and _BY_STEM is not None
    name = _BY_STEM.get(mid) or (_BY_STEM.get(mid[: -len("_repeat")]) if mid.endswith("_repeat") else None)
    return _ZF.read(name).decode("utf-8", errors="replace") if name else None


def _census_atoms(atoms, with_sbu: bool) -> dict:
    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    cls, parent, _ = E.classify_atoms(atoms)
    n = len(z)
    r: dict = {
        "n": int(n),
        "cls": np.bincount(cls, minlength=E.N_CLS).tolist(),
        "elem": {int(k): int(v) for k, v in zip(*np.unique(z, return_counts=True))},
        "term_by_elem": {int(k): int(v) for k, v in zip(*np.unique(z[np.isin(cls, (E.TERM_H, E.TERM_X))], return_counts=True))},
        "term_het_by_parent": dict(Counter(int(z[parent[k]]) for k in np.where(cls == E.TERM_HET)[0])),
    }
    if with_sbu:
        try:
            from sbu import KIND_LINKER, KIND_METAL, decompose

            rec = decompose(z, atoms.get_scaled_positions(), np.asarray(atoms.cell), 1.15)
            sizes = np.bincount(rec["sbu"], minlength=len(rec["kind"]))
            sz = sizes[rec["sbu"]]  # per-atom chunk size
            kind = rec["kind"][rec["sbu"]]
            met = kind == KIND_METAL
            lin = kind == KIND_LINKER
            flowed_metal = met & (sz >= 2) & (sz <= 40)  # SHCF stage-1 chunks
            flowed_linker = lin & (sz >= 2) & (sz <= 40)  # SHCF stage-2 chunks
            mut = np.isin(cls, E.MUTABLE_CLS)
            r["sbu"] = {
                "n_metal_atoms": int(met.sum()),
                "metal_atoms_single_atom_sbu": int((met & (sz == 1)).sum()),
                "metal_atoms_in_flowed_chunks": int(flowed_metal.sum()),
                "metal_atoms_in_oversized_chunks": int((met & (sz > 40)).sum()),
                "linker_atoms_in_flowed_chunks": int(flowed_linker.sum()),
                "mutable_atoms_in_flowed_chunks": int((mut & (flowed_metal | flowed_linker)).sum()),
                "mutable_atoms_total": int(mut.sum()),
                "mutable_metal_single_atom_sbu": int((mut & met & (sz == 1)).sum()),
            }
        except Exception as e:  # noqa: BLE001
            r["sbu_error"] = f"{type(e).__name__}: {str(e)[:80]}"
    return r


def _work_arc(a) -> dict | None:
    mid, with_sbu = a
    try:
        txt = _zip_text(mid)
        if txt is None:
            return None
        from ase.io import read
        import io

        return {"id": mid, **_census_atoms(read(io.StringIO(txt), format="cif"), with_sbu)}
    except Exception:  # noqa: BLE001
        return None


def _work_file(a) -> dict | None:
    path, with_sbu = a
    try:
        from ase.io import read

        return {"id": Path(path).stem, **_census_atoms(read(path), with_sbu)}
    except Exception:  # noqa: BLE001
        return None


def aggregate(rows: list[dict], name: str) -> dict:
    rows = [r for r in rows if r]
    if not rows:
        return {"name": name, "n_structures": 0}
    N = np.array([r["n"] for r in rows], dtype=np.float64)
    C = np.array([r["cls"] for r in rows], dtype=np.float64)  # (S, 7)
    frac = C / N[:, None]
    elem_atoms: Counter = Counter()
    elem_mofs: Counter = Counter()
    term_elem: Counter = Counter()
    het_parent: Counter = Counter()
    for r in rows:
        for k, v in r["elem"].items():
            elem_atoms[int(k)] += v
        for k in r["elem"]:
            elem_mofs[int(k)] += 1
        for k, v in r["term_by_elem"].items():
            term_elem[int(k)] += v
        for k, v in r["term_het_by_parent"].items():
            het_parent[int(k)] += v
    tot_atoms = float(N.sum())
    metals = {z: c for z, c in elem_atoms.items() if z not in E.NONMETAL_Z}
    met_total = float(sum(metals.values())) or 1.0
    m2s, m3s = set(E.M2), set(E.M3)
    has_m2 = np.array([any(int(z) in m2s for z in r["elem"]) for r in rows])
    has_m3 = np.array([any(int(z) in m3s for z in r["elem"]) for r in rows])
    has_oth = np.array([any((int(z) not in E.NONMETAL_Z) and int(z) not in m2s and int(z) not in m3s for z in r["elem"]) for r in rows])
    n_met_types = np.array([sum(1 for z in r["elem"] if int(z) not in E.NONMETAL_Z) for r in rows])

    def sym(z):
        return E.SYM.get(int(z), f"Z{int(z)}")

    term_tot = float(sum(term_elem.values())) or 1.0
    out = {
        "name": name,
        "n_structures": len(rows),
        "total_atoms": int(tot_atoms),
        "atoms_per_cell_median": float(np.median(N)),
        "metal_elements": {
            "by_atom_share": {sym(z): round(c / met_total, 4) for z, c in sorted(metals.items(), key=lambda kv: -kv[1])[:20]},
            "by_mof_presence": {sym(z): round(elem_mofs[z] / len(rows), 4) for z in sorted(metals, key=lambda z: -elem_mofs[z])[:20]},
        },
        "exchangeable_families": {
            "M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd}": {
                "mofs_with_member": round(float(has_m2.mean()), 4),
                "share_of_metal_atoms": round(sum(metals.get(z, 0) for z in E.M2) / met_total, 4),
                "share_of_all_atoms": round(sum(metals.get(z, 0) for z in E.M2) / tot_atoms, 5),
                "members": {sym(z): round(metals.get(z, 0) / met_total, 4) for z in E.M2},
            },
            "M3+ {Fe,Al,Cr,V,Sc,In}": {
                "mofs_with_member": round(float(has_m3.mean()), 4),
                "share_of_metal_atoms": round(sum(metals.get(z, 0) for z in E.M3) / met_total, 4),
                "share_of_all_atoms": round(sum(metals.get(z, 0) for z in E.M3) / tot_atoms, 5),
                "members": {sym(z): round(metals.get(z, 0) / met_total, 4) for z in E.M3},
            },
            "metals_outside_both_families": {
                "mofs_with_member": round(float(has_oth.mean()), 4),
                "share_of_metal_atoms": round(1.0 - sum(metals.get(z, 0) for z in E.M2 + E.M3) / met_total, 4),
            },
            "mofs_with_any_exchangeable_metal": round(float((has_m2 | has_m3).mean()), 4),
            "mofs_with_mixed_metal_types": round(float((n_met_types > 1).mean()), 4),
        },
        "atom_class_fraction_pooled": {E.CLS_NAME[k]: round(float(C[:, k].sum() / tot_atoms), 5) for k in range(E.N_CLS)},
        "atom_class_fraction_per_mof_median": {E.CLS_NAME[k]: round(float(np.median(frac[:, k])), 5) for k in range(E.N_CLS)},
        "terminal_monovalent_on_carbon": {
            "pooled_fraction_of_atoms": round(float((C[:, E.TERM_H].sum() + C[:, E.TERM_X].sum()) / tot_atoms), 5),
            "per_mof_median_fraction": round(float(np.median(frac[:, E.TERM_H] + frac[:, E.TERM_X])), 5),
            "composition": {sym(z): round(term_elem[z] / term_tot, 5) for z in (1, 9, 17, 35)},
            "mofs_with_any_terminal_halogen_on_C": round(float(np.mean([any(k in (9, 17, 35) for k in r["term_by_elem"]) for r in rows])), 4),
        },
        "terminal_monovalent_on_heteroatom_PINNED": {
            "pooled_fraction_of_atoms": round(float(C[:, E.TERM_HET].sum() / tot_atoms), 5),
            "parent_element_share": {sym(z): round(c / max(sum(het_parent.values()), 1), 4) for z, c in het_parent.most_common(6)},
        },
        "mutable_total": {
            "pooled_fraction_of_atoms": round(float(sum(C[:, k].sum() for k in E.MUTABLE_CLS) / tot_atoms), 5),
            "per_mof_median_fraction": round(float(np.median(sum(frac[:, k] for k in E.MUTABLE_CLS))), 5),
            "per_mof_p90_fraction": round(float(np.quantile(sum(frac[:, k] for k in E.MUTABLE_CLS), 0.9)), 5),
            "pinned_backbone_fraction_pooled": round(float((C[:, E.PIN].sum() + C[:, E.METAL_OTH].sum() + C[:, E.TERM_HET].sum()) / tot_atoms), 5),
        },
    }
    sb = [r["sbu"] for r in rows if "sbu" in r]
    if sb:
        met = sum(s["n_metal_atoms"] for s in sb) or 1
        mut = sum(s["mutable_atoms_total"] for s in sb) or 1
        out["shcf_coverage"] = {
            "n_structures_with_sbu": len(sb),
            "metal_atoms_single_atom_SBU(not_flowed_by_SHCF)": round(sum(s["metal_atoms_single_atom_sbu"] for s in sb) / met, 4),
            "metal_atoms_in_flowed_chunks": round(sum(s["metal_atoms_in_flowed_chunks"] for s in sb) / met, 4),
            "metal_atoms_in_oversized_chunks(>40)": round(sum(s["metal_atoms_in_oversized_chunks"] for s in sb) / met, 4),
            "mutable_atoms_reachable_by_SHCF_chunks": round(sum(s["mutable_atoms_in_flowed_chunks"] for s in sb) / mut, 4),
            "note": "a joint (A,X) stage must also include n==1 metals (--include-single-metals) or those metal sites can never be swapped",
        }
    return out


def sample_arc(n: int, seed: int, csv: Path) -> list[str]:
    import pandas as pd

    df = pd.read_csv(csv)
    ids = df["material_id"].astype(str).tolist()
    rng = np.random.default_rng(seed)
    return [ids[i] for i in rng.permutation(len(ids))[:n]]


def sample_novel(n: int, seed: int, recipes: Path, cifs: Path) -> list[str]:
    cand = []
    with open(recipes) as f:
        for line in f:
            r = json.loads(line)
            if r.get("build_ok") and r.get("strict_novel") and r.get("cif_path"):
                p = cifs / Path(r["cif_path"]).name
                if p.is_file():
                    cand.append(str(p))
    rng = np.random.default_rng(seed)
    return [cand[i] for i in rng.permutation(len(cand))[:n]], len(cand)


def census(jobs, worker, workers, init=None, initargs=()):
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=init, initargs=initargs) as ex:
        for k, r in enumerate(ex.map(worker, jobs, chunksize=8), 1):
            rows.append(r)
            if k % 200 == 0:
                print(f"  {k}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=HERE / "results" / "step1_audit.json")
    ap.add_argument("--arc-zip", type=Path, default=DEFAULT_ZIP)
    ap.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN)
    ap.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES)
    ap.add_argument("--novel-cifs", type=Path, default=DEFAULT_CIFS)
    ap.add_argument("--n-arc", type=int, default=2000)
    ap.add_argument("--n-novel", type=int, default=600)
    ap.add_argument("--bridge-dir", type=Path, default=None, help="PRAGYA: audit the EXACT n=60 UMA panel")
    ap.add_argument("--n-panel", type=int, default=60)
    ap.add_argument("--panel-seed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-sbu", action="store_true")
    args = ap.parse_args()
    SB.assert_writable(args.out)
    snap = SB.snapshot()
    result: dict = {"protected_files_sha_before": {k: v for k, v in snap.items()}}

    print("[A] code / training-pair contract", flush=True)
    result["code_audit"] = audit_code()
    print(json.dumps(result["code_audit"], indent=1)[:3000], flush=True)

    result["census"] = {}
    if args.n_arc > 0 and args.arc_zip.is_file():
        print(f"[B-i] ARC train sample n={args.n_arc}", flush=True)
        ids = sample_arc(args.n_arc, args.seed, args.train_csv)
        rows = census([(i, not args.no_sbu) for i in ids], _work_arc, args.workers, _init_zip, (str(args.arc_zip),))
        result["census"]["arc_train_sample"] = aggregate(rows, f"ARC-MOF train split, seeded random sample (n={sum(1 for r in rows if r)}/{len(ids)})")
    elif args.n_arc > 0:
        result["census"]["arc_train_sample"] = {"skipped": f"missing {args.arc_zip}"}

    if args.n_novel > 0 and args.recipes.is_file():
        print(f"[B-ii] strictly-novel PORMake builds n={args.n_novel}", flush=True)
        paths, n_all = sample_novel(args.n_novel, args.seed, args.recipes, args.novel_cifs)
        rows = census([(p, not args.no_sbu) for p in paths], _work_file, args.workers)
        result["census"]["strict_novel_pormake_sample"] = aggregate(
            rows, f"strictly-novel PORMake builds (shared_cache; {n_all} available locally), seeded sample n={len(paths)}"
        )
        # the 60-structure seeded subset of that pool, mimicking the panel size
        rows60 = rows[: args.n_panel]
        result["census"]["strict_novel_pormake_first60_proxy"] = aggregate(rows60, f"first {len(rows60)} of the seeded novel sample (proxy panel size)")

    if args.bridge_dir is not None:
        print(f"[B-iii] EXACT n={args.n_panel} UMA panel from {args.bridge_dir}", flush=True)
        sys.path.insert(0, str(AFTER_BREAK / "paper_artifacts"))
        from run_uma_scaled_panel import gather_strict_novel_panel

        items = gather_strict_novel_panel(args.bridge_dir.resolve(), args.n_panel, args.panel_seed)
        rows = census([(it["as_assembled"], not args.no_sbu) for it in items], _work_file, args.workers)
        result["census"]["uma_panel_60_exact"] = aggregate(rows, f"exact UMA strict-novel panel n={len(items)} (As-Assembled PORMake CIFs)")
        result["panel_query_ids"] = [it["query_id"] for it in items]

    result["protected_files_check"] = SB.verify_unchanged(snap)
    result.pop("protected_files_sha_before", None)
    SB.write_json(args.out, result)
    md = render_md(result)
    SB.write_text(args.out.with_suffix(".md"), md)
    print(md)
    print(f"wrote {args.out}")


def render_md(res: dict) -> str:
    L = ["# Step 1 audit (read-only)\n"]
    ca = res["code_audit"]
    L.append("## A. SHCF code / training-pair contract\n")
    L.append(f"* node atom-type feature: `{ca['node_features']['atom_type']}`")
    L.append(f"* outputs: {ca['node_features']['atom_type_is_output']}")
    tp = ca["training_pair"]
    L.append(f"* training pair: **{tp['pair_type']}**; PORMake used in pairs: `{tp['x0_uses_PORMake']}`; `make_x0` touches z: `{tp['make_x0_touches_z']}`")
    L.append(f"* paper SHCF recipe (`{ca['paper_shcf_recipe']['tag']}`): `{ca['paper_shcf_recipe']['train_flags']}` -> {ca['paper_shcf_recipe']['consequence']}")
    rp = ca.get("runtime_probe", {})
    L.append(f"* runtime probe: {rp}")
    for key, c in res["census"].items():
        if "skipped" in c or c.get("n_structures", 0) == 0:
            L.append(f"\n## B. {key}: {c}\n")
            continue
        L.append(f"\n## B. {c['name']}\n")
        fam = c["exchangeable_families"]
        L.append("| quantity | value |\n|---|---|")
        for fk in ("M2+ {Zn,Cu,Co,Ni,Mg,Mn,Cd}", "M3+ {Fe,Al,Cr,V,Sc,In}"):
            f = fam[fk]
            L.append(f"| MOFs containing a member of {fk} | {100 * f['mofs_with_member']:.1f}% |")
            L.append(f"| share of metal atoms in {fk} | {100 * f['share_of_metal_atoms']:.1f}% (members {f['members']}) |")
        L.append(f"| metals outside both families (MOFs / metal atoms) | {100 * fam['metals_outside_both_families']['mofs_with_member']:.1f}% / {100 * fam['metals_outside_both_families']['share_of_metal_atoms']:.1f}% |")
        L.append(f"| MOFs with any exchangeable metal | {100 * fam['mofs_with_any_exchangeable_metal']:.1f}% |")
        t = c["terminal_monovalent_on_carbon"]
        L.append(f"| terminal -H/-F/-Cl/-Br ON CARBON: fraction of atoms (pooled / per-MOF median) | {100 * t['pooled_fraction_of_atoms']:.2f}% / {100 * t['per_mof_median_fraction']:.2f}% |")
        L.append(f"| ... composition | {t['composition']}; MOFs with a terminal halogen on C: {100 * t['mofs_with_any_terminal_halogen_on_C']:.1f}% |")
        h = c["terminal_monovalent_on_heteroatom_PINNED"]
        L.append(f"| terminal H/X on a heteroatom (O-H, N-H, M-X; PINNED) | {100 * h['pooled_fraction_of_atoms']:.2f}% ({h['parent_element_share']}) |")
        m = c["mutable_total"]
        L.append(f"| ALL mutable atoms (valence_masked): pooled / median / p90 | {100 * m['pooled_fraction_of_atoms']:.2f}% / {100 * m['per_mof_median_fraction']:.2f}% / {100 * m['per_mof_p90_fraction']:.2f}% |")
        L.append(f"| metal elements by atom share | {c['metal_elements']['by_atom_share']} |")
        if "shcf_coverage" in c:
            L.append(f"| SHCF coverage | {c['shcf_coverage']} |")
    L.append(f"\nprotected files unchanged: `{res['protected_files_check']['ok']}` ({res['protected_files_check']['n_present']} hashed)\n")
    return "\n".join(L)


if __name__ == "__main__":
    main()
