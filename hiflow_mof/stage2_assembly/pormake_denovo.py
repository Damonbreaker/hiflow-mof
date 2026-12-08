#!/usr/bin/env python3
"""De novo PORMake assembly of ARC recipes ``metal;;oA|oB;;topo`` (no template copy).

ARC (DB0 / Boyd-Woo) codes ``m2``, ``o10`` ... are NOT PORMake building-block names (PORMake ships
``N*``/``E*``), so ``pm.Database().get_bb("m2")`` always fails. Topologies are RCSR names and ~99.9%
of ARC train rows resolve in ``pm.Database().get_topo``. This script closes the BB gap from data:

  1. code -> BB library: decompose up to ``--max-donors`` ARC train CIFs containing each code with
     ``pormake.experimental.decomposer.MOFDecomposer``; an organic code maps to the metal-free fragment
     hash that recurs across its donors (consensus), a metal code maps to the metal-containing
     fragment per connection number (donors with the target topology first).
  2. build: place metal / organic nodes on the RCSR node types with matching connection number
     (lowest Locator RMSD), 2-c organic codes on the edges (alternating when two linkers share one
     edge type), ``pm.Builder().build`` -> P1 CIF.
  3. accept only if every recipe code is used, node RMSD <= ``--max-rmsd``, natoms <= ``--max-atoms``.

Runs in its own interpreter (pormake needs jax + pymatgen; keep it out of the torch env) and only
needs ase/numpy/pormake - no pandas.

  python pormake_denovo.py --jobs jobs.jsonl --out-dir <bridge>/pormake_denovo \
      --pool-mofid mofid_arc_co2_wc_train.csv --arc-zip ARCMOF_20230516.zip --workers 8

jobs.jsonl lines: {"recipe": "m3;;o8|o16;;pcu", "out": "/abs/path.cif"}
writes <out-dir>/denovo_results.jsonl (one line per job) and denovo_summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import pickle
import shutil
import signal
import sys
import tempfile
import time
import warnings
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)

METALS = set(
    "Li Be Na Mg Al K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn "
    "Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi U".split()
)


def pormake_status() -> dict:
    try:
        import pormake as pm

        db = pm.Database()
        st = {"importable": True, "version": getattr(pm, "__version__", "?")}
        try:
            db.get_topo("pcu")
            st["topo_pcu"] = True
        except Exception:
            st["topo_pcu"] = False
        try:
            db.get_bb("m2")
            st["arc_code_is_bb"] = True
        except Exception:
            st["arc_code_is_bb"] = False
        try:
            from pormake.experimental.decomposer import MOFDecomposer  # noqa: F401

            st["decomposer"] = True
        except Exception:
            st["decomposer"] = False
        return st
    except Exception as e:
        return {"importable": False, "error": f"{type(e).__name__}:{e}"}


def parse_recipe(recipe: str) -> tuple[str, list[str], str]:
    parts = (str(recipe).split(";;") + ["", "", ""])[:3]
    return parts[0], [x for x in parts[1].split("|") if x], parts[2]


def load_pool(path: Path) -> list[dict]:
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("ok", "1")) not in ("1", "1.0", "True"):
                continue
            if not r.get("metal_key") or not r.get("topology"):
                continue
            rows.append(
                {
                    "material_id": r["material_id"],
                    "metal": r["metal_key"],
                    "linkers": [x for x in str(r.get("linker_set", "")).split("|") if x],
                    "topo": r["topology"],
                    # .sym.N variants carry functional-group decorations on the fragments
                    "sym": ".sym." in r["material_id"],
                }
            )
    return rows


def _formula(sym: list[str]) -> str:
    c = Counter(sym)
    return "".join(f"{k}{c[k]}" for k in sorted(c))


# ---------------------------------------------------------------- decomposition (worker-safe)
_ZF = None
_ZMAP: dict[str, str] = {}


def _zinit(zip_path: str) -> None:
    global _ZF, _ZMAP
    _ZF = zipfile.ZipFile(zip_path)
    _ZMAP = {Path(n).stem: n for n in _ZF.namelist() if n.endswith(".cif")}


def _zread(mid: str) -> str | None:
    name = _ZMAP.get(mid) or (_ZMAP.get(mid[: -len("_repeat")]) if mid.endswith("_repeat") else None)
    return None if name is None else _ZF.read(name).decode("utf-8", errors="replace")


def _decompose(mid: str) -> tuple[str, list | None, str]:
    """-> (mid, [(hash, symbols, positions, n_cp, has_metal)], err)."""
    from pormake.experimental.decomposer import MOFDecomposer, estimate_atoms_dimension, hash_atoms

    txt = _zread(mid)
    if txt is None:
        return mid, None, "cif_missing"
    with tempfile.NamedTemporaryFile("w", suffix=".cif", delete=False) as f:
        f.write(txt)
        tmp = f.name
    try:
        signal.alarm(60)
        d = MOFDecomposer(tmp)
        d.cleanup()
        out = []
        for a in d.building_blocks:
            sym = a.get_chemical_symbols()
            if estimate_atoms_dimension(a) != 0:
                continue
            ncp = int(sum(s == "X" for s in sym))
            out.append(
                (
                    int(hash_atoms(a)),
                    list(sym),
                    np.asarray(a.get_positions(), dtype=np.float64),
                    ncp,
                    any(s in METALS for s in sym),
                )
            )
        signal.alarm(0)
        return mid, out, ""
    except Exception as e:
        signal.alarm(0)
        return mid, None, f"decomp:{type(e).__name__}:{str(e)[:80]}"
    finally:
        os.unlink(tmp)


def _alarm(signum, frame):
    raise TimeoutError("timeout")


def _winit(zip_path: str) -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(1)
    except Exception:
        pass
    signal.signal(signal.SIGALRM, _alarm)
    _zinit(zip_path)


# ---------------------------------------------------------------- library
class Library:
    def __init__(self, pool: list[dict], max_donors: int):
        self.pool = pool
        self.max_donors = max_donors
        self.by_code: dict[str, list[dict]] = defaultdict(list)
        self.by_metal: dict[str, list[dict]] = defaultdict(list)
        for r in pool:
            self.by_metal[r["metal"]].append(r)
            for c in set(r["linkers"]):
                self.by_code[c].append(r)
        self.frags: dict[str, list | None] = {}

    def donors_for_code(self, code: str) -> list[str]:
        rows = self.by_code.get(code, [])
        rows = sorted(rows, key=lambda r: (r["sym"], set(r["linkers"]) != {code}))
        return [r["material_id"] for r in rows[: self.max_donors]]

    def donors_for_metal(self, metal: str, topo: str) -> list[str]:
        rows = sorted(self.by_metal.get(metal, []), key=lambda r: r["sym"])
        same = [r for r in rows if r["topo"] == topo]
        rest = [r for r in rows if r["topo"] != topo]
        return [r["material_id"] for r in (same[: self.max_donors] + rest[: self.max_donors])]

    def _organic_sets(self) -> dict[str, dict[int, tuple]]:
        if not hasattr(self, "_osets"):
            self._osets = {
                m: {_formula(sym): (sym, pos, ncp) for _h, sym, pos, ncp, has_m in fr if not has_m and ncp >= 2}
                for m, fr in self.frags.items()
                if fr
            }
            df: Counter = Counter()
            for hs in self._osets.values():
                df.update(hs.keys())
            self._df = df
            self._resolved: dict[str, int] = {}
        return self._osets

    def organic_bb(self, code: str, _depth: int = 0):
        """Code-specific metal-free fragment -> ((symbols, pos, ncp), "") or (None, reason).

        score(h) = P(h | donor has code) - P(h | any decomposed donor); fragments already resolved
        for a co-linker in the same donor are explained away first.
        """
        osets = self._organic_sets()
        if code in self._resolved:
            h = self._resolved[code]
            for hs in osets.values():
                if h in hs:
                    return hs[h], ""
        donors = [m for m in self.donors_for_code(code) if m in osets]
        if not donors:
            return None, "no_donor_frag"
        rows = {r["material_id"]: r for r in self.by_code.get(code, [])}
        plain = [m for m in donors if not rows[m]["sym"]]
        if plain:
            donors = plain
        cnt: Counter = Counter()
        rep: dict[int, tuple] = {}
        for m in donors:
            hs = dict(osets[m])
            co = [c for c in set(rows[m]["linkers"]) if c != code]
            for c in co:
                hc = self._resolved.get(c)
                if hc is None and _depth == 0:
                    frag, _ = self.organic_bb(c, _depth=1)
                    hc = self._resolved.get(c)
                if hc is not None and len(hs) > 1:
                    hs.pop(hc, None)
            for h, v in hs.items():
                cnt[h] += 1
                rep.setdefault(h, v)
        if not cnt:
            return None, "no_organic_frag"
        n_all = max(len(osets), 1)
        nd = len(donors)
        score = {h: cnt[h] / nd - self._df[h] / n_all for h in cnt}
        ranked = sorted(cnt, key=lambda h: (-score[h], -cnt[h]))
        best = ranked[0]
        if nd >= 2 and cnt[best] / nd < 0.5:
            return None, "no_consensus"
        if len(ranked) > 1 and score[best] - score[ranked[1]] < 0.05:
            return None, "ambiguous"
        self._resolved[code] = best
        return rep[best], ""

    def metal_bbs(self, metal: str, topo: str) -> dict[int, tuple]:
        """ncp -> most frequent metal fragment (symbols, pos, ncp), same-topology donors first."""
        by_cn: dict[int, Counter] = defaultdict(Counter)
        rep: dict[str, tuple] = {}
        sym_ids = {r["material_id"] for r in self.by_metal.get(metal, []) if r["sym"]}
        for k, m in enumerate(self.donors_for_metal(metal, topo)):
            w = (3 if k < self.max_donors else 1) * (1 if m in sym_ids else 4)
            for _h, sym, pos, ncp, has_m in self.frags.get(m) or []:
                if has_m and ncp >= 3:
                    h = _formula(sym)
                    by_cn[ncp][h] += w
                    rep.setdefault(h, (sym, pos, ncp))
        return {cn: rep[c.most_common(1)[0][0]] for cn, c in by_cn.items()}


# ---------------------------------------------------------------- build (worker)
def _to_bb(frag: tuple, name: str, tmpdir: str):
    import pormake as pm

    sym, pos, _ = frag
    p = os.path.join(tmpdir, f"{name}.xyz")
    with open(p, "w") as f:
        f.write(f"{len(sym)}\n{name}\n")
        for s, (x, y, z) in zip(sym, pos):
            f.write(f"{s} {x:.6f} {y:.6f} {z:.6f}\n")
    return pm.BuildingBlock(p)


def _min_dist(atoms) -> float:
    from ase.neighborlist import neighbor_list

    d = neighbor_list("d", atoms, 2.0)
    return float(d.min()) if len(d) else 9.0


def build_one(job: dict) -> dict:
    """job: recipe, out, metal_frags{ncp:frag}, org_frags{code:frag}, max_rmsd, max_atoms."""
    import pormake as pm
    from ase.io import read

    res = {"recipe": job["recipe"], "out": job["out"], "ok": False, "error": ""}
    metal, linkers, topo = parse_recipe(job["recipe"])
    t0 = time.time()
    try:
        signal.alarm(int(job.get("timeout", 120)))
        db = pm.Database()
        try:
            T = db.get_topo(topo)
        except Exception:
            res["error"] = "topo_missing"
            return res
        loc = pm.Locator()
        tmp = tempfile.mkdtemp(prefix="pmdn_")
        metal_bbs = {cn: _to_bb(f, f"M{cn}", tmp) for cn, f in job["metal_frags"].items()}
        org = {c: _to_bb(f, f"O_{c}", tmp) for c, f in job["org_frags"].items()}
        org_nodes = {c: b for c, b in org.items() if b.n_connection_points > 2}
        org_edges = [c for c in dict.fromkeys(linkers) if c in org and org[c].n_connection_points == 2]

        node_types = [int(t) for t in T.unique_node_types]
        cns = [int(c) for c in T.unique_cn]
        node_bbs: dict[int, object] = {}
        used: set[str] = set()
        rmsd: dict[int, float] = {}

        def _rms(t, b):
            return float(loc.calculate_rmsd(T.unique_local_structures[t], b))

        # metal first on the best-fitting node type with matching CN
        mcands = [(t, cn) for t, cn in zip(node_types, cns) if cn in metal_bbs]
        if not mcands:
            res["error"] = f"cn_mismatch_metal:{sorted(metal_bbs)}vs{cns}"
            return res
        tm = min(mcands, key=lambda tc: _rms(tc[0], metal_bbs[tc[1]]))[0]
        node_bbs[tm] = metal_bbs[cns[node_types.index(tm)]]
        used.add(metal)
        for t, cn in zip(node_types, cns):
            if t in node_bbs:
                continue
            oc = [c for c, b in org_nodes.items() if b.n_connection_points == cn]
            oc = sorted(oc, key=lambda c: (c in used, _rms(t, org_nodes[c])))
            if oc:
                node_bbs[t] = org_nodes[oc[0]]
                used.add(oc[0])
            elif cn in metal_bbs:
                node_bbs[t] = metal_bbs[cn]
            else:
                res["error"] = f"cn_mismatch_node:{cn}"
                return res
        for t, b in node_bbs.items():
            rmsd[t] = _rms(t, b)
        if max(rmsd.values()) > float(job.get("max_rmsd", 0.35)):
            res["error"] = f"rmsd:{max(rmsd.values()):.3f}"
            return res

        bbs = T.n_slots * [None]
        for i in T.node_indices:
            bbs[i] = node_bbs[int(T.node_types[i])].copy()
        if org_edges:
            for k, i in enumerate(T.edge_indices):
                c = org_edges[k % len(org_edges)]
                bbs[i] = org[c].copy()
            used.update(org_edges)
        missing = [c for c in set(linkers) if c not in used]
        if missing:
            res["error"] = f"code_unused:{'|'.join(sorted(missing))}"
            return res
        n_est = sum(len(b.atoms) for b in bbs if b is not None)
        if n_est > int(job.get("max_atoms", 2000)) * 1.5:
            res["error"] = f"too_large:{n_est}"
            return res
        if job.get("precheck"):
            # buildability pre-check: everything deterministic (topology exists, metal/linker fragments with a
            # consensus, CN match, node RMSD <= max_rmsd, every linker code used, size estimate) has passed;
            # only the geometric build itself (clash / builder exceptions / timeout) is left untested.
            shutil.rmtree(tmp, ignore_errors=True)
            res.update(ok=True, precheck=True, rmsd_max=float(max(rmsd.values())), n_est=int(n_est),
                       sec=round(time.time() - t0, 2))
            return res
        mof = pm.Builder().build(T, bbs)
        Path(job["out"]).parent.mkdir(parents=True, exist_ok=True)
        mof.write_cif(job["out"])
        if not Path(job["out"]).is_file():
            res["error"] = "write_cif_failed"
            return res
        atoms = read(job["out"])
        if len(atoms) > int(job.get("max_atoms", 2000)):
            os.unlink(job["out"])
            res["error"] = f"too_large:{len(atoms)}"
            return res
        md = _min_dist(atoms)
        if md < float(job.get("min_dist_accept", 0.5)):
            os.unlink(job["out"])
            res["error"] = f"clash:{md:.2f}"
            return res
        res.update(
            ok=True,
            natoms=int(len(atoms)),
            min_dist=md,
            rmsd_max=float(max(rmsd.values())),
            sec=round(time.time() - t0, 2),
        )
        return res
    except Exception as e:
        res["error"] = f"build:{type(e).__name__}:{str(e)[:100]}"
        return res
    finally:
        signal.alarm(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=Path, help="jsonl with recipe + out")
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--pool-mofid", type=Path)
    ap.add_argument("--arc-zip", type=Path)
    ap.add_argument("--max-donors", type=int, default=10)
    ap.add_argument("--min-dist-accept", type=float, default=0.5)
    ap.add_argument("--max-rmsd", type=float, default=0.35)
    ap.add_argument("--max-atoms", type=int, default=2000)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--status", action="store_true", help="print pormake status JSON and exit")
    ap.add_argument(
        "--precheck",
        action="store_true",
        help="buildability pre-check only: run the library lookup + topology/CN/RMSD/code checks WITHOUT building; "
        "writes precheck_results.jsonl / precheck_summary.json (denovo_results.jsonl is left untouched)",
    )
    args = ap.parse_args()

    st = pormake_status()
    if args.status:
        print(json.dumps(st))
        return
    if not st.get("importable"):
        raise SystemExit(f"pormake not importable: {st}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [json.loads(l) for l in args.jobs.read_text().splitlines() if l.strip()]
    pool = load_pool(args.pool_mofid)
    lib = Library(pool, args.max_donors)
    print(f"[denovo] pormake {st} jobs={len(jobs)} pool={len(pool)}", flush=True)

    need: set[str] = set()
    for j in jobs:
        metal, linkers, topo = parse_recipe(j["recipe"])
        need.update(lib.donors_for_metal(metal, topo))
        for c in linkers:
            need.update(lib.donors_for_code(c))
    cache_path = args.out_dir / "bb_frag_cache.pkl"
    if cache_path.is_file():
        lib.frags.update(pickle.loads(cache_path.read_bytes()))
    todo = sorted(m for m in need if m not in lib.frags)
    t0 = time.time()
    n_err = 0
    with ProcessPoolExecutor(args.workers, initializer=_winit, initargs=(str(args.arc_zip),)) as ex:
        for k, (mid, frags, err) in enumerate(ex.map(_decompose, todo, chunksize=4)):
            lib.frags[mid] = frags
            n_err += int(frags is None)
            if (k + 1) % 200 == 0:
                print(f"[denovo] decomposed {k+1}/{len(todo)} err={n_err} {time.time()-t0:.0f}s", flush=True)
    cache_path.write_bytes(pickle.dumps(lib.frags))
    print(f"[denovo] donors decomposed {len(todo)} (cached {len(need)-len(todo)}) err={n_err}", flush=True)

    build_jobs, results = [], []
    for j in jobs:
        metal, linkers, topo = parse_recipe(j["recipe"])
        base = {"recipe": j["recipe"], "out": j["out"], "ok": False}
        mf = lib.metal_bbs(metal, topo)
        if not mf:
            results.append({**base, "error": "no_metal_frag"})
            continue
        org, err = {}, ""
        for c in dict.fromkeys(linkers):
            frag, e = lib.organic_bb(c)
            if frag is None:
                err = f"linker_{e}:{c}"
                break
            org[c] = frag
        if err:
            results.append({**base, "error": err})
            continue
        build_jobs.append(
            {
                **j,
                "metal_frags": mf,
                "org_frags": org,
                "max_rmsd": args.max_rmsd,
                "max_atoms": args.max_atoms,
                "min_dist_accept": args.min_dist_accept,
                "timeout": args.timeout,
                "precheck": bool(args.precheck),
            }
        )
    print(f"[denovo] building {len(build_jobs)} (pre-build fails {len(results)})", flush=True)
    with ProcessPoolExecutor(args.workers, initializer=_winit, initargs=(str(args.arc_zip),)) as ex:
        for k, r in enumerate(ex.map(build_one, build_jobs, chunksize=1)):
            results.append(r)
            if (k + 1) % 25 == 0:
                print(f"[denovo] built {k+1}/{len(build_jobs)} ok={sum(x['ok'] for x in results)}", flush=True)

    stem = "precheck" if args.precheck else "denovo"
    with open(args.out_dir / f"{stem}_results.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    errs = Counter(str(r.get("error", "")).split(":")[0] for r in results if not r["ok"])
    summ = {
        "pormake": st,
        "n_jobs": len(jobs),
        "n_ok": int(sum(r["ok"] for r in results)),
        "ok_rate": float(np.mean([r["ok"] for r in results])) if results else 0.0,
        "fail_reasons": dict(errs.most_common()),
        "mean_min_dist_ok": float(np.mean([r["min_dist"] for r in results if r["ok"] and "min_dist" in r]))
        if any(r["ok"] and "min_dist" in r for r in results)
        else None,
        "sec": round(time.time() - t0, 1),
    }
    summ["precheck"] = bool(args.precheck)
    (args.out_dir / f"{stem}_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2), flush=True)


if __name__ == "__main__":
    sys.exit(main())
