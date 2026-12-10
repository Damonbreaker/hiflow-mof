"""Per-MOF property labels from the raw ODAC25 LMDBs (GCMC + MOF+adsorbate).

Needs ``lmdb``, ``orjson``, ``ase``, ``numpy``, ``pandas`` (no torch). Each
LMDB value is zlib-compressed orjson of an ASE row.

    python after_break/ablation_20_property_flow/build_property_labels.py \\
        --frames /path/Nle150/all_frames.csv \\
        --gcmc-dir  /path/odac25_filtered_train/train/gcmc \\
        --gcmc-dir  /path/val/gcmc \\
        --ads-dir   /path/odac25_filtered_train/train/mof_plus_adsorbate \\
        --ads-dir   /path/val/mof_plus_adsorbate \\
        --out after_break/ablation_20_property_flow/labels/mof_labels.csv \\
        --workers 20

Every partition is processed once and cached under ``--cache`` as a small
pickle, so the run resumes after an interruption. Partitions are read in
parallel; the 401 GB adsorbate set is the slow part (``--max-ads-parts`` caps it).

Labels (one row per ``mof_name``):

``co2_up_20k``     pure-CO2 GCMC uptake at 20 kPa, 300 K (mmol/g, snapshot mean)
``co2_up_mean``    same, averaged over 5/10/20/50 kPa
``h2o_up_mean``    pure-H2O GCMC uptake, averaged over 5/10/20/50 kPa (mmol/g)
``eads_co2_min``   most negative corrected CO2 adsorption energy (eV), frames
                   with exactly one CO2 and no other adsorbate
``eads_co2_mean``  mean of the same frames
``eads_h2o_min`` / ``eads_h2o_mean``   likewise for one H2O
``n_*``            how many snapshots / frames back each value

Reading of the GCMC file name ``<mof>_cut<r>_mol<m>_p<Pa>_t<K>_mof_w_ads_<k>``:
``mol0.00`` is taken as pure CO2 and ``mol-1.00`` as pure H2O, matching the
nco2 / nh2o counts in those rows. Check this against the ODAC25 documentation
before quoting numbers.
"""

from __future__ import annotations

import argparse
import collections
import json
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
import zlib
from pathlib import Path

try:  # optional local fallback install
    sys.path.insert(0, "/tmp/pylib")
except Exception:  # pragma: no cover
    pass

import lmdb
import numpy as np
import orjson
import pandas as pd
from ase.data import atomic_masses

NAME_RE = re.compile(r"^(.*)_cut[\d.]+_mol(-?[\d.]+)_p([\d.]+)_t([\d.]+)_mof_w_ads_(\d+)")
MOF_NAME_BYTES = re.compile(rb'"mof_name":\s*"([^"]+)"')
NAME_BYTES = re.compile(rb'"name":\s*"([^"]+)"')
PRESSURES = (5000.0, 10000.0, 20000.0, 50000.0)


def _open(path: str):
    return lmdb.open(
        path, readonly=True, lock=False, subdir=False, readahead=False, max_readers=4
    )


def scan_gcmc(path: str, targets: set[str]) -> dict:
    out: list[tuple] = []
    seen = 0
    with _open(path).begin() as txn:
        for _, value in txn.cursor():
            raw = zlib.decompress(value)
            seen += 1
            m = NAME_BYTES.search(raw)
            if m is None:
                continue
            nm = NAME_RE.match(m.group(1).decode())
            if nm is None or nm.group(1) not in targets:
                continue
            d = orjson.loads(raw)
            if not isinstance(d, dict) or "data" not in d:
                continue
            dd = d["data"]
            numbers = np.asarray(d["numbers"]["__ndarray__"][2], dtype=int)
            tags = np.asarray(d["tags"]["__ndarray__"][2], dtype=int)
            mass = float(atomic_masses[numbers[tags == 0]].sum())
            out.append(
                (
                    nm.group(1),
                    float(nm.group(2)),
                    float(nm.group(3)),
                    float(nm.group(4)),
                    int(dd.get("nco2") or 0),
                    int(dd.get("nh2o") or 0),
                    mass,
                )
            )
    return {"rows": out, "seen": seen}


def scan_ads(path: str, targets: set[str]) -> dict:
    out: list[tuple] = []
    seen = 0
    with _open(path).begin() as txn:
        for _, value in txn.cursor():
            raw = zlib.decompress(value)
            seen += 1
            m = MOF_NAME_BYTES.search(raw)
            if m is None or m.group(1).decode() not in targets:
                continue
            d = orjson.loads(raw)
            if not isinstance(d, dict) or "data" not in d:
                continue
            dd = d["data"]
            eads = dd.get("energy_ads_corrected")
            if eads is None:
                continue
            out.append(
                (
                    dd["mof_name"],
                    int(dd.get("nco2") or 0),
                    int(dd.get("nh2o") or 0),
                    int(dd.get("nn2") or 0),
                    int(dd.get("no2") or 0),
                    float(eads),
                )
            )
    return {"rows": out, "seen": seen}


def _job(args):
    kind, path, targets, cache = args
    cache_file = Path(cache) / f"{kind}_{Path(path).parent.parent.name}_{Path(path).parent.name}_{Path(path).stem}.pkl"
    if cache_file.exists():
        return str(cache_file), True, 0.0
    t0 = time.time()
    res = (scan_gcmc if kind == "gcmc" else scan_ads)(path, targets)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(res))
    tmp.rename(cache_file)
    return str(cache_file), False, time.time() - t0


def _parts(dirs: list[str], limit: int) -> list[str]:
    files: list[str] = []
    for d in dirs:
        found = sorted(str(p) for p in Path(d).glob("*.aselmdb"))
        files.extend(found[:limit] if limit > 0 else found)
    return files


def aggregate(cache: Path, frames: pd.DataFrame) -> pd.DataFrame:
    gc = collections.defaultdict(lambda: collections.defaultdict(list))
    ads = collections.defaultdict(lambda: {"co2": [], "h2o": []})
    gc_files = ads_files = 0
    for f in sorted(cache.glob("*.pkl")):
        res = pickle.loads(f.read_bytes())
        if f.name.startswith("gcmc_"):
            gc_files += 1
            for mof, mol, p, temp, nco2, nh2o, mass in res["rows"]:
                if temp != 300.0 or mass <= 0:
                    continue
                if mol == 0.0:
                    gc[mof][("co2", p)].append(nco2 / mass * 1000.0)
                elif mol == -1.0:
                    gc[mof][("h2o", p)].append(nh2o / mass * 1000.0)
        else:
            ads_files += 1
            for mof, nco2, nh2o, nn2, no2, e in res["rows"]:
                if nn2 or no2:
                    continue
                if nco2 == 1 and nh2o == 0:
                    ads[mof]["co2"].append(e)
                elif nh2o == 1 and nco2 == 0:
                    ads[mof]["h2o"].append(e)
    print(f"aggregated {gc_files} gcmc + {ads_files} ads partitions")

    mofs = frames.drop_duplicates("mof_name")[["mof_name", "gen_split", "mof_type"]]
    rows = []
    for _, r in mofs.iterrows():
        n = r["mof_name"]
        g = gc.get(n, {})
        row = {"mof_name": n, "gen_split": r["gen_split"], "mof_type": r["mof_type"]}

        def mean_over(kind: str, pressures) -> tuple[float, int]:
            vals = [v for p in pressures for v in g.get((kind, p), [])]
            return (float(np.mean(vals)) if vals else np.nan, len(vals))

        row["co2_up_20k"], row["n_co2_up_20k"] = mean_over("co2", (20000.0,))
        row["co2_up_mean"], row["n_co2_up_mean"] = mean_over("co2", PRESSURES)
        row["h2o_up_mean"], row["n_h2o_up_mean"] = mean_over("h2o", PRESSURES)
        a = ads.get(n, {"co2": [], "h2o": []})
        for key in ("co2", "h2o"):
            vals = a[key]
            row[f"eads_{key}_min"] = float(np.min(vals)) if vals else np.nan
            row[f"eads_{key}_mean"] = float(np.mean(vals)) if vals else np.nan
            row[f"n_eads_{key}"] = len(vals)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--frames", required=True, help="all_frames.csv (mof_name, gen_split, mof_type)")
    ap.add_argument("--gcmc-dir", action="append", default=[])
    ap.add_argument("--ads-dir", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-gcmc-parts", type=int, default=0, help="0 = all")
    ap.add_argument("--max-ads-parts", type=int, default=0, help="0 = all")
    ap.add_argument("--aggregate-only", action="store_true")
    args = ap.parse_args()

    frames = pd.read_csv(args.frames, usecols=["mof_name", "gen_split", "mof_type"])
    targets = set(frames["mof_name"])
    out = Path(args.out)
    cache = Path(args.cache) if args.cache else out.parent / "scan_cache"
    cache.mkdir(parents=True, exist_ok=True)

    jobs = [("gcmc", p, targets, str(cache)) for p in _parts(args.gcmc_dir, args.max_gcmc_parts)]
    jobs += [("ads", p, targets, str(cache)) for p in _parts(args.ads_dir, args.max_ads_parts)]
    print(f"{len(jobs)} partitions, {len(targets)} target MOFs, workers={args.workers}", flush=True)
    if jobs and not args.aggregate_only:
        t0 = time.time()
        with mp.get_context("fork").Pool(min(args.workers, len(jobs))) as pool:
            for i, (f, cached, dt) in enumerate(pool.imap_unordered(_job, jobs), 1):
                print(
                    f"[{i}/{len(jobs)}] {Path(f).name} "
                    f"{'cached' if cached else f'{dt:.0f}s'}  total {time.time() - t0:.0f}s",
                    flush=True,
                )
                if i % 10 == 0 or i == len(jobs):
                    table = aggregate(cache, frames)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    table.to_csv(out, index=False)
    table = aggregate(cache, frames)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    cov = {}
    for col in ("co2_up_20k", "co2_up_mean", "h2o_up_mean", "eads_co2_min", "eads_h2o_min"):
        cov[col] = {
            s: int(table.loc[table.gen_split == s, col].notna().sum())
            for s in ("train", "val", "test")
        }
    cov["n_mofs"] = {s: int((table.gen_split == s).sum()) for s in ("train", "val", "test")}
    (out.parent / "label_coverage.json").write_text(json.dumps(cov, indent=2))
    print(json.dumps(cov, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
