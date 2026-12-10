#!/usr/bin/env python3
"""Inventory of every ablation run: finished, resumable, never started, or running.

    python after_break/ablation_compare/status_all.py --jobs-root $HYDRA_JOBS/singlerun \
        --out after_break/ablation_compare/status.json [--md status.md] [--qstat]

For each registered run directory it reads ``run.metrics.log`` (one dict per epoch),
the checkpoints and the modification time, and decides:

* ``done``       early stopping reached (no val improvement for ``--patience`` epochs) or
                 ``--max-epochs`` reached;
* ``resumable``  stopped before that (walltime kill, crash) and a ``last.ckpt`` exists, so the
                 same submit command continues it;
* ``running``    metrics or checkpoint written in the last ``--running-minutes`` minutes
                 (or the job is in ``qstat``);
* ``no_ckpt``    metrics but no checkpoint (crashed early);
* ``missing``    directory does not exist (never started).

Run directories under the jobs root that are not in the registry are listed too.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import ENTRIES  # noqa: E402

_LINE = re.compile(r"\[metrics\]\[INFO\] - (\{.*\})\s*$")


_EPOCH_CHUNK = re.compile(r"^\s*(\d+)\s*\|\s*(TRAIN|VAL)\s*\|(.*)$", re.S)


def _parse_epoch_lines(text: str, by_epoch: dict[int, dict]) -> None:
    """``EPOCH 0240 | VAL | loss=0.66 | flow_coord_loss=... `` (lines may be glued together)."""
    for chunk in text.split("EPOCH ")[1:]:
        m = _EPOCH_CHUNK.match(chunk.split("\n", 1)[0])
        if not m:
            continue
        ep, split, rest = int(m.group(1)), m.group(2), m.group(3)
        d = by_epoch.setdefault(ep, {"epoch": ep})
        for kv in rest.split("|"):
            if "=" not in kv:
                continue
            k, v = kv.split("=", 1)
            try:
                val = float(v.strip())
            except ValueError:
                continue
            k = k.strip()
            if split == "VAL":
                d["val_loss" if k == "loss" else (k if k.startswith("val_") else "val_" + k)] = val
            elif k == "loss":
                d["train_loss"] = val


def read_metrics(path: Path) -> dict[int, dict]:
    by_epoch: dict[int, dict] = {}
    if not path.is_file():
        return by_epoch
    text = path.read_text(errors="replace")
    for line in text.splitlines():
        m = _LINE.search(line)
        if not m:
            continue
        try:
            d = ast.literal_eval(m.group(1))
        except Exception:
            continue
        if "epoch" in d:
            by_epoch.setdefault(int(d["epoch"]), {}).update(d)
    _parse_epoch_lines(text, by_epoch)
    return by_epoch


def find_metrics(run: Path) -> Path | None:
    for cand in (run / "run.metrics.log", *run.glob("*/run.metrics.log")):
        if cand.is_file():
            return cand
    return None


def inspect(run: Path, patience: int, max_epochs: int, running_minutes: float, qjobs: str, jobs=()) -> dict:
    out: dict = {"path": str(run)}
    if not run.is_dir():
        out["status"] = "missing"
        return out
    ckpts = sorted(run.glob("epoch=*.ckpt"), key=lambda p: p.stat().st_mtime)
    last = run / "last.ckpt"
    mpath = find_metrics(run)
    ep = read_metrics(mpath) if mpath else {}
    mtimes = [p.stat().st_mtime for p in ([last] if last.exists() else []) + ckpts + ([mpath] if mpath else [])]
    age_min = (time.time() - max(mtimes)) / 60 if mtimes else None
    ck_ep = [int(m.group(1)) for c in ckpts if (m := re.search(r"epoch=(\d+)", c.name))]
    out.update(
        n_ckpt=len(ckpts), has_last=last.exists(), epochs=(max(ep) + 1) if ep else 0,
        ckpt_epoch=max(ck_ep) if ck_ep else None,
        age_minutes=None if age_min is None else round(age_min, 1),
    )
    vals = {e: d["val_loss"] for e, d in ep.items() if "val_loss" in d}
    if vals:
        be = min(vals, key=vals.get)
        out.update(best_val_loss=vals[be], best_epoch=be, last_val_loss=vals[max(vals)],
                   epochs_since_best=max(vals) - be)
        final = ep[max(vals)]
        out["last_metrics"] = {k: round(v, 5) for k, v in final.items()
                               if isinstance(v, (int, float)) and k.startswith("val_")}
        out["best_metrics"] = {k: v for k, v in ep[be].items() if isinstance(v, (int, float)) and k.startswith("val_")}
    in_queue = any(f" {j} " in qjobs or f" {j}*" in qjobs or f" {j[:8]}" in qjobs for j in jobs) if qjobs else False
    finished = bool(vals) and (out["epochs_since_best"] >= patience or out["epochs"] >= max_epochs)
    if in_queue:
        out["status"] = "running"
    elif finished:
        out["status"] = "done"
    elif age_min is not None and age_min < running_minutes:
        out["status"] = "running"
    elif not ckpts and not last.exists():
        out["status"] = "no_ckpt" if ep else "missing"
    else:
        out["status"] = "resumable" if last.exists() or ckpts else "no_ckpt"
    return out


def qstat_names() -> str:
    try:
        txt = subprocess.run(["qstat", "-u", __import__("os").environ.get("USER", "")],
                             capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return ""
    return txt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--md", default="")
    ap.add_argument("--patience", type=int, default=50)
    ap.add_argument("--max-epochs", type=int, default=3000)
    ap.add_argument("--running-minutes", type=float, default=240,
                    help="a run unfinished and written to this recently counts as running (ab15 epochs take ~2.7 h)")
    ap.add_argument("--qstat", action="store_true", help="also treat queued/running qstat names as running")
    args = ap.parse_args()
    root = Path(args.jobs_root)
    q = qstat_names() if args.qstat else ""

    report: dict = {"jobs_root": str(root), "entries": {}, "unregistered": []}
    known: set[Path] = set()
    for e in ENTRIES:
        rows = {}
        for r in e["runs"]:
            p = root / e["tag"] / r
            known.add(p)
            rows[r] = inspect(p, args.patience, args.max_epochs, args.running_minutes, q, e.get("jobs", ()))
        report["entries"][e["id"]] = {"name": e["name"], "kind": e["kind"], "runs": rows}
    for tag_dir in sorted(root.glob("ablation_*")):
        for sub in sorted(p for p in tag_dir.iterdir() if p.is_dir()):
            if sub not in known and (find_metrics(sub) or list(sub.glob("*.ckpt"))):
                report["unregistered"].append(inspect(sub, args.patience, args.max_epochs, args.running_minutes, q))
    Path(args.out).write_text(json.dumps(report, indent=2))

    lines = ["| id | kind | run | status | epochs | best val (epoch) | since best | best ckpt epoch | age (h) |",
             "|---|---|---|---|---:|---|---:|---:|---:|"]
    for aid, ent in report["entries"].items():
        for r, s in ent["runs"].items():
            bv = f"{s['best_val_loss']:.4g} ({s['best_epoch']})" if "best_val_loss" in s else "-"
            age = f"{s['age_minutes'] / 60:.1f}" if s.get("age_minutes") is not None else "-"
            lines.append(f"| {aid} | {ent['kind']} | {r} | {s['status']} | {s.get('epochs', 0)} | {bv} | "
                         f"{s.get('epochs_since_best', '-')} | {s.get('ckpt_epoch', '-')} | {age} |")
    for s in report["unregistered"]:
        lines.append(f"| ? | ? | {Path(s['path']).parent.name}/{Path(s['path']).name} | {s['status']} | "
                     f"{s.get('epochs', 0)} | - | - | {s.get('ckpt_epoch', '-')} | - |")
    md = "\n".join(lines)
    print(md)
    if args.md:
        Path(args.md).write_text(md + "\n")
    counts: dict[str, int] = {}
    for ent in report["entries"].values():
        for s in ent["runs"].values():
            counts[s["status"]] = counts.get(s["status"], 0) + 1
    print("\nsummary:", counts)


if __name__ == "__main__":
    main()
