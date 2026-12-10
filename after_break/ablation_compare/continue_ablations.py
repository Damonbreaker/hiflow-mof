#!/usr/bin/env python3
"""Turn status.json into the commands that continue every unfinished ablation.

    python after_break/ablation_compare/continue_ablations.py --status status.json            # dry run
    python after_break/ablation_compare/continue_ablations.py --status status.json --only ab6 ab15_joint
    python after_break/ablation_compare/continue_ablations.py --status status.json --submit   # run them
    python after_break/ablation_compare/continue_ablations.py --status status.json --start-missing

Default: only runs whose status is ``resumable`` (walltime-killed, ``last.ckpt`` present).
``--start-missing`` also lists ablations that never started, and only for the kinds in
``--kinds`` (default flow, so the comparison with Ablation 7 gets filled in). Entries whose
runs are all ``done`` or ``running`` are skipped. Nothing is submitted without ``--submit``.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from registry import BY_ID, NEEDS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--status", required=True)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--kinds", nargs="*", default=["flow"])
    ap.add_argument("--start-missing", action="store_true")
    ap.add_argument("--submit", action="store_true")
    args = ap.parse_args()
    st = json.loads(Path(args.status).read_text())
    root = Path(__file__).resolve().parents[2]

    todo: list[tuple[str, str, str]] = []
    for aid, ent in st["entries"].items():
        if args.only and aid not in args.only:
            continue
        statuses = {r: s["status"] for r, s in ent["runs"].items()}
        reg = BY_ID[aid]
        if "running" in statuses.values():
            print(f"# {aid}: a run is active ({statuses}); skipped")
            continue
        resumable = [r for r, s in statuses.items() if s in ("resumable", "no_ckpt")]
        missing_all = all(s == "missing" for s in statuses.values())
        if resumable:
            reason = f"resumable: {', '.join(resumable)}"
        elif missing_all and args.start_missing and ent["kind"] in args.kinds:
            reason = "never started"
        else:
            if all(s == "done" for s in statuses.values()):
                print(f"# {aid}: done")
            continue
        if not reg["resume"]:
            print(f"# {aid}: {reason}, but no submit command is registered; resubmit its pbs by hand")
            continue
        for need in NEEDS.get(aid, []):
            ns = st["entries"].get(need, {}).get("runs", {})
            if not any(v["status"] == "done" for v in ns.values()):
                print(f"# WARNING {aid} warm-starts from {need}, which has no finished run "
                      f"({ {k: v['status'] for k, v in ns.items()} }); finish {need} first")
        for cmd in reg["resume"]:
            todo.append((aid, reason, cmd))

    if not todo:
        print("# nothing to continue")
        return
    for aid, reason, cmd in todo:
        print(f"# {aid} ({reason})\n{cmd}")
    if args.submit:
        for aid, _, cmd in todo:
            print(f"\n>>> {cmd}", flush=True)
            subprocess.run(cmd, shell=True, cwd=root, check=False)


if __name__ == "__main__":
    main()
