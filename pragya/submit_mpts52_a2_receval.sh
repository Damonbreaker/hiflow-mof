#!/usr/bin/env bash
# Submit A2 Langevin RecEval (match_rate / rms_dist) for finished bitwise run.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs
echo "Submitting A2 RecEval (MPTS-52 Langevin + StructureMatcher) ..."
qsub pragya/eval_mpts52_a2_receval.pbs
echo "Log: pragya/logs/mpts52_a2_receval.log"
echo "Expect: RUN_DIR/eval_recon.pt and RUN_DIR/eval_metrics.json"
