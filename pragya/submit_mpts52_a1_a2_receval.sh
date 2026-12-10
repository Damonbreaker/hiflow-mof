#!/usr/bin/env bash
# Submit A1 + A2 RecEval on MPTS-52.
#   bash pragya/submit_mpts52_a1_a2_receval.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A1 RecEval ..."
qsub pragya/eval_mpts52_a1_receval.pbs

echo "Submitting A2 RecEval ..."
qsub pragya/eval_mpts52_a2_receval.pbs

echo "Done."
qstat -u "$USER" 2>/dev/null | grep -iE 'receval|a1_re|a2_re' || qstat -u "$USER" 2>/dev/null | head -20
