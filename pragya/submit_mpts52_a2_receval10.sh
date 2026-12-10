#!/usr/bin/env bash
# Submit A2 Langevin RecEval on 10 MPTS-52 test structures (GPU, ~hours not days).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs
echo "Dataset reminder: A2 was trained on mpts_52 (MPTS-52), not mp_20."
echo "Submitting A2 RecEval spot-check (10 structures) ..."
qsub pragya/eval_mpts52_a2_receval_spotcheck10.pbs
echo "Log: pragya/logs/mpts52_a2_receval_spotcheck10.log"
