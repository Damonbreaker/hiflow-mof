#!/usr/bin/env bash
# Submit MP-20 A2 RecEval spot-check (10 test structures). Train must be done first.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs
echo "Submitting MP-20 A2 RecEval-10 ..."
qsub pragya/eval_mp20_a2_receval_spotcheck10.pbs
echo "Log: pragya/logs/mp20_a2_receval_spotcheck10.log"
