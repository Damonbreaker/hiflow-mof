#!/usr/bin/env bash
# bash after_break/ablation_compare/pragya/submit.sh eval            # all flow ablations vs Ablation 7
# SMOKE=1 ENTRIES="ab7_joint" bash .../submit.sh eval                # 8-query test of one model type
# ENTRIES="ab6+ab15_joint" GEN_QUERIES=200 bash .../submit.sh eval
# DEPEND=190417 bash .../submit.sh eval        # start after the Ablation 7 paper job succeeded
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
mkdir -p after_break/ablation_compare/logs
V="GEN_QUERIES=${GEN_QUERIES:-200},SMOKE=${SMOKE:-0}"
[ -n "${ENTRIES:-}" ] && V+=",ENTRIES=$(echo "$ENTRIES" | tr ' ,' '++')"
for v in UMA_CHECKPOINT METRICS_PYTHON FAIRCHEM1_PYTHON; do [ -n "${!v:-}" ] && V+=",$v=${!v}"; done
case "${1:-}" in
eval) qsub ${DEPEND:+-W depend=afterok:$DEPEND} -v "$V" after_break/ablation_compare/pragya/eval_vs_ab7.pbs ;;
*) echo "usage: $0 eval" >&2; exit 2 ;;
esac
