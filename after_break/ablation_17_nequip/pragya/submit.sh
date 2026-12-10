#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_17_nequip/logs
sed -i 's/\r$//' after_break/ablation_17_nequip/pragya/*.sh after_break/ablation_17_nequip/pragya/*.pbs 2>/dev/null || true
ids=$(qstat -u "$USER" 2>/dev/null | awk '$4=="ab17_neq" && ($10=="R"||$10=="Q"||$10=="H"){print $1}')
if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "ab17_neq already running: $ids" >&2
    exit 1
fi
qsub -N ab17_neq \
  -o after_break/ablation_17_nequip/logs/stage2.log \
  after_break/ablation_17_nequip/pragya/train.pbs
qstat -u "$USER" | head -20 || true
