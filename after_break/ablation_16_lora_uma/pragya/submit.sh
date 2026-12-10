#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_16_lora_uma/logs
sed -i 's/\r$//' after_break/ablation_16_lora_uma/pragya/*.sh after_break/ablation_16_lora_uma/pragya/*.pbs 2>/dev/null || true
ids=$(qstat -u "$USER" 2>/dev/null | awk '$4=="ab16_lora" && ($10=="R"||$10=="Q"||$10=="H"){print $1}')
if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "ab16_lora already running: $ids" >&2
    exit 1
fi
qsub -N ab16_lora \
  -o after_break/ablation_16_lora_uma/logs/stage2.log \
  after_break/ablation_16_lora_uma/pragya/train.pbs
qstat -u "$USER" | head -20 || true
