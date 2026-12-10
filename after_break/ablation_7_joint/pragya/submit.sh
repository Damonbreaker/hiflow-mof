#!/usr/bin/env bash
# Ablation 7 joint (Stage 2 + Stage 3 one loss).
# Requires a finished ablation_7 Stage 2 epoch=*.ckpt.
#
#   bash after_break/ablation_7_joint/pragya/submit.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_7_joint/logs

refuse_if_running() {
    local name="$1"
    local ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo $ids)" >&2
        exit 1
    fi
}

refuse_if_running ab7_joint
qsub -N ab7_joint \
  -o after_break/ablation_7_joint/logs/joint_flow.log \
  after_break/ablation_7_joint/pragya/train.pbs
