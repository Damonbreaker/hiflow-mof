#!/usr/bin/env bash
# Ablation 17 joint (NequIP/radial prior + flow).
# Requires finished ablation_17 Stage 2 epoch=*/last.ckpt.
#
#   bash after_break/ablation_17_joint/pragya/submit.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_17_joint/logs
sed -i 's/\r$//' after_break/ablation_17_joint/pragya/*.sh after_break/ablation_17_joint/pragya/*.pbs 2>/dev/null || true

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

refuse_if_running ab17j_neq
qsub -N ab17j_neq \
  -v "ABL17J_PRIOR_POOL=${ABL17J_PRIOR_POOL:-attn},ABL17J_TRAIN_N_HEAD=${ABL17J_TRAIN_N_HEAD:-false}" \
  -o after_break/ablation_17_joint/logs/joint_nequip.log \
  after_break/ablation_17_joint/pragya/train.pbs
qstat -u "$USER" 2>/dev/null | head -20 || true
echo "Log: after_break/ablation_17_joint/logs/joint_nequip.log"
