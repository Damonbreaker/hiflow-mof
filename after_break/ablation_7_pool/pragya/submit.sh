#!/usr/bin/env bash
# Ablation 7 energy-pool random starts.
#
#   bash after_break/ablation_7_pool/pragya/submit.sh stage3
#   bash after_break/ablation_7_pool/pragya/submit.sh joint
#   bash after_break/ablation_7_pool/pragya/submit.sh gen stage3
#   bash after_break/ablation_7_pool/pragya/submit.sh gen joint
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_7_pool/logs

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

MODE="${1:-stage3}"
case "$MODE" in
    stage3)
        refuse_if_running ab7p_s3
        qsub -N ab7p_s3 \
          -o after_break/ablation_7_pool/logs/stage3_flow.log \
          after_break/ablation_7_pool/pragya/train_stage3.pbs
        ;;
    joint)
        refuse_if_running ab7p_joint
        qsub -N ab7p_joint \
          -o after_break/ablation_7_pool/logs/joint_flow.log \
          after_break/ablation_7_pool/pragya/train_joint.pbs
        ;;
    gen)
        WHICH="${2:-stage3}"
        refuse_if_running ab7p_gen
        qsub -N ab7p_gen \
          -v "ABL7P_WHICH=$WHICH" \
          -o after_break/ablation_7_pool/logs/generate_${WHICH}.log \
          after_break/ablation_7_pool/pragya/generate.pbs
        ;;
    *)
        echo "Use: stage3 | joint | gen [stage3|joint]" >&2
        exit 1
        ;;
esac
