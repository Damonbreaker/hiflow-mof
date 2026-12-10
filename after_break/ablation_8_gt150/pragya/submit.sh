#!/usr/bin/env bash
# Ablation 8. Prepare first. Stage 2 only after the pack sidecars exist.
# Does not submit ablation 6 or 7.
#
#   bash after_break/ablation_8_gt150/pragya/submit.sh prepare
#   bash after_break/ablation_8_gt150/pragya/submit.sh stage2
#   bash after_break/ablation_8_gt150/pragya/submit.sh stage3
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_8_gt150/logs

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

MODE="${1:-prepare}"
case "$MODE" in
    prepare)
        refuse_if_running ab8_prepare
        qsub -N ab8_prepare \
          -o after_break/ablation_8_gt150/logs/prepare.log \
          after_break/ablation_8_gt150/pragya/prepare.pbs
        ;;
    stage2)
        refuse_if_running ab8_s2_energy
        qsub -N ab8_s2_energy \
          -o after_break/ablation_8_gt150/logs/stage2_energy.log \
          after_break/ablation_8_gt150/pragya/train_stage2.pbs
        ;;
    stage3)
        refuse_if_running ab8_s3_flow
        qsub -N ab8_s3_flow \
          -o after_break/ablation_8_gt150/logs/stage3_flow.log \
          after_break/ablation_8_gt150/pragya/train_stage3.pbs
        ;;
    *)
        echo "mode must be prepare, stage2, or stage3" >&2
        exit 1
        ;;
esac
