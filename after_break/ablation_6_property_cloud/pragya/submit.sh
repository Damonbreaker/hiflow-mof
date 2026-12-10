#!/usr/bin/env bash
# Ablation 6. Stage 2 is not trained. Stage 3 is a new flow run.
#
#   bash after_break/ablation_6_property_cloud/pragya/submit.sh stage3
#   bash after_break/ablation_6_property_cloud/pragya/submit.sh gen
#   bash after_break/ablation_6_property_cloud/pragya/submit.sh gen5k
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_6_property_cloud/logs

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
        refuse_if_running ab6_s3_flow
        qsub -N ab6_s3_flow \
          -o after_break/ablation_6_property_cloud/logs/stage3_flow.log \
          after_break/ablation_6_property_cloud/pragya/train_stage3.pbs
        ;;
    gen)
        refuse_if_running ab6_gen
        qsub -N ab6_gen \
          -o after_break/ablation_6_property_cloud/logs/generate.log \
          after_break/ablation_6_property_cloud/pragya/generate.pbs
        ;;
    gen5k)
        refuse_if_running ab6_gen5k
        qsub -N ab6_gen5k \
          -o after_break/ablation_6_property_cloud/logs/generate_q1000.log \
          after_break/ablation_6_property_cloud/pragya/generate_select.pbs
        ;;
    *)
        echo "mode must be stage3, gen, or gen5k" >&2
        exit 1
        ;;
esac
