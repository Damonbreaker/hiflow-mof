#!/usr/bin/env bash
# Ablation 7 on MP-20. Stage 2 first. Stage 3 after Stage 2 has a checkpoint.
# Generation after Stage 3. Does not touch the ODAC ablation-7 jobs.
#
#   bash after_break/ablation_7_mp20/pragya/submit.sh stage2
#   bash after_break/ablation_7_mp20/pragya/submit.sh stage3
#   bash after_break/ablation_7_mp20/pragya/submit.sh gen
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_7_mp20/logs

refuse_if_running() {
    local name="$1"
    local ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo "$ids")" >&2
        exit 1
    fi
}

MODE="${1:-stage2}"
case "$MODE" in
    stage2)
        refuse_if_running ab7mp_s2
        qsub -N ab7mp_s2 \
          -o after_break/ablation_7_mp20/logs/stage2_energy.log \
          after_break/ablation_7_mp20/pragya/train_stage2.pbs
        ;;
    stage3)
        refuse_if_running ab7mp_s3
        qsub -N ab7mp_s3 \
          -o after_break/ablation_7_mp20/logs/stage3_flow.log \
          after_break/ablation_7_mp20/pragya/train_stage3.pbs
        ;;
    gen)
        refuse_if_running ab7mp_gen
        qsub -N ab7mp_gen \
          -o after_break/ablation_7_mp20/logs/generate.log \
          after_break/ablation_7_mp20/pragya/generate.pbs
        ;;
    *)
        echo "Use: stage2 | stage3 | gen" >&2
        exit 1
        ;;
esac
