#!/usr/bin/env bash
# Ablation 10. Two Stage 2 runs. The neighbor table comes from ablation 9.
#
#   bash after_break/ablation_10_jepa_count/pragya/submit.sh stage2 categorical
#   bash after_break/ablation_10_jepa_count/pragya/submit.sh stage2 bitwise
#   bash after_break/ablation_10_jepa_count/pragya/submit.sh stage2 all
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_10_jepa_count/logs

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

job_name() {
    case "$1" in
        categorical) echo ab10_cat ;;
        bitwise) echo ab10_bit ;;
        *)
            echo "variant must be categorical, bitwise, or all" >&2
            exit 1
            ;;
    esac
}

submit_one() {
    local variant="$1"
    local name
    name="$(job_name "$variant")"
    refuse_if_running "$name"
    qsub -N "$name" \
      -v "ABL10_VARIANT=$variant" \
      -o "after_break/ablation_10_jepa_count/logs/stage2_${variant}.log" \
      after_break/ablation_10_jepa_count/pragya/train_stage2.pbs
}

MODE="${1:-stage2}"
VARIANT="${2:-all}"
case "$MODE" in
    stage2)
        if [ "$VARIANT" = "all" ]; then
            submit_one categorical
            submit_one bitwise
        else
            submit_one "$VARIANT"
        fi
        ;;
    *)
        echo "mode must be stage2" >&2
        exit 1
        ;;
esac
