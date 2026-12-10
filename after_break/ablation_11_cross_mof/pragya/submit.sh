#!/usr/bin/env bash
# Ablation 11. Prepare the cross-MOF table, then both Stage 2 runs.
#
#   bash after_break/ablation_11_cross_mof/pragya/submit.sh prepare
#   bash after_break/ablation_11_cross_mof/pragya/submit.sh stage2 all "$PREP"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_11_cross_mof/logs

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
        refuse_if_running ab11_prep
        qsub -N ab11_prep \
          -o after_break/ablation_11_cross_mof/logs/prepare.log \
          after_break/ablation_11_cross_mof/pragya/prepare.pbs
        ;;
    stage2)
        VARIANT="${2:-all}"
        DEP="${3:-}"
        depend=()
        if [ -n "$DEP" ]; then
            depend=(-W "depend=afterok:${DEP}")
        fi
        submit_one() {
            local variant="$1"
            local name
            case "$variant" in
                categorical) name=ab11_cat ;;
                bitwise) name=ab11_bit ;;
                *) echo "variant must be categorical, bitwise, or all" >&2; exit 1 ;;
            esac
            refuse_if_running "$name"
            qsub -N "$name" "${depend[@]}" \
              -v "ABL11_VARIANT=$variant" \
              -o "after_break/ablation_11_cross_mof/logs/stage2_${variant}.log" \
              after_break/ablation_11_cross_mof/pragya/train_stage2.pbs
        }
        if [ "$VARIANT" = "all" ]; then
            submit_one categorical
            submit_one bitwise
        else
            submit_one "$VARIANT"
        fi
        ;;
    *)
        echo "mode must be prepare or stage2" >&2
        exit 1
        ;;
esac
