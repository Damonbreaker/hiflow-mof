#!/usr/bin/env bash
# Ablation 9. Prepare once, then any of the four Stage 2 runs.
# The four runs do not share checkpoints. Leave ablation 6, 7, and 8 alone.
#
#   bash after_break/ablation_9_jepa_delta/pragya/submit.sh prepare
#   bash after_break/ablation_9_jepa_delta/pragya/submit.sh stage2 cdvae_categorical
#   bash after_break/ablation_9_jepa_delta/pragya/submit.sh stage2 cdvae_bitwise
#   bash after_break/ablation_9_jepa_delta/pragya/submit.sh stage2 prev_categorical
#   bash after_break/ablation_9_jepa_delta/pragya/submit.sh stage2 prev_bitwise
#   bash after_break/ablation_9_jepa_delta/pragya/submit.sh stage2 all
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_9_jepa_delta/logs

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
        cdvae_categorical) echo ab9_cdvae_cat ;;
        cdvae_bitwise) echo ab9_cdvae_bit ;;
        prev_categorical) echo ab9_prev_cat ;;
        prev_bitwise) echo ab9_prev_bit ;;
        *)
            echo "variant must be cdvae_categorical, cdvae_bitwise, prev_categorical, prev_bitwise, or all" >&2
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
      -v "ABL9_VARIANT=$variant" \
      -o "after_break/ablation_9_jepa_delta/logs/stage2_${variant}.log" \
      after_break/ablation_9_jepa_delta/pragya/train_stage2.pbs
}

MODE="${1:-prepare}"
case "$MODE" in
    prepare)
        refuse_if_running ab9_prepare
        qsub -N ab9_prepare \
          -o after_break/ablation_9_jepa_delta/logs/prepare.log \
          after_break/ablation_9_jepa_delta/pragya/prepare.pbs
        ;;
    stage2)
        VARIANT="${2:-}"
        if [ -z "$VARIANT" ]; then
            echo "usage: submit.sh stage2 {cdvae_categorical|cdvae_bitwise|prev_categorical|prev_bitwise|all}" >&2
            exit 1
        fi
        if [ "$VARIANT" = "all" ]; then
            submit_one cdvae_categorical
            submit_one cdvae_bitwise
            submit_one prev_categorical
            submit_one prev_bitwise
        else
            submit_one "$VARIANT"
        fi
        ;;
    *)
        echo "mode must be prepare or stage2" >&2
        exit 1
        ;;
esac
