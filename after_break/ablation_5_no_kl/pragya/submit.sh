#!/usr/bin/env bash
# Four Stage-1 jobs. Pooled UMA to the bitwise head. No latent and no KL.
# Does not queue Stage 2/3 and does not touch ablation 3 or 4.
#
#   bash after_break/ablation_5_no_kl/pragya/submit.sh all
#   bash after_break/ablation_5_no_kl/pragya/submit.sh mean
#   bash after_break/ablation_5_no_kl/pragya/submit.sh attn
#   bash after_break/ablation_5_no_kl/pragya/submit.sh hmean
#   bash after_break/ablation_5_no_kl/pragya/submit.sh hattn
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_5_no_kl/logs

submit_one() {
    local variant="$1" name="$2"
    local ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo $ids)" >&2
        echo "Use FORCE=1 to override." >&2
        exit 1
    fi
    qsub -N "$name" \
      -o "after_break/ablation_5_no_kl/logs/stage1_${variant}.log" \
      -v "ABL5_VARIANT=${variant}" \
      after_break/ablation_5_no_kl/pragya/train_stage1.pbs
}

MODE="${1:-all}"
case "$MODE" in
    mean)  submit_one mean  ab5_s1_mean ;;
    attn)  submit_one attn  ab5_s1_attn ;;
    hmean) submit_one hmean ab5_s1_hmean ;;
    hattn) submit_one hattn ab5_s1_hattn ;;
    all)
        submit_one mean  ab5_s1_mean
        submit_one attn  ab5_s1_attn
        submit_one hmean ab5_s1_hmean
        submit_one hattn ab5_s1_hattn
        ;;
    *)
        echo "mode must be mean, attn, hmean, hattn, or all" >&2
        exit 1
        ;;
esac
