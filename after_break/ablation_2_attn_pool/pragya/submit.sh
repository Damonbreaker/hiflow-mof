#!/usr/bin/env bash
# Stage 1 only. Does not queue Stage 2/3 and does not touch ablation_1 jobs.
#
#   bash after_break/ablation_2_attn_pool/pragya/submit.sh 1
#   bash after_break/ablation_2_attn_pool/pragya/submit.sh 1h
#   bash after_break/ablation_2_attn_pool/pragya/submit.sh both
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_2_attn_pool/logs

MODE="${1:-both}"

active_jobs() {
    qstat -u "$USER" 2>/dev/null | awk -v name="$1" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}'
}
refuse_if_active() {
    local ids
    ids=$(active_jobs "$1")
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$1 already queued/running: $(echo $ids)" >&2
        echo "Use FORCE=1 to override." >&2
        exit 1
    fi
}

case "$MODE" in
    1)
        refuse_if_active ab2_s1_attn
        qsub after_break/ablation_2_attn_pool/pragya/train_stage1.pbs
        ;;
    1h)
        refuse_if_active ab2_s1_hier
        qsub after_break/ablation_2_attn_pool/pragya/train_stage1_hier.pbs
        ;;
    both)
        refuse_if_active ab2_s1_attn
        refuse_if_active ab2_s1_hier
        qsub after_break/ablation_2_attn_pool/pragya/train_stage1.pbs
        qsub after_break/ablation_2_attn_pool/pragya/train_stage1_hier.pbs
        ;;
    *)
        echo "mode must be 1, 1h, or both" >&2
        exit 1
        ;;
esac
