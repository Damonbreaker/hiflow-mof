#!/usr/bin/env bash
# Submit Ablation 18 from pipeline root.
#   bash after_break/ablation_18_structure_critic/pragya/submit.sh
#   FORCE=1 ABL18_BACKBONE=escn bash .../submit.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_18_structure_critic/logs

BACKBONE="${ABL18_BACKBONE:-escn}"
# Default ODAC eSCN weights (override with ESCN_CHECKPOINT=...).
DEFAULT_ESCN="$ROOT/checkpoints/odac_mpnn/eSCN-S2EF-ODAC.pt"
ESCN_CHECKPOINT="${ESCN_CHECKPOINT:-$DEFAULT_ESCN}"

QSUB_VARS="ABL18_BACKBONE=${BACKBONE}"
case "$BACKBONE" in
    escn)
        QSUB_VARS="${QSUB_VARS},ESCN_CHECKPOINT=${ESCN_CHECKPOINT}"
        ;;
    equiformer_v2)
        if [ -n "${EQUIFORMER_V2_CHECKPOINT:-}" ]; then
            QSUB_VARS="${QSUB_VARS},EQUIFORMER_V2_CHECKPOINT=${EQUIFORMER_V2_CHECKPOINT}"
        fi
        ;;
    mace)
        if [ -n "${MACE_CHECKPOINT:-}" ]; then
            QSUB_VARS="${QSUB_VARS},MACE_CHECKPOINT=${MACE_CHECKPOINT}"
        fi
        ;;
    uma|lora_uma)
        if [ -n "${UMA_CHECKPOINT:-}" ]; then
            QSUB_VARS="${QSUB_VARS},UMA_CHECKPOINT=${UMA_CHECKPOINT}"
        fi
        ;;
esac

submit_now() {
    qsub -v "$QSUB_VARS" after_break/ablation_18_structure_critic/pragya/train.pbs
}

if [ "${FORCE:-0}" = "1" ]; then
    submit_now
    exit 0
fi
if qstat -u "${USER:-}" 2>/dev/null | grep -q 'ab18_crit'; then
    echo "ab18_crit already queued/running; FORCE=1 to submit anyway"
    qstat -u "${USER:-}" | grep ab18 || true
    exit 0
fi
submit_now
