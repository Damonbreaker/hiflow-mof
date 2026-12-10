#!/usr/bin/env bash
# Submit ablation-15 joint (default: eSCN + attn pool).
# From pipeline root on PRAGYA:
#   bash after_break/ablation_15_joint/pragya/submit.sh
#   ABL15J_BACKBONE=mace bash after_break/ablation_15_joint/pragya/submit.sh
#   ABL15J_TRAIN_N_HEAD=true bash after_break/ablation_15_joint/pragya/submit.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_15_joint/logs
sed -i 's/\r$//' after_break/ablation_15_joint/pragya/*.sh after_break/ablation_15_joint/pragya/*.pbs 2>/dev/null || true

BACKBONE="${ABL15J_BACKBONE:-escn}"
case "$BACKBONE" in
    escn) NAME=ab15j_escn ;;
    mace) NAME=ab15j_mace ;;
    uma) NAME=ab15j_uma ;;
    equiformer_v2) NAME=ab15j_eqv2 ;;
    *) echo "unknown backbone $BACKBONE" >&2; exit 1 ;;
esac

ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$NAME" \
    '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
    echo "$NAME already queued/running: $ids" >&2
    exit 1
fi

qsub -N "$NAME" \
  -v "ABL15J_BACKBONE=$BACKBONE,ABL15J_PRIOR_POOL=${ABL15J_PRIOR_POOL:-attn},ABL15J_TRAIN_N_HEAD=${ABL15J_TRAIN_N_HEAD:-false}" \
  -o "after_break/ablation_15_joint/logs/joint_${BACKBONE}.log" \
  after_break/ablation_15_joint/pragya/train.pbs
qstat -u "$USER" 2>/dev/null | head -20 || true
echo "Log: after_break/ablation_15_joint/logs/joint_${BACKBONE}.log"
