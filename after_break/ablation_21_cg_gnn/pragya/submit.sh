#!/usr/bin/env bash
# Ablation 21 submission. Run from anywhere; it cds to the pipeline root.
#   bash after_break/ablation_21_cg_gnn/pragya/submit.sh cache
#   bash .../submit.sh train                  # ABL21_BACKBONE=painn|scalar ABL21_AXIS=0|1
#   bash .../submit.sh all                    # cache -> painn + scalar (afterok)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_21_cg_gnn/logs
D=after_break/ablation_21_cg_gnn/pragya
vars() {  # vars <backbone> <axis>
    echo "ABL21_BACKBONE=$1,ABL21_AXIS=$2,ABL21_EPOCHS=${ABL21_EPOCHS:-40},ABL21_PROP_WEIGHT=${ABL21_PROP_WEIGHT:-1.0},ABL21_CON_WEIGHT=${ABL21_CON_WEIGHT:-1.0}"
}
case "${1:-}" in
cache) qsub "$D/build_cache.pbs" ;;
train) qsub -N "ab21_${ABL21_BACKBONE:-painn}" -v "$(vars "${ABL21_BACKBONE:-painn}" "${ABL21_AXIS:-0}")" "$D/train.pbs" ;;
all)
    c=$(qsub "$D/build_cache.pbs")
    echo "cache $c"
    for bb in painn scalar; do
        qsub -W depend=afterok:"$c" -N "ab21_$bb" -v "$(vars "$bb" 0)" "$D/train.pbs"
    done ;;
*) echo "usage: $0 cache|train|all" >&2; exit 2 ;;
esac
