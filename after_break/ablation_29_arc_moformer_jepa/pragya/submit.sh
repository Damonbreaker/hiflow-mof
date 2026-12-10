#!/usr/bin/env bash
# Ablation 29 — ARC-MOF × MOFormer-JEPA (Pragya)
#
#   bash after_break/ablation_29_arc_moformer_jepa/pragya/submit.sh train_gen
#   bash .../submit.sh prep|train|gen|all
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_29_arc_moformer_jepa/logs
PBS_DIR=after_break/ablation_29_arc_moformer_jepa/pragya

VARS="ABL29_PROP=${ABL29_PROP:-co2_wc}"
VARS+=",ABL29_MAX_ROWS=${ABL29_MAX_ROWS:-50000}"
VARS+=",ABL29_EPOCHS=${ABL29_EPOCHS:-40}"
VARS+=",ABL29_BATCH=${ABL29_BATCH:-128}"
VARS+=",ABL29_K=${ABL29_K:-5}"
VARS+=",ABL29_MAX_LEN=${ABL29_MAX_LEN:-48}"
VARS+=",ABL29_LR=${ABL29_LR:-2e-4}"
VARS+=",ABL29_SKIP_PREP_IF_READY=${ABL29_SKIP_PREP_IF_READY:-1}"
VARS+=",ABL29_NUM_WORKERS=${ABL29_NUM_WORKERS:-4}"
[ -n "${ABL29_ARC_ROOT:-}" ] && VARS+=",ABL29_ARC_ROOT=${ABL29_ARC_ROOT}"
[ -n "${ABL29_PYTHON:-}" ] && VARS+=",ABL29_PYTHON=${ABL29_PYTHON}"
[ -n "${PIPELINE_ROOT:-}" ] && VARS+=",PIPELINE_ROOT=${PIPELINE_ROOT}"

submit() {
    local name="$1" file="$2"; shift 2
    if [ "${FORCE:-0}" != "1" ] && [ "${NO_CHECK:-0}" != "1" ]; then
        local ids
        ids=$(qstat -u "${USER:-}" 2>/dev/null | awk -v n="$name" '$4==n && ($10=="R"||$10=="Q"||$10=="H"){print $1}' || true)
        if [ -n "$ids" ]; then echo "$name already queued ($ids); FORCE=1 to resubmit" >&2; exit 1; fi
    fi
    qsub -N "$name" -v "$VARS" "$@" "$PBS_DIR/$file"
}

case "${1:-}" in
    prep)  submit ab29_prep prep.pbs ;;
    train) submit ab29_train train.pbs ;;
    gen|generate) submit ab29_gen generate.pbs ;;
    train_gen)
        export NO_CHECK=1
        P=$(submit ab29_prep prep.pbs); echo "prep : $P"
        T=$(submit ab29_train train.pbs -W depend=afterok:"$P"); echo "train: $T"
        G=$(submit ab29_gen generate.pbs -W depend=afterok:"$T"); echo "gen  : $G"
        ;;
    all)
        export NO_CHECK=1
        P=$(submit ab29_prep prep.pbs); echo "prep : $P"
        T=$(submit ab29_train train.pbs -W depend=afterok:"$P"); echo "train: $T"
        G=$(submit ab29_gen generate.pbs -W depend=afterok:"$T"); echo "gen  : $G"
        ;;
    *) echo "usage: submit.sh prep|train|gen|train_gen|all" >&2; exit 1 ;;
esac
