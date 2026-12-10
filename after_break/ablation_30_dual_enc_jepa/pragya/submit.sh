#!/usr/bin/env bash
# Ablation 30 — dual encoder JEPA + CLS decode
#   bash after_break/ablation_30_dual_enc_jepa/pragya/submit.sh train_gen
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_30_dual_enc_jepa/logs
PBS_DIR=after_break/ablation_30_dual_enc_jepa/pragya

VARS="ABL30_PROP=${ABL30_PROP:-co2_wc}"
VARS+=",ABL30_TAG=${ABL30_TAG:-ablation_30_${ABL30_PROP:-co2_wc}_v2}"
VARS+=",ABL30_EPOCHS=${ABL30_EPOCHS:-40}"
VARS+=",ABL30_BATCH=${ABL30_BATCH:-96}"
VARS+=",ABL30_MAX_LEN=${ABL30_MAX_LEN:-48}"
VARS+=",ABL30_K=${ABL30_K:-5}"
VARS+=",ABL30_LR_JEPA=${ABL30_LR_JEPA:-1e-4}"
VARS+=",ABL30_LR_CLS=${ABL30_LR_CLS:-3e-4}"
VARS+=",ABL30_LR_BRIDGE=${ABL30_LR_BRIDGE:-2e-4}"
VARS+=",ABL30_W_CE=${ABL30_W_CE:-2.0}"
VARS+=",ABL30_W_DIRECT=${ABL30_W_DIRECT:-3.0}"
VARS+=",ABL30_W_INV=${ABL30_W_INV:-0.5}"
VARS+=",ABL30_W_JEPA=${ABL30_W_JEPA:-0.25}"
VARS+=",ABL30_CLS_WARMUP=${ABL30_CLS_WARMUP:-3}"
VARS+=",ABL30_PATIENCE=${ABL30_PATIENCE:-12}"
VARS+=",ABL30_NUM_WORKERS=${ABL30_NUM_WORKERS:-4}"
[ -n "${PIPELINE_ROOT:-}" ] && VARS+=",PIPELINE_ROOT=${PIPELINE_ROOT}"
[ -n "${ABL30_PYTHON:-}" ] && VARS+=",ABL30_PYTHON=${ABL30_PYTHON}"

submit() {
    local name="$1" file="$2"; shift 2
    if [ "${FORCE:-0}" != "1" ] && [ "${NO_CHECK:-0}" != "1" ]; then
        local ids
        ids=$(qstat -u "${USER:-}" 2>/dev/null | awk -v n="$name" '$4==n && ($10=="R"||$10=="Q"||$10=="H"){print $1}' || true)
        if [ -n "$ids" ]; then echo "$name already queued ($ids); FORCE=1" >&2; exit 1; fi
    fi
    qsub -N "$name" -v "$VARS" "$@" "$PBS_DIR/$file"
}

case "${1:-}" in
    train) submit ab30_train train.pbs ;;
    gen|generate) submit ab30_gen generate.pbs ;;
    train_gen|all)
        export NO_CHECK=1
        T=$(submit ab30_train train.pbs); echo "train: $T"
        G=$(submit ab30_gen generate.pbs -W depend=afterok:"$T"); echo "gen  : $G"
        ;;
    *) echo "usage: submit.sh train|gen|train_gen" >&2; exit 1 ;;
esac
