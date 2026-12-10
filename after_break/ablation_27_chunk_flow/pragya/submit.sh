#!/usr/bin/env bash
# Ablation 27 — chunked CrystalFlow + LEMO MOFid inverse
#
#   bash .../submit.sh mofid_prep | mofid_train   # y(CO2) → MOFid
#   bash .../submit.sh cache | train | refine | score
#   bash .../submit.sh all          # chunk path only
#   bash .../submit.sh all_mofid    # MOFid prep+train → chunk cache+train → refine(mofid) → score
#
# Knobs:
#   ABL27_PROP=co2_up_mean   (default for LEMO track)
#   ABL27_FD=1  ABL27_RETRIEVE_BY=mofid|property|recipe|self
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_27_chunk_flow/logs
PBS_DIR=after_break/ablation_27_chunk_flow/pragya

VARS="ABL27_PROP=${ABL27_PROP:-co2_up_mean},ABL27_FD=${ABL27_FD:-1}"
VARS+=",ABL27_EPOCHS=${ABL27_EPOCHS:-200},ABL27_BATCH=${ABL27_BATCH:-64}"
VARS+=",ABL27_N_STEPS=${ABL27_N_STEPS:-50},ABL27_NOISE=${ABL27_NOISE:-0.3}"
VARS+=",ABL27_FREEZE=${ABL27_FREEZE:-0.2},ABL27_N_TOL=${ABL27_N_TOL:-10}"
# default property for `all`; all_mofid forces mofid
VARS+=",ABL27_RETRIEVE_BY=${ABL27_RETRIEVE_BY:-property},ABL27_LIMIT=${ABL27_LIMIT:-0}"
VARS+=",ABL27_HIDDEN=${ABL27_HIDDEN:-128},ABL27_LAYERS=${ABL27_LAYERS:-4}"
VARS+=",ABL27_MOFID_EPOCHS=${ABL27_MOFID_EPOCHS:-80},ABL27_MOFID_HIDDEN=${ABL27_MOFID_HIDDEN:-256}"
[ -n "${ABL27_CLOUD:-}" ] && VARS+=",ABL27_CLOUD=${ABL27_CLOUD}"
[ -n "${ABL27_LABELS:-}" ] && VARS+=",ABL27_LABELS=${ABL27_LABELS}"
[ -n "${ABL27_DATA_ROOT:-}" ] && VARS+=",ABL27_DATA_ROOT=${ABL27_DATA_ROOT}"
[ -n "${ABL20_LABELS:-}" ] && VARS+=",ABL20_LABELS=${ABL20_LABELS}"

submit() {
    local name="$1" file="$2"; shift 2
    if [ "${FORCE:-0}" != "1" ] && [ "${NO_CHECK:-0}" != "1" ]; then
        local ids
        ids=$(qstat -u "${USER:-}" 2>/dev/null | awk -v n="$name" '$4==n && ($10=="R"||$10=="Q"||$10=="H"){print $1}' || true)
        if [ -n "$ids" ]; then echo "$name already queued ($ids); FORCE=1 to override" >&2; exit 1; fi
    fi
    qsub -N "$name" -v "$VARS" "$@" "$PBS_DIR/$file"
}

MODE="${1:-}"
case "$MODE" in
    mofid_prep)  submit ab27_mofid_prep mofid_prep.pbs ;;
    mofid_train) submit ab27_mofid_tr train_mofid.pbs ;;
    cache)  submit ab27_cache build_cache.pbs ;;
    train)  submit ab27_train train.pbs ;;
    refine) submit ab27_refine refine.pbs ;;
    score)  submit ab27_score score.pbs ;;
    all)
        export NO_CHECK=1
        C=$(submit ab27_cache build_cache.pbs); echo "cache : $C"
        T=$(submit ab27_train train.pbs -W depend=afterok:"$C"); echo "train : $T"
        R=$(submit ab27_refine refine.pbs -W depend=afterok:"$T"); echo "refine: $R"
        S=$(submit ab27_score score.pbs -W depend=afterok:"$R"); echo "score : $S"
        ;;
    all_mofid)
        # Full LEMO × chunk path: predict MOFid from CO2, retrieve by recipe, chunk-refine
        export NO_CHECK=1
        VARS="${VARS},ABL27_RETRIEVE_BY=mofid"
        M=$(submit ab27_mofid_prep mofid_prep.pbs); echo "mofid_prep : $M"
        MT=$(submit ab27_mofid_tr train_mofid.pbs -W depend=afterok:"$M"); echo "mofid_train: $MT"
        C=$(submit ab27_cache build_cache.pbs); echo "cache      : $C"
        T=$(submit ab27_train train.pbs -W depend=afterok:"$C"); echo "train      : $T"
        # refine needs both mofid ckpt and chunk ckpt
        R=$(submit ab27_refine refine.pbs -W depend=afterok:"$MT:$T"); echo "refine     : $R"
        S=$(submit ab27_score score.pbs -W depend=afterok:"$R"); echo "score      : $S"
        echo "Gate: pred_mofid in results; frac_ok; later beats-neighbour on CO2"
        ;;
    *)
        echo "usage: submit.sh mofid_prep|mofid_train|cache|train|refine|score|all|all_mofid" >&2
        exit 1 ;;
esac
