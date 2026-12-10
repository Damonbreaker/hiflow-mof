#!/usr/bin/env bash
# Ablation 31 — chunk CFM (no lattice) + inherit|predict cell lattice
#
#   bash .../submit.sh train_chunk
#   bash .../submit.sh train_lattice
#   ABL31_LATTICE_MODE=inherit bash .../submit.sh refine
#   ABL31_LATTICE_MODE=predict bash .../submit.sh refine
#   bash .../submit.sh both   # lattice pairs + both trains + inherit refine + predict refine
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_31_chunk_cfm/logs
PBS_DIR=after_break/ablation_31_chunk_cfm/pragya

VARS="ABL31_PROP=${ABL31_PROP:-co2_up_mean}"
VARS+=",ABL31_FD=${ABL31_FD:-1}"
VARS+=",ABL31_NAME=${ABL31_NAME:-}"
VARS+=",ABL31_TAG=${ABL31_TAG:-}"
VARS+=",ABL31_EPOCHS=${ABL31_EPOCHS:-120}"
VARS+=",ABL31_LATTICE_EPOCHS=${ABL31_LATTICE_EPOCHS:-80}"
VARS+=",ABL31_BATCH=${ABL31_BATCH:-256}"
VARS+=",ABL31_LATTICE_BATCH=${ABL31_LATTICE_BATCH:-1024}"
VARS+=",ABL31_TRAIN_START=${ABL31_TRAIN_START:-neighbour}"
VARS+=",ABL31_START_MODE=${ABL31_START_MODE:-neighbour}"
VARS+=",ABL31_LATTICE_MODE=${ABL31_LATTICE_MODE:-inherit}"
VARS+=",ABL31_COND_DIM=${ABL31_COND_DIM:-1}"
VARS+=",ABL31_AMP=${ABL31_AMP:-1}"
VARS+=",ABL31_NUM_WORKERS=${ABL31_NUM_WORKERS:-4}"
VARS+=",ABL31_LIMIT=${ABL31_LIMIT:-0}"
VARS+=",ABL31_N_STEPS=${ABL31_N_STEPS:-50}"
VARS+=",ABL31_CACHE_LIMIT=${ABL31_CACHE_LIMIT:-0}"
VARS+=",ABL30_ARC_ZIP=${ABL30_ARC_ZIP:-}"
VARS+=",ARC_ZIP=${ARC_ZIP:-}"
[ -n "${PIPELINE_ROOT:-}" ] && VARS+=",PIPELINE_ROOT=${PIPELINE_ROOT}"
[ -n "${ABL31_PYTHON:-}" ] && VARS+=",ABL31_PYTHON=${ABL31_PYTHON}"
[ -n "${ABL31_DATA_ROOT:-}" ] && VARS+=",ABL31_DATA_ROOT=${ABL31_DATA_ROOT}"
[ -n "${ABL31_TRAIN_CACHE:-}" ] && VARS+=",ABL31_TRAIN_CACHE=${ABL31_TRAIN_CACHE}"
[ -n "${ABL31_VAL_CACHE:-}" ] && VARS+=",ABL31_VAL_CACHE=${ABL31_VAL_CACHE}"
[ -n "${ABL31_CHUNK_CKPT:-}" ] && VARS+=",ABL31_CHUNK_CKPT=${ABL31_CHUNK_CKPT}"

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
    build_lattice|lat_pairs) submit ab31_lat_pairs build_lattice.pbs ;;
    # ARC co2_wc CIF CSV + chunk caches (for matched y_mean/y_std)
    arc_cache|build_arc_cache)
        VARS+=",ABL31_PROP=co2_wc_mean,ABL31_FD=1,ABL31_NAME=co2_wc_mean_fd,ABL31_TAG=ablation_31_co2_wc_mean_fd"
        submit ab31_arc_cache build_arc_co2_wc_cache.pbs
        ;;
    train_chunk|chunk) submit ab31_chunk train_chunk.pbs ;;
    train_lattice|lattice) submit ab31_lattice train_lattice.pbs ;;
    # Convenience: ARC cache → train chunk CFM (co2_wc_mean_fd)
    co2_wc|train_co2_wc)
        export NO_CHECK=1
        # Force distinct name/tag so we never overwrite co2_up_mean_fd
        VARS+=",ABL31_PROP=co2_wc_mean,ABL31_FD=1,ABL31_NAME=co2_wc_mean_fd,ABL31_TAG=ablation_31_co2_wc_mean_fd"
        C=$(submit ab31_arc_cache build_arc_co2_wc_cache.pbs); echo "arc_cache: $C"
        # env.sh resolves caches from NAME; also pin paths explicitly
        VARS+=",ABL31_TRAIN_CACHE=${PIPELINE_ROOT:-$ROOT}/after_break/ablation_31_chunk_cfm/clouds/chunks_train_co2_wc_mean_fd.pt"
        VARS+=",ABL31_VAL_CACHE=${PIPELINE_ROOT:-$ROOT}/after_break/ablation_31_chunk_cfm/clouds/chunks_val_co2_wc_mean_fd.pt"
        VARS+=",ABL31_CHUNK_CKPT=${HYDRA_JOBS:-${PIPELINE_ROOT:-$ROOT}/hydra}/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt"
        T=$(submit ab31_chunk_wc train_chunk.pbs -W depend=afterok:"$C"); echo "train_chunk: $T"
        ;;
    refine)
        submit ab31_refine refine.pbs
        ;;
    refine_both)
        export NO_CHECK=1
        VARS_I="$VARS,ABL31_LATTICE_MODE=inherit"
        VARS_P="$VARS,ABL31_LATTICE_MODE=predict"
        qsub -N ab31_ref_inh -v "$VARS_I" "$PBS_DIR/refine.pbs"
        qsub -N ab31_ref_prd -v "$VARS_P" "$PBS_DIR/refine.pbs"
        ;;
    both|all)
        export NO_CHECK=1
        L=$(submit ab31_lat_pairs build_lattice.pbs); echo "lat_pairs: $L"
        C=$(submit ab31_chunk train_chunk.pbs); echo "chunk: $C"
        T=$(submit ab31_lattice train_lattice.pbs -W depend=afterok:"$L"); echo "lattice: $T"
        # inherit refine after chunk; predict after chunk+lattice
        VARS_I="$VARS,ABL31_LATTICE_MODE=inherit"
        VARS_P="$VARS,ABL31_LATTICE_MODE=predict"
        RI=$(qsub -N ab31_ref_inh -v "$VARS_I" -W depend=afterok:"$C" "$PBS_DIR/refine.pbs")
        echo "refine inherit: $RI"
        RP=$(qsub -N ab31_ref_prd -v "$VARS_P" -W depend=afterok:"$C:$T" "$PBS_DIR/refine.pbs")
        echo "refine predict: $RP"
        ;;
    *)
        echo "usage: submit.sh build_lattice|arc_cache|train_chunk|co2_wc|train_lattice|refine|refine_both|both" >&2
        exit 1
        ;;
esac
