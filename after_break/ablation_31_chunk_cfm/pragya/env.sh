#!/usr/bin/env bash
# Ablation 31: chunk CFM (no lattice) + inherit|predict cell lattice
if [ ! -d "$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm" ]; then
    echo "ablation_31_chunk_cfm/ missing under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi
if [ -f "$PIPELINE_ROOT/after_break/ablation_27_chunk_flow/pragya/env.sh" ]; then
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/after_break/ablation_27_chunk_flow/pragya/env.sh"
elif [ -f "$PIPELINE_ROOT/pragya/common_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/pragya/common_env.sh"
fi

export ABL31_ROOT="$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm"
# Ensure `from after_break.property_cloud import ...` resolves after sync_to_pragya.sh
export PYTHONPATH="$PIPELINE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ABL31_PROP="${ABL31_PROP:-${ABL27_PROP:-co2_up_mean}}"
export ABL31_FD="${ABL31_FD:-${ABL27_FD:-1}}"
SUFFIX=""
[ "$ABL31_FD" = "1" ] && SUFFIX="_fd"
# Honor explicit ABL31_NAME from PBS -v; empty string → derive from PROP+_fd
if [ -z "${ABL31_NAME:-}" ]; then
  export ABL31_NAME="${ABL31_PROP}${SUFFIX}"
fi
if [ -z "${ABL31_TAG:-}" ]; then
  export ABL31_TAG="ablation_31_${ABL31_NAME}"
fi

export ABL31_DATA_ROOT="${ABL31_DATA_ROOT:-${ABL27_DATA_ROOT}}"
export ABL31_LABELS="${ABL31_LABELS:-${ABL27_LABELS}}"

# Reuse Ab27 chunk caches (same SBU extract); train Ab31 CFM on top
export ABL31_CACHE="$ABL31_ROOT/clouds"
export ABL27_CACHE="${ABL27_CACHE:-$PIPELINE_ROOT/after_break/ablation_27_chunk_flow/clouds}"
export ABL31_TRAIN_CACHE="${ABL31_TRAIN_CACHE:-$ABL27_CACHE/chunks_train_${ABL31_NAME}.pt}"
export ABL31_VAL_CACHE="${ABL31_VAL_CACHE:-$ABL27_CACHE/chunks_val_${ABL31_NAME}.pt}"

export ABL31_LATTICE_PAIRS="${ABL31_LATTICE_PAIRS:-$ABL31_ROOT/labels/lattice_pairs_train_${ABL31_NAME}.pt}"
export ABL31_LATTICE_PAIRS_VAL="${ABL31_LATTICE_PAIRS_VAL:-$ABL31_ROOT/labels/lattice_pairs_val_${ABL31_NAME}.pt}"

export ABL31_CKPT_DIR="${ABL31_CKPT_DIR:-${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}/singlerun/${ABL31_TAG}}"
export ABL31_CHUNK_CKPT="${ABL31_CHUNK_CKPT:-$ABL31_CKPT_DIR/chunk_cfm.pt}"
export ABL31_LATTICE_CKPT="${ABL31_LATTICE_CKPT:-$ABL31_CKPT_DIR/lattice_head.pt}"
# Prefer clouds/ copies when hydra paths are empty (common after local→pragya train)
if [ ! -s "$ABL31_CHUNK_CKPT" ] && [ -s "$ABL31_CACHE/chunk_cfm_${ABL31_NAME}.pt" ]; then
  export ABL31_CHUNK_CKPT="$ABL31_CACHE/chunk_cfm_${ABL31_NAME}.pt"
fi
if [ ! -s "$ABL31_LATTICE_CKPT" ] && [ -s "$ABL31_CACHE/lattice_head_${ABL31_NAME}.pt" ]; then
  export ABL31_LATTICE_CKPT="$ABL31_CACHE/lattice_head_${ABL31_NAME}.pt"
fi
export ABL31_OUT_INHERIT="${ABL31_OUT_INHERIT:-$ABL31_ROOT/results/refine_inherit_${ABL31_NAME}}"
export ABL31_OUT_PREDICT="${ABL31_OUT_PREDICT:-$ABL31_ROOT/results/refine_predict_${ABL31_NAME}}"

export ABL31_EPOCHS="${ABL31_EPOCHS:-120}"
export ABL31_LATTICE_EPOCHS="${ABL31_LATTICE_EPOCHS:-80}"
export ABL31_BATCH="${ABL31_BATCH:-256}"
export ABL31_LATTICE_BATCH="${ABL31_LATTICE_BATCH:-1024}"
export ABL31_N_STEPS="${ABL31_N_STEPS:-50}"
export ABL31_NOISE="${ABL31_NOISE:-0.3}"
export ABL31_START_NOISE="${ABL31_START_NOISE:-0.5}"
export ABL31_FREEZE="${ABL31_FREEZE:-0.2}"
export ABL31_N_TOL="${ABL31_N_TOL:-${ABL27_N_TOL:-10}}"
export ABL31_LATTICE_MODE="${ABL31_LATTICE_MODE:-inherit}"
export ABL31_START_MODE="${ABL31_START_MODE:-neighbour}"
export ABL31_TRAIN_START="${ABL31_TRAIN_START:-neighbour}"
export ABL31_COND_DIM="${ABL31_COND_DIM:-1}"   # 1=property-cond (CrystalFlow); 0=uncond
export ABL31_AMP="${ABL31_AMP:-1}"
export ABL31_NUM_WORKERS="${ABL31_NUM_WORKERS:-4}"
export ABL31_LIMIT="${ABL31_LIMIT:-0}"
export ABL31_HIDDEN="${ABL31_HIDDEN:-128}"
export ABL31_LAYERS="${ABL31_LAYERS:-4}"
export ABL31_CLOUD="${ABL31_CLOUD:-${ABL27_CLOUD:-}}"
export ABL31_RETRIEVE_BY="${ABL31_RETRIEVE_BY:-property}"

mkdir -p "$ABL31_ROOT/logs" "$ABL31_CACHE" "$ABL31_CKPT_DIR" \
  "$ABL31_OUT_INHERIT" "$ABL31_OUT_PREDICT" "$ABL31_ROOT/labels"

echo "=== ablation_31 ($ABL31_NAME) ==="
echo "data       : $ABL31_DATA_ROOT"
echo "chunk cache: $ABL31_TRAIN_CACHE"
echo "chunk ckpt : $ABL31_CHUNK_CKPT"
echo "lattice ck : $ABL31_LATTICE_CKPT"
echo "train_start: $ABL31_TRAIN_START  lattice_mode=$ABL31_LATTICE_MODE"
echo "cond_dim=$ABL31_COND_DIM amp=$ABL31_AMP batch=$ABL31_BATCH workers=$ABL31_NUM_WORKERS"
