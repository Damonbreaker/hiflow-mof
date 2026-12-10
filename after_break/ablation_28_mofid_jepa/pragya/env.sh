#!/usr/bin/env bash
# Ablation 28: MOFid-JEPA (Polymer-JEPA × LEMO) → assemble → Ab27 chunk refine
if [ ! -d "$PIPELINE_ROOT/after_break/ablation_28_mofid_jepa" ]; then
    echo "ablation_28_mofid_jepa missing"; exit 1
fi
if [ -f "$PIPELINE_ROOT/after_break/ablation_27_chunk_flow/pragya/env.sh" ]; then
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/after_break/ablation_27_chunk_flow/pragya/env.sh"
else
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/pragya/common_env.sh"
fi

export ABL28_ROOT="$PIPELINE_ROOT/after_break/ablation_28_mofid_jepa"
export ABL28_PROP="${ABL28_PROP:-${ABL27_PROP:-co2_up_mean}}"
export ABL28_FD="${ABL28_FD:-${ABL27_FD:-1}}"
SUFFIX=""; [ "$ABL28_FD" = "1" ] && SUFFIX="_fd"
export ABL28_NAME="${ABL28_PROP}${SUFFIX}"
export ABL28_TAG="${ABL28_TAG:-ablation_28_${ABL28_NAME}}"

export ABL27_PROP="$ABL28_PROP"
export ABL27_FD="$ABL28_FD"
export ABL27_NAME="$ABL28_NAME"

export ABL28_MOFID_TRAIN="${ABL28_MOFID_TRAIN:-$ABL27_ROOT/labels/mofid_train_${ABL28_NAME}.csv}"
export ABL28_MOFID_VAL="${ABL28_MOFID_VAL:-$ABL27_ROOT/labels/mofid_val_${ABL28_NAME}.csv}"
export ABL28_PAIRS="${ABL28_PAIRS:-$ABL28_ROOT/labels/jepa_pairs_train_${ABL28_NAME}.csv}"
export ABL28_PAIRS_VAL="${ABL28_PAIRS_VAL:-$ABL28_ROOT/labels/jepa_pairs_val_${ABL28_NAME}.csv}"
export ABL28_CKPT_DIR="${ABL28_CKPT_DIR:-$HYDRA_JOBS/singlerun/${ABL28_TAG}}"
export ABL28_CKPT="${ABL28_CKPT:-$ABL28_CKPT_DIR/mofid_jepa.pt}"
export ABL28_PRED="${ABL28_PRED:-$ABL28_ROOT/results/pred_mofid_${ABL28_NAME}.csv}"
export ABL28_OUT="${ABL28_OUT:-$ABL28_ROOT/results/refine_jepa_${ABL28_NAME}}"
export ABL28_K="${ABL28_K:-5}"
export ABL28_EPOCHS="${ABL28_EPOCHS:-60}"
export ABL28_CHUNK_CKPT="${ABL28_CHUNK_CKPT:-$ABL27_CKPT}"

mkdir -p "$ABL28_ROOT/logs" "$ABL28_ROOT/labels" "$ABL28_ROOT/clouds" "$ABL28_ROOT/results" "$ABL28_CKPT_DIR"
echo "=== ablation_28 ($ABL28_NAME) k=$ABL28_K ==="
echo "mofid train: $ABL28_MOFID_TRAIN"
echo "jepa ckpt  : $ABL28_CKPT"
echo "chunk ckpt : $ABL28_CHUNK_CKPT"
