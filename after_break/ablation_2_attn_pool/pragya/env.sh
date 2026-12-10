#!/usr/bin/env bash
# Ablation-2 env. Attention pooling is Stage 1 only.
# Source from the pipeline root after pragya/common_env.sh.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_2_attn_pool" ]; then
    echo "ablation_2_attn_pool/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL2_ROOT="$PIPELINE_ROOT/after_break/ablation_2_attn_pool"
export ABL2_TAG="${ABL2_TAG:-ablation_2_attn_pool}"
export ABL2_STAGE1_DIR="${ABL2_STAGE1_DIR:-$HYDRA_JOBS/singlerun/${ABL2_TAG}/stage1_n_attn}"
export ABL2_STAGE1_HIER_DIR="${ABL2_STAGE1_HIER_DIR:-$HYDRA_JOBS/singlerun/${ABL2_TAG}/stage1_n_hier_attn}"
export ABL2_MAX_EPOCHS="${ABL2_MAX_EPOCHS:-3000}"
export ABL2_ES_PATIENCE="${ABL2_ES_PATIENCE:-50}"

mkdir -p "$ABL2_ROOT/logs"

echo "=== ablation_2_attn_pool (Stage 1 only; Stage 2/3 stay mean-pool) ==="
echo "Stage 1 flat attn : $ABL2_STAGE1_DIR"
echo "Stage 1 hier attn : $ABL2_STAGE1_HIER_DIR"
echo "max_epochs=$ABL2_MAX_EPOCHS  early_stopping_patience=$ABL2_ES_PATIENCE"
