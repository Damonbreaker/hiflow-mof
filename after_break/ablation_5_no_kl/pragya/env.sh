#!/usr/bin/env bash
# Ablation-5 env. Stage 1 only: pooled UMA to the bitwise head. No latent.
# Source from the pipeline root after pragya/common_env.sh.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_5_no_kl" ]; then
    echo "ablation_5_no_kl/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL5_ROOT="$PIPELINE_ROOT/after_break/ablation_5_no_kl"
export ABL5_TAG="${ABL5_TAG:-ablation_5_no_kl}"
export ABL5_MAX_EPOCHS="${ABL5_MAX_EPOCHS:-3000}"
export ABL5_ES_PATIENCE="${ABL5_ES_PATIENCE:-50}"

export ABL5_DIR_MEAN="${ABL5_DIR_MEAN:-$HYDRA_JOBS/singlerun/${ABL5_TAG}/stage1_n_mean}"
export ABL5_DIR_ATTN="${ABL5_DIR_ATTN:-$HYDRA_JOBS/singlerun/${ABL5_TAG}/stage1_n_attn}"
export ABL5_DIR_HMEAN="${ABL5_DIR_HMEAN:-$HYDRA_JOBS/singlerun/${ABL5_TAG}/stage1_n_hier_mean}"
export ABL5_DIR_HATTN="${ABL5_DIR_HATTN:-$HYDRA_JOBS/singlerun/${ABL5_TAG}/stage1_n_hier_attn}"

mkdir -p "$ABL5_ROOT/logs"
echo "=== ablation_5_no_kl (Stage 1 only, pool to bitwise) ==="
echo "flat mean : $ABL5_DIR_MEAN"
echo "flat attn : $ABL5_DIR_ATTN"
echo "hier mean : $ABL5_DIR_HMEAN"
echo "hier attn : $ABL5_DIR_HATTN"
echo "max_epochs=$ABL5_MAX_EPOCHS  early_stopping_patience=$ABL5_ES_PATIENCE"
