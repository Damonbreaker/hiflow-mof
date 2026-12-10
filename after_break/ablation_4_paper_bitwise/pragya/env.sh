#!/usr/bin/env bash
# Ablation-4 env. Stage 1 only: paper bitwise MLP on [pool, energy_total].
# Source from the pipeline root after pragya/common_env.sh.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_4_paper_bitwise" ]; then
    echo "ablation_4_paper_bitwise/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL4_ROOT="$PIPELINE_ROOT/after_break/ablation_4_paper_bitwise"
export ABL4_TAG="${ABL4_TAG:-ablation_4_paper_bitwise}"
export ABL4_MAX_EPOCHS="${ABL4_MAX_EPOCHS:-3000}"
export ABL4_ES_PATIENCE="${ABL4_ES_PATIENCE:-50}"

export ABL4_DIR_MEAN="${ABL4_DIR_MEAN:-$HYDRA_JOBS/singlerun/${ABL4_TAG}/stage1_n_paper_mean}"
export ABL4_DIR_ATTN="${ABL4_DIR_ATTN:-$HYDRA_JOBS/singlerun/${ABL4_TAG}/stage1_n_paper_attn}"
export ABL4_DIR_HMEAN="${ABL4_DIR_HMEAN:-$HYDRA_JOBS/singlerun/${ABL4_TAG}/stage1_n_paper_hier_mean}"
export ABL4_DIR_HATTN="${ABL4_DIR_HATTN:-$HYDRA_JOBS/singlerun/${ABL4_TAG}/stage1_n_paper_hier_attn}"

mkdir -p "$ABL4_ROOT/logs"
echo "=== ablation_4_paper_bitwise (Stage 1 only, no KL) ==="
echo "flat mean : $ABL4_DIR_MEAN"
echo "flat attn : $ABL4_DIR_ATTN"
echo "hier mean : $ABL4_DIR_HMEAN"
echo "hier attn : $ABL4_DIR_HATTN"
echo "max_epochs=$ABL4_MAX_EPOCHS  early_stopping_patience=$ABL4_ES_PATIENCE"
