#!/usr/bin/env bash
# Ablation-3 env. Stage 1 only: [z, energy_total] -> atom count.
# Source from the pipeline root after pragya/common_env.sh.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_3_energy_total" ]; then
    echo "ablation_3_energy_total/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL3_ROOT="$PIPELINE_ROOT/after_break/ablation_3_energy_total"
export ABL3_TAG="${ABL3_TAG:-ablation_3_energy_total}"
export ABL3_MAX_EPOCHS="${ABL3_MAX_EPOCHS:-3000}"
export ABL3_ES_PATIENCE="${ABL3_ES_PATIENCE:-50}"

export ABL3_DIR_MEAN="${ABL3_DIR_MEAN:-$HYDRA_JOBS/singlerun/${ABL3_TAG}/stage1_n_mean_etot}"
export ABL3_DIR_ATTN="${ABL3_DIR_ATTN:-$HYDRA_JOBS/singlerun/${ABL3_TAG}/stage1_n_attn_etot}"
export ABL3_DIR_HMEAN="${ABL3_DIR_HMEAN:-$HYDRA_JOBS/singlerun/${ABL3_TAG}/stage1_n_hier_mean_etot}"
export ABL3_DIR_HATTN="${ABL3_DIR_HATTN:-$HYDRA_JOBS/singlerun/${ABL3_TAG}/stage1_n_hier_attn_etot}"

mkdir -p "$ABL3_ROOT/logs"
echo "=== ablation_3_energy_total (Stage 1 only) ==="
echo "flat mean : $ABL3_DIR_MEAN"
echo "flat attn : $ABL3_DIR_ATTN"
echo "hier mean : $ABL3_DIR_HMEAN"
echo "hier attn : $ABL3_DIR_HATTN"
echo "max_epochs=$ABL3_MAX_EPOCHS  early_stopping_patience=$ABL3_ES_PATIENCE"
