#!/usr/bin/env bash
# Ablation 13 Stage 1. Reuses the ablation 12 cross-MOF neighbor table.
# Node features are read from the frozen UMA cache at train time.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_13_attention_jepa" ]; then
    echo "ablation_13_attention_jepa/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL13_ROOT="$PIPELINE_ROOT/after_break/ablation_13_attention_jepa"
export ABL13_TAG="${ABL13_TAG:-ablation_13_attention_jepa}"
export ABL13_TABLE="${ABL13_TABLE:-$PIPELINE_ROOT/after_break/ablation_12_sum_pool/neighbor_table.pt}"
export ABL13_EMBEDDINGS="${ABL13_EMBEDDINGS:-$JOINT_UMA_EMBED_TRAIN}"
export ABL13_MAX_EPOCHS="${ABL13_MAX_EPOCHS:-3000}"
export ABL13_ES_PATIENCE="${ABL13_ES_PATIENCE:-100}"

mkdir -p "$ABL13_ROOT/logs"
echo "=== ablation_13_attention_jepa ==="
echo "Neighbor table : $ABL13_TABLE"
echo "UMA nodes      : $ABL13_EMBEDDINGS"
echo "max_epochs=$ABL13_MAX_EPOCHS  early_stopping_patience=$ABL13_ES_PATIENCE"

abl13_run_dir() {
    echo "$HYDRA_JOBS/singlerun/${ABL13_TAG}/stage1_delta"
}
