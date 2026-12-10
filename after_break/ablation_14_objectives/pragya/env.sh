#!/usr/bin/env bash
# Ablation 14. Four objectives, each in its own run directory.
# The cross-MOF neighbor index is the ablation 12 table. It is not rebuilt.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_14_objectives" ]; then
    echo "ablation_14_objectives/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL14_ROOT="$PIPELINE_ROOT/after_break/ablation_14_objectives"
export ABL14_TAG="${ABL14_TAG:-ablation_14_objectives}"
export ABL14_TABLE="${ABL14_TABLE:-$PIPELINE_ROOT/after_break/ablation_12_sum_pool/neighbor_table.pt}"
export ABL14_EMBEDDINGS="${ABL14_EMBEDDINGS:-$JOINT_UMA_EMBED_TRAIN}"
export ABL14_CRYSTALS="${ABL14_CRYSTALS:-$ODAC_DATA_ROOT/train.pt}"
export ABL14_MAX_EPOCHS="${ABL14_MAX_EPOCHS:-3000}"
export ABL14_ES_PATIENCE="${ABL14_ES_PATIENCE:-100}"

mkdir -p "$ABL14_ROOT/logs"
echo "=== ablation_14_objectives ==="
echo "Neighbor table : $ABL14_TABLE"
echo "UMA nodes      : $ABL14_EMBEDDINGS"
echo "Train crystals : $ABL14_CRYSTALS"

abl14_run_dir() {
    local variant="$1"
    echo "$HYDRA_JOBS/singlerun/${ABL14_TAG}/${variant}"
}
