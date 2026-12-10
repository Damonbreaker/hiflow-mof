#!/usr/bin/env bash
# Ablation 15. Trainable MACE, UMA-S, eSCN, or EquiformerV2.
# The neighbor index is the ablation 12 table. It is not rebuilt.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_15_trainable_mpnn" ]; then
    echo "ablation_15_trainable_mpnn/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL15_ROOT="$PIPELINE_ROOT/after_break/ablation_15_trainable_mpnn"
export ABL15_TAG="${ABL15_TAG:-ablation_15_trainable_mpnn}"
export ABL15_TABLE="${ABL15_TABLE:-$PIPELINE_ROOT/after_break/ablation_12_sum_pool/neighbor_table.pt}"
export ABL15_CRYSTALS="${ABL15_CRYSTALS:-$ODAC_DATA_ROOT/train.pt}"
export ABL15_MAX_EPOCHS="${ABL15_MAX_EPOCHS:-3000}"
export ABL15_ES_PATIENCE="${ABL15_ES_PATIENCE:-100}"

mkdir -p "$ABL15_ROOT/logs"
echo "=== ablation_15_trainable_mpnn ==="
echo "Neighbor table : $ABL15_TABLE"
echo "Train crystals : $ABL15_CRYSTALS"

abl15_run_dir() {
    local backbone="$1"
    local task="$2"
    echo "$HYDRA_JOBS/singlerun/${ABL15_TAG}/${backbone}_${task}"
}
