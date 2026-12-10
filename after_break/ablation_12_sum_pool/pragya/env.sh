#!/usr/bin/env bash
# Ablation 12. Source from the pipeline root after pragya/common_env.sh.
# Cross-MOF neighbor, and the table also stores the sum of UMA node features.
# Ablation 9 and 11 tables are not reused.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_12_sum_pool" ]; then
    echo "ablation_12_sum_pool/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL12_ROOT="$PIPELINE_ROOT/after_break/ablation_12_sum_pool"
export ABL12_TAG="${ABL12_TAG:-ablation_12_sum_pool}"
export ABL12_TABLE="${ABL12_TABLE:-$ABL12_ROOT/neighbor_table.pt}"
export ABL12_MAX_EPOCHS="${ABL12_MAX_EPOCHS:-3000}"
export ABL12_ES_PATIENCE="${ABL12_ES_PATIENCE:-100}"

mkdir -p "$ABL12_ROOT/logs"
echo "=== ablation_12_sum_pool ==="
echo "Neighbor table : $ABL12_TABLE"
echo "max_epochs=$ABL12_MAX_EPOCHS  early_stopping_patience=$ABL12_ES_PATIENCE"

abl12_run_dir() {
    local variant="$1"
    echo "$HYDRA_JOBS/singlerun/${ABL12_TAG}/stage2_${variant}"
}
