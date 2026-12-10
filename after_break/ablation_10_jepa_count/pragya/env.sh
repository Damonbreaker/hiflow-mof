#!/usr/bin/env bash
# Ablation 10. Source from the pipeline root after pragya/common_env.sh.
# Reuses the ablation 9 neighbor table. Does not resume ablation 9 runs.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_10_jepa_count" ]; then
    echo "ablation_10_jepa_count/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL10_ROOT="$PIPELINE_ROOT/after_break/ablation_10_jepa_count"
export ABL10_TAG="${ABL10_TAG:-ablation_10_jepa_count}"
export ABL10_TABLE="${ABL10_TABLE:-$PIPELINE_ROOT/after_break/ablation_9_jepa_delta/neighbor_table.pt}"
export ABL10_MAX_EPOCHS="${ABL10_MAX_EPOCHS:-3000}"
export ABL10_ES_PATIENCE="${ABL10_ES_PATIENCE:-100}"

mkdir -p "$ABL10_ROOT/logs"
echo "=== ablation_10_jepa_count ==="
echo "Neighbor table : $ABL10_TABLE"
echo "max_epochs=$ABL10_MAX_EPOCHS  early_stopping_patience=$ABL10_ES_PATIENCE"

abl10_run_dir() {
    local variant="$1"
    echo "$HYDRA_JOBS/singlerun/${ABL10_TAG}/stage2_${variant}"
}
