#!/usr/bin/env bash
# Ablation 9. Source from the pipeline root after pragya/common_env.sh.
# Four Stage-2 runs share one neighbor table and differ by loss cost and ΔN head.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_9_jepa_delta" ]; then
    echo "ablation_9_jepa_delta/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL9_ROOT="$PIPELINE_ROOT/after_break/ablation_9_jepa_delta"
export ABL9_TAG="${ABL9_TAG:-ablation_9_jepa_delta}"
export ABL9_TABLE="${ABL9_TABLE:-$ABL9_ROOT/neighbor_table.pt}"
export ABL9_MAX_EPOCHS="${ABL9_MAX_EPOCHS:-3000}"
export ABL9_ES_PATIENCE="${ABL9_ES_PATIENCE:-50}"

mkdir -p "$ABL9_ROOT/logs"
echo "=== ablation_9_jepa_delta ==="
echo "Neighbor table : $ABL9_TABLE"
echo "max_epochs=$ABL9_MAX_EPOCHS  early_stopping_patience=$ABL9_ES_PATIENCE"

abl9_run_dir() {
    local variant="$1"
    echo "$HYDRA_JOBS/singlerun/${ABL9_TAG}/stage2_${variant}"
}
