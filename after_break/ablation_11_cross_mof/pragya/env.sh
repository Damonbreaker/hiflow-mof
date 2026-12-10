#!/usr/bin/env bash
# Ablation 11. Source from the pipeline root after pragya/common_env.sh.
# The neighbor is the closest training crystal from a different MOF.
# Stage 2 is the ablation 10 model. Ablation 9 and 10 tables are not reused.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_11_cross_mof" ]; then
    echo "ablation_11_cross_mof/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL11_ROOT="$PIPELINE_ROOT/after_break/ablation_11_cross_mof"
export ABL11_TAG="${ABL11_TAG:-ablation_11_cross_mof}"
export ABL11_TABLE="${ABL11_TABLE:-$ABL11_ROOT/neighbor_table.pt}"
export ABL11_MAX_EPOCHS="${ABL11_MAX_EPOCHS:-3000}"
export ABL11_ES_PATIENCE="${ABL11_ES_PATIENCE:-100}"

mkdir -p "$ABL11_ROOT/logs"
echo "=== ablation_11_cross_mof ==="
echo "Neighbor table : $ABL11_TABLE"
echo "max_epochs=$ABL11_MAX_EPOCHS  early_stopping_patience=$ABL11_ES_PATIENCE"

abl11_run_dir() {
    local variant="$1"
    echo "$HYDRA_JOBS/singlerun/${ABL11_TAG}/stage2_${variant}"
}
