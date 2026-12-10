#!/usr/bin/env bash
# Ablation 6. Source from the pipeline root after pragya/common_env.sh.
# Stage 2 is the existing ablation-1 flat composition/lattice run.
# This study does not train Stage 2.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_6_property_cloud" ]; then
    echo "ablation_6_property_cloud/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL6_ROOT="$PIPELINE_ROOT/after_break/ablation_6_property_cloud"
export ABL6_TAG="${ABL6_TAG:-ablation_6_property_cloud}"
export ABL6_CLOUD="${ABL6_CLOUD:-$ABL6_ROOT/property_cloud_train.pt}"
export ABL6_STAGE2_DIR="${ABL6_STAGE2_DIR:-$HYDRA_JOBS/singlerun/ablation_1_study/stage2_props}"
export ABL6_STAGE3_DIR="${ABL6_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL6_TAG}/stage3_flow}"
export ABL6_MAX_EPOCHS="${ABL6_MAX_EPOCHS:-3000}"
export ABL6_ES_PATIENCE="${ABL6_ES_PATIENCE:-50}"
export ABL6_NEIGHBORS="${ABL6_NEIGHBORS:-5}"
export ABL6_NEIGHBOR_WEIGHT="${ABL6_NEIGHBOR_WEIGHT:-0.6}"

mkdir -p "$ABL6_ROOT/logs"
echo "=== ablation_6_property_cloud ==="
echo "Stage 2 prior (unchanged): $ABL6_STAGE2_DIR"
echo "Stage 3 flow             : $ABL6_STAGE3_DIR"
echo "Property cloud           : $ABL6_CLOUD"
echo "neighbors=$ABL6_NEIGHBORS  neighbor_weight=$ABL6_NEIGHBOR_WEIGHT"
echo "max_epochs=$ABL6_MAX_EPOCHS  early_stopping_patience=$ABL6_ES_PATIENCE"
