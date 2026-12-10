#!/usr/bin/env bash
# Ablation 7 pool: energy-pool random starts (true allowed in pool).
# Reuses ablation_7 Stage 2 + cloud. Separate run dirs for Stage 3 and joint.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_7_pool" ]; then
    echo "ablation_7_pool/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/ablation_7_energy_cond/pragya/env.sh"

export ABL7P_ROOT="$PIPELINE_ROOT/after_break/ablation_7_pool"
export ABL7P_TAG="${ABL7P_TAG:-ablation_7_pool}"
export ABL7P_STAGE3_DIR="${ABL7P_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL7P_TAG}/stage3_flow}"
export ABL7P_JOINT_DIR="${ABL7P_JOINT_DIR:-$HYDRA_JOBS/singlerun/${ABL7P_TAG}/joint_flow}"
export ABL7P_POOL_SIZE="${ABL7P_POOL_SIZE:-50}"
export ABL7P_MAX_EPOCHS="${ABL7P_MAX_EPOCHS:-$ABL7_MAX_EPOCHS}"
export ABL7P_ES_PATIENCE="${ABL7P_ES_PATIENCE:-$ABL7_ES_PATIENCE}"

mkdir -p "$ABL7P_ROOT/logs"
echo "=== ablation_7_pool ==="
echo "Stage 2 prior : $ABL7_STAGE2_DIR"
echo "Stage 3 pool  : $ABL7P_STAGE3_DIR"
echo "Joint pool    : $ABL7P_JOINT_DIR"
echo "pool_size=$ABL7P_POOL_SIZE  neighbors=$ABL7_NEIGHBORS"
