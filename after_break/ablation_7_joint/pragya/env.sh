#!/usr/bin/env bash
# Ablation 7 joint (Stage 2 + Stage 3 one loss). Reuses ablation-7 Stage 2
# checkpoint and property cloud. Writes only ablation_7_joint run dirs.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_7_joint" ]; then
    echo "ablation_7_joint/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"
source "$PIPELINE_ROOT/after_break/ablation_7_energy_cond/pragya/env.sh"

export ABL7J_ROOT="$PIPELINE_ROOT/after_break/ablation_7_joint"
export ABL7J_TAG="${ABL7J_TAG:-ablation_7_joint}"
export ABL7J_RUN_DIR="${ABL7J_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL7J_TAG}/joint_flow}"
export ABL7J_MAX_EPOCHS="${ABL7J_MAX_EPOCHS:-$ABL7_MAX_EPOCHS}"
export ABL7J_ES_PATIENCE="${ABL7J_ES_PATIENCE:-$ABL7_ES_PATIENCE}"
export ABL7J_PRIOR_LOSS_WEIGHT="${ABL7J_PRIOR_LOSS_WEIGHT:-1.0}"
export ABL7J_PRIOR_LR="${ABL7J_PRIOR_LR:-1.0e-4}"

mkdir -p "$ABL7J_ROOT/logs"
echo "=== ablation_7_joint ==="
echo "Stage 2 prior : $ABL7_STAGE2_DIR"
echo "Joint run     : $ABL7J_RUN_DIR"
echo "Cloud         : $ABL7_CLOUD"
echo "prior_loss_weight=$ABL7J_PRIOR_LOSS_WEIGHT  prior_lr=$ABL7J_PRIOR_LR"
echo "max_epochs=$ABL7J_MAX_EPOCHS  early_stopping_patience=$ABL7J_ES_PATIENCE"
