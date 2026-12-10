#!/usr/bin/env bash
# Ablation 17 joint: NequIP/radial Stage-2 prior + Stage-3 flow. Own run dirs only.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_17_joint" ]; then
    echo "ablation_17_joint/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"
source "$PIPELINE_ROOT/after_break/ablation_7_energy_cond/pragya/env.sh"
source "$PIPELINE_ROOT/after_break/ablation_17_nequip/pragya/env.sh"

export ABL17J_ROOT="$PIPELINE_ROOT/after_break/ablation_17_joint"
export ABL17J_TAG="${ABL17J_TAG:-ablation_17_joint}"
export ABL17J_STAGE2_DIR="${ABL17J_STAGE2_DIR:-$ABL17_RUN_DIR}"
export ABL17J_RUN_DIR="${ABL17J_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL17J_TAG}/nequip_joint}"
export ABL17J_MAX_EPOCHS="${ABL17J_MAX_EPOCHS:-3000}"
export ABL17J_ES_PATIENCE="${ABL17J_ES_PATIENCE:-100}"
export ABL17J_PRIOR_LOSS_WEIGHT="${ABL17J_PRIOR_LOSS_WEIGHT:-1.0}"
export ABL17J_PRIOR_LR="${ABL17J_PRIOR_LR:-1.0e-4}"
export ABL17J_PRIOR_ENCODER_LR="${ABL17J_PRIOR_ENCODER_LR:-1.0e-4}"
export ABL17J_PRIOR_POOL="${ABL17J_PRIOR_POOL:-attn}"
export ABL17J_TRAIN_N_HEAD="${ABL17J_TRAIN_N_HEAD:-false}"
export ABL17J_CLOUD="${ABL17J_CLOUD:-$ABL7_CLOUD}"
export ABL17J_NEIGHBORS="${ABL17J_NEIGHBORS:-$ABL7_NEIGHBORS}"
export ABL17J_NEIGHBOR_WEIGHT="${ABL17J_NEIGHBOR_WEIGHT:-$ABL7_NEIGHBOR_WEIGHT}"

mkdir -p "$ABL17J_ROOT/logs"
echo "=== ablation_17_joint ==="
echo "Stage 2 prior : $ABL17J_STAGE2_DIR"
echo "Joint run     : $ABL17J_RUN_DIR"
echo "Cloud         : $ABL17J_CLOUD"
echo "prior_pool=$ABL17J_PRIOR_POOL  prior_encoder_lr=$ABL17J_PRIOR_ENCODER_LR"
echo "prior_loss_weight=$ABL17J_PRIOR_LOSS_WEIGHT  prior_lr=$ABL17J_PRIOR_LR"
echo "joint_train_n_head=$ABL17J_TRAIN_N_HEAD"
echo "max_epochs=$ABL17J_MAX_EPOCHS  early_stopping_patience=$ABL17J_ES_PATIENCE"
