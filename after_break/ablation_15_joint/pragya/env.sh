#!/usr/bin/env bash
# Ablation 15 joint: trainable MPNN Stage-2 prior + Stage-3 flow.
# Default backbone: eSCN (best Stage-2 val among ab15). Own run dirs only.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_15_joint" ]; then
    echo "ablation_15_joint/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"
source "$PIPELINE_ROOT/after_break/ablation_7_energy_cond/pragya/env.sh"
source "$PIPELINE_ROOT/after_break/ablation_15_trainable_mpnn/pragya/env.sh"

export ABL15J_ROOT="$PIPELINE_ROOT/after_break/ablation_15_joint"
export ABL15J_TAG="${ABL15J_TAG:-ablation_15_joint}"
export ABL15J_BACKBONE="${ABL15J_BACKBONE:-escn}"
export ABL15J_STAGE2_DIR="${ABL15J_STAGE2_DIR:-$(abl15_run_dir "$ABL15J_BACKBONE" stage2)}"
export ABL15J_RUN_DIR="${ABL15J_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL15J_TAG}/${ABL15J_BACKBONE}_joint}"
export ABL15J_MAX_EPOCHS="${ABL15J_MAX_EPOCHS:-3000}"
export ABL15J_ES_PATIENCE="${ABL15J_ES_PATIENCE:-100}"
export ABL15J_PRIOR_LOSS_WEIGHT="${ABL15J_PRIOR_LOSS_WEIGHT:-1.0}"
export ABL15J_PRIOR_LR="${ABL15J_PRIOR_LR:-1.0e-4}"
export ABL15J_PRIOR_ENCODER_LR="${ABL15J_PRIOR_ENCODER_LR:-1.0e-5}"
export ABL15J_PRIOR_POOL="${ABL15J_PRIOR_POOL:-attn}"
export ABL15J_TRAIN_N_HEAD="${ABL15J_TRAIN_N_HEAD:-false}"
# Reuse ablation-7 property cloud (same ODAC train energies).
export ABL15J_CLOUD="${ABL15J_CLOUD:-$ABL7_CLOUD}"
export ABL15J_NEIGHBORS="${ABL15J_NEIGHBORS:-$ABL7_NEIGHBORS}"
export ABL15J_NEIGHBOR_WEIGHT="${ABL15J_NEIGHBOR_WEIGHT:-$ABL7_NEIGHBOR_WEIGHT}"

mkdir -p "$ABL15J_ROOT/logs"
echo "=== ablation_15_joint ==="
echo "Backbone      : $ABL15J_BACKBONE"
echo "Stage 2 prior : $ABL15J_STAGE2_DIR"
echo "Joint run     : $ABL15J_RUN_DIR"
echo "Cloud         : $ABL15J_CLOUD"
echo "prior_pool=$ABL15J_PRIOR_POOL  prior_encoder_lr=$ABL15J_PRIOR_ENCODER_LR"
echo "prior_loss_weight=$ABL15J_PRIOR_LOSS_WEIGHT  prior_lr=$ABL15J_PRIOR_LR"
echo "joint_train_n_head=$ABL15J_TRAIN_N_HEAD"
echo "max_epochs=$ABL15J_MAX_EPOCHS  early_stopping_patience=$ABL15J_ES_PATIENCE"
