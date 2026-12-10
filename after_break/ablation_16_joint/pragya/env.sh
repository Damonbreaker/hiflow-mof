#!/usr/bin/env bash
# Ablation 16 joint: LoRA-UMA Stage-2 prior + Stage-3 flow. Own run dirs only.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_16_joint" ]; then
    echo "ablation_16_joint/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"
source "$PIPELINE_ROOT/after_break/ablation_7_energy_cond/pragya/env.sh"
source "$PIPELINE_ROOT/after_break/ablation_16_lora_uma/pragya/env.sh"

export ABL16J_ROOT="$PIPELINE_ROOT/after_break/ablation_16_joint"
export ABL16J_TAG="${ABL16J_TAG:-ablation_16_joint}"
export ABL16J_STAGE2_DIR="${ABL16J_STAGE2_DIR:-$ABL16_RUN_DIR}"
export ABL16J_RUN_DIR="${ABL16J_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL16J_TAG}/lora_joint}"
export ABL16J_MAX_EPOCHS="${ABL16J_MAX_EPOCHS:-3000}"
export ABL16J_ES_PATIENCE="${ABL16J_ES_PATIENCE:-100}"
export ABL16J_PRIOR_LOSS_WEIGHT="${ABL16J_PRIOR_LOSS_WEIGHT:-1.0}"
export ABL16J_PRIOR_LR="${ABL16J_PRIOR_LR:-1.0e-4}"
export ABL16J_PRIOR_ENCODER_LR="${ABL16J_PRIOR_ENCODER_LR:-1.0e-4}"
export ABL16J_PRIOR_POOL="${ABL16J_PRIOR_POOL:-attn}"
export ABL16J_TRAIN_N_HEAD="${ABL16J_TRAIN_N_HEAD:-false}"
export ABL16J_CLOUD="${ABL16J_CLOUD:-$ABL7_CLOUD}"
export ABL16J_NEIGHBORS="${ABL16J_NEIGHBORS:-$ABL7_NEIGHBORS}"
export ABL16J_NEIGHBOR_WEIGHT="${ABL16J_NEIGHBOR_WEIGHT:-$ABL7_NEIGHBOR_WEIGHT}"

mkdir -p "$ABL16J_ROOT/logs"
echo "=== ablation_16_joint ==="
echo "Stage 2 prior : $ABL16J_STAGE2_DIR"
echo "Joint run     : $ABL16J_RUN_DIR"
echo "Cloud         : $ABL16J_CLOUD"
echo "prior_pool=$ABL16J_PRIOR_POOL  prior_encoder_lr=$ABL16J_PRIOR_ENCODER_LR"
echo "prior_loss_weight=$ABL16J_PRIOR_LOSS_WEIGHT  prior_lr=$ABL16J_PRIOR_LR"
echo "joint_train_n_head=$ABL16J_TRAIN_N_HEAD"
echo "max_epochs=$ABL16J_MAX_EPOCHS  early_stopping_patience=$ABL16J_ES_PATIENCE"
