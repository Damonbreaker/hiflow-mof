#!/usr/bin/env bash
# Ablation 16: LoRA on UMA-S Stage 2 (+ attn pool).

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_16_lora_uma" ]; then
    echo "ablation_16_lora_uma/ missing under $PIPELINE_ROOT"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL16_ROOT="$PIPELINE_ROOT/after_break/ablation_16_lora_uma"
export ABL16_TAG="${ABL16_TAG:-ablation_16_lora_uma}"
export ABL16_RUN_DIR="${ABL16_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL16_TAG}/stage2}"
export ABL16_MAX_EPOCHS="${ABL16_MAX_EPOCHS:-3000}"
export ABL16_ES_PATIENCE="${ABL16_ES_PATIENCE:-100}"
# Default: common local UMA-S path used elsewhere in this project.
export ABL16_UMA_CKPT="${ABL16_UMA_CKPT:-${UMA_CHECKPOINT:-$PIPELINE_ROOT/checkpoints/uma-s-1p2.pt}}"
if [ ! -f "$ABL16_UMA_CKPT" ]; then
    # fall back to first matching uma*.pt under checkpoints/
    cand=$(ls "$PIPELINE_ROOT"/checkpoints/uma*.pt 2>/dev/null | head -1 || true)
    if [ -n "$cand" ]; then
        export ABL16_UMA_CKPT="$cand"
    fi
fi

mkdir -p "$ABL16_ROOT/logs"
echo "=== ablation_16_lora_uma ==="
echo "UMA ckpt : $ABL16_UMA_CKPT"
echo "Run dir  : $ABL16_RUN_DIR"
