#!/usr/bin/env bash
# Ablation 17: radial MPNN / NequIP-style Stage 2.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_17_nequip" ]; then
    echo "ablation_17_nequip/ missing"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL17_ROOT="$PIPELINE_ROOT/after_break/ablation_17_nequip"
export ABL17_TAG="${ABL17_TAG:-ablation_17_nequip}"
export ABL17_RUN_DIR="${ABL17_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL17_TAG}/stage2}"
export ABL17_MAX_EPOCHS="${ABL17_MAX_EPOCHS:-3000}"
export ABL17_ES_PATIENCE="${ABL17_ES_PATIENCE:-100}"
export ABL17_NEQUIP_CKPT="${ABL17_NEQUIP_CKPT:-${NEQUIP_CHECKPOINT:-}}"

mkdir -p "$ABL17_ROOT/logs"
echo "=== ablation_17_nequip ==="
echo "Deploy ckpt (optional): ${ABL17_NEQUIP_CKPT:-none — builtin radial MPNN}"
echo "Run dir: $ABL17_RUN_DIR"
