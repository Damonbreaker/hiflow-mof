#!/usr/bin/env bash
# Ablation 18: full-structure MPNN + property critic.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_18_structure_critic" ]; then
    echo "ablation_18_structure_critic/ missing under $PIPELINE_ROOT"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL18_ROOT="$PIPELINE_ROOT/after_break/ablation_18_structure_critic"
export ABL18_TAG="${ABL18_TAG:-ablation_18_structure_critic}"
export ABL18_BACKBONE="${ABL18_BACKBONE:-escn}"
export ABL18_RUN_DIR="${ABL18_RUN_DIR:-$HYDRA_JOBS/singlerun/${ABL18_TAG}/${ABL18_BACKBONE}_critic}"
export ABL18_MAX_EPOCHS="${ABL18_MAX_EPOCHS:-3000}"
export ABL18_ES_PATIENCE="${ABL18_ES_PATIENCE:-100}"

mkdir -p "$ABL18_ROOT/logs"
echo "=== ablation_18_structure_critic ==="
echo "Backbone : $ABL18_BACKBONE"
echo "Run dir  : $ABL18_RUN_DIR"
