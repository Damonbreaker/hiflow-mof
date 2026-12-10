#!/usr/bin/env bash
# Ablation 19d: AtomMOF-style BB → atom-flow on property objective.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_19d_atomflow" ]; then
    echo "ablation_19d_atomflow/ missing under $PIPELINE_ROOT"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL19D_ROOT="$PIPELINE_ROOT/after_break/ablation_19d_atomflow"
export ABL19D_TAG="${ABL19D_TAG:-ablation_19d_atomflow}"
export ABL19D_RESULTS="${ABL19D_RESULTS:-$ABL19D_ROOT/results}"
export ABL19D_VENDOR="${ABL19D_VENDOR:-$ABL19D_ROOT/vendor}"
export ABL19D_ATOMMOF_ROOT="${ABL19D_ATOMMOF_ROOT:-$ABL19D_VENDOR/AtomMOF}"
export ABL19D_ATOMMOF_GIT="${ABL19D_ATOMMOF_GIT:-https://github.com/nayoung10/AtomMOF.git}"

# Prefer Ablation-7 train cloud (same as 19a/b).
export ABL19D_CLOUD="${ABL19D_CLOUD:-${ABL7_CLOUD:-$PIPELINE_ROOT/after_break/ablation_7_energy_cond/property_cloud_train.pt}}"
export ABL19D_QUERY_CSV="${ABL19D_QUERY_CSV:-$ODAC_DATA_ROOT/test.csv}"
export ABL19D_TRAIN_CSV="${ABL19D_TRAIN_CSV:-$ODAC_DATA_ROOT/train.csv}"
export ABL19D_VAL_CSV="${ABL19D_VAL_CSV:-$ODAC_DATA_ROOT/val.csv}"
export ABL19D_K="${ABL19D_K:-5}"
export ABL19D_MAX_QUERIES="${ABL19D_MAX_QUERIES:-200}"
export ABL19D_POOL="${ABL19D_POOL:-32}"
export ABL19D_GRAPH_POOL="${ABL19D_GRAPH_POOL:-48}"
export ABL19D_DIVERSITY_WEIGHT="${ABL19D_DIVERSITY_WEIGHT:-0.65}"
export ABL19D_TARGET_STEPS="${ABL19D_TARGET_STEPS:-12}"
export ABL19D_ASCENT_EPOCHS="${ABL19D_ASCENT_EPOCHS:-18}"
export ABL19D_ASCENT_STEPS="${ABL19D_ASCENT_STEPS:-5}"
export ABL19D_ODE="${ABL19D_ODE:-100}"
export ABL19D_BATCH="${ABL19D_BATCH:-4}"

mkdir -p "$ABL19D_ROOT/logs" "$ABL19D_RESULTS" "$ABL19D_VENDOR"
echo "=== ablation_19d_atomflow ==="
echo "Results : $ABL19D_RESULTS"
echo "AtomMOF : $ABL19D_ATOMMOF_ROOT"
echo "Cloud   : $ABL19D_CLOUD"
