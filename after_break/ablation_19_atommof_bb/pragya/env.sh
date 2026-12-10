#!/usr/bin/env bash
# Ablation 19: AtomMOF-inspired BB overlap + energy steer + critic rank.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_19_atommof_bb" ]; then
    echo "ablation_19_atommof_bb/ missing under $PIPELINE_ROOT"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL19_ROOT="$PIPELINE_ROOT/after_break/ablation_19_atommof_bb"
export ABL19_TAG="${ABL19_TAG:-ablation_19_atommof_bb}"
export ABL19_RESULTS="${ABL19_RESULTS:-$ABL19_ROOT/results}"
# Prefer Ablation-7 train cloud if present (same as energy-neighbor Stage 3).
export ABL19_CLOUD="${ABL19_CLOUD:-${ABL7_CLOUD:-$PIPELINE_ROOT/after_break/ablation_7_energy_cond/property_cloud_train.pt}}"
if [ ! -f "$ABL19_CLOUD" ] && [ -f "${ODAC_DATA_ROOT:-}/property_cloud.pt" ]; then
    export ABL19_CLOUD="$ODAC_DATA_ROOT/property_cloud.pt"
fi
export ABL19_QUERY_CSV="${ABL19_QUERY_CSV:-$ODAC_DATA_ROOT/test.csv}"
export ABL19_TRAIN_CSV="${ABL19_TRAIN_CSV:-$ODAC_DATA_ROOT/train.csv}"
export ABL19_CRITIC_DIR="${ABL19_CRITIC_DIR:-$HYDRA_JOBS/singlerun/ablation_18_structure_critic/escn_critic}"
export ABL19_K="${ABL19_K:-5}"
export ABL19_MAX_QUERIES="${ABL19_MAX_QUERIES:-200}"

mkdir -p "$ABL19_ROOT/logs" "$ABL19_RESULTS"
echo "=== ablation_19_atommof_bb ==="
echo "Cloud   : $ABL19_CLOUD"
echo "Results : $ABL19_RESULTS"
