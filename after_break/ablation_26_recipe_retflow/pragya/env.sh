#!/usr/bin/env bash
# Ablation 26: LEMO-style recipe retrieval + property-conditioned RetFlow.
# Builds on Ablation 20 env; overrides cloud path and retrieval mode.
if [ ! -d "$PIPELINE_ROOT/after_break/ablation_26_recipe_retflow" ]; then
    echo "ablation_26_recipe_retflow/ missing under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/ablation_20_property_flow/pragya/env.sh"

export ABL26_ROOT="$PIPELINE_ROOT/after_break/ablation_26_recipe_retflow"
export ABL26_PROP="${ABL26_PROP:-${ABL20_PROP:-h2o_up_mean}}"
export ABL20_PROP="$ABL26_PROP"
export ABL26_FD="${ABL26_FD:-${ABL20_FD:-1}}"
export ABL20_FD="$ABL26_FD"
# Re-derive Ab20 names after override
SUFFIX=""
[ "$ABL20_FD" = "1" ] && SUFFIX="_fd"
export ABL20_NAME="${ABL20_PROP}${SUFFIX}"
export ABL26_NAME="recipe_${ABL20_NAME}"
export ABL20_TAG="${ABL26_TAG:-ablation_26_${ABL26_NAME}}"
export ABL20_STAGE2_DIR="${ABL26_STAGE2_DIR:-$HYDRA_JOBS/singlerun/${ABL20_TAG}/stage2_prop}"
export ABL20_STAGE3_DIR="${ABL26_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL20_TAG}/stage3_flow}"
export ABL20_CRITIC_DIR="${ABL26_CRITIC_DIR:-$HYDRA_JOBS/singlerun/${ABL20_TAG}/critic_${ABL20_CRITIC_BACKBONE}}"

export ABL26_RECIPE_TRAIN="${ABL26_RECIPE_TRAIN:-$ABL26_ROOT/labels/recipe_train_${ABL20_NAME}.csv}"
export ABL26_RECIPE_VAL="${ABL26_RECIPE_VAL:-$ABL26_ROOT/labels/recipe_val_${ABL20_NAME}.csv}"
export ABL26_RECIPE_TEST="${ABL26_RECIPE_TEST:-$ABL26_ROOT/labels/recipe_test_${ABL20_NAME}.csv}"
export ABL20_CLOUD="${ABL26_CLOUD:-$ABL26_ROOT/clouds/recipe_cloud_${ABL20_NAME}.pt}"
export ABL26_RETRIEVE_BY="${ABL26_RETRIEVE_BY:-recipe}"
export ABL26_REQUIRE_SAME_TOPO="${ABL26_REQUIRE_SAME_TOPO:-0}"

mkdir -p "$ABL26_ROOT/logs" "$ABL26_ROOT/clouds" "$ABL26_ROOT/labels"

echo "=== ablation_26 ($ABL26_NAME) ==="
echo "data root   : $ABL20_DATA_ROOT"
echo "recipe csv  : $ABL26_RECIPE_TRAIN"
echo "cloud       : $ABL20_CLOUD  retrieve_by=$ABL26_RETRIEVE_BY"
echo "stage2/3    : $ABL20_STAGE2_DIR | $ABL20_STAGE3_DIR"
