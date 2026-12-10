#!/usr/bin/env bash
# Ablation 21: coarse-grained (SBU super-node) crystal graph encoder.
# Source from the pipeline root after pragya/common_env.sh.
#   ABL21_BACKBONE  painn | scalar        ABL21_AXIS=1  principal-axis vector init
#   ABL21_TAG       run name (default cg_<backbone>[_axis])
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL21_ROOT="$PIPELINE_ROOT/after_break/ablation_21_cg_gnn"
export ABL21_BACKBONE="${ABL21_BACKBONE:-painn}"
export ABL21_AXIS="${ABL21_AXIS:-0}"
_default_tag="cg_${ABL21_BACKBONE}"
[ "$ABL21_AXIS" = "1" ] && _default_tag="${_default_tag}_axis"
export ABL21_TAG="${ABL21_TAG:-$_default_tag}"
export ABL21_CACHE="${ABL21_CACHE:-$ABL21_ROOT/cache}"
export ABL21_OUT="${ABL21_OUT:-$ABL21_ROOT/runs/$ABL21_TAG}"
export ABL21_LABELS="${ABL21_LABELS:-$PIPELINE_ROOT/after_break/ablation_20_property_flow/labels/mof_labels.csv}"
export ABL21_EPOCHS="${ABL21_EPOCHS:-40}"
export ABL21_STEPS="${ABL21_STEPS:-200}"
export ABL21_HIDDEN="${ABL21_HIDDEN:-128}"
export ABL21_LAYERS="${ABL21_LAYERS:-3}"
export ABL21_CUTOFF="${ABL21_CUTOFF:-20.0}"
export ABL21_CON_WEIGHT="${ABL21_CON_WEIGHT:-1.0}"
export ABL21_PROP_WEIGHT="${ABL21_PROP_WEIGHT:-1.0}"
mkdir -p "$ABL21_ROOT/logs" "$ABL21_CACHE" "$ABL21_OUT"
