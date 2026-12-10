#!/usr/bin/env bash
# Ablation 22: SDF pore descriptors. Source from the pipeline root after pragya/common_env.sh.
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"
export ABL22_ROOT="$PIPELINE_ROOT/after_break/ablation_22_pore_sdf"
export ABL22_CACHE="${ABL22_CACHE:-$ABL22_ROOT/cache}"
export ABL22_OUT="${ABL22_OUT:-$ABL22_ROOT/runs/pore}"
export ABL22_LABELS="${ABL22_LABELS:-$PIPELINE_ROOT/after_break/ablation_20_property_flow/labels/mof_labels.csv}"
export ABL22_FRAMES="${ABL22_FRAMES:-4}"            # frames per MOF for the pore cache
export ABL22_TARGETS="${ABL22_TARGETS:-co2_up_mean}"  # space separated labels
export ABL22_CG_DIR="${ABL22_CG_DIR:-$PIPELINE_ROOT/after_break/ablation_21_cg_gnn/runs/cg_painn}"
# interpreter needing numpy, scipy, ase, pandas, torch (and sklearn for the boosting probe)
export ABL22_PY="${ABL22_PYTHON:-$JOINT_PYTHON}"
mkdir -p "$ABL22_ROOT/logs" "$ABL22_CACHE" "$ABL22_OUT"
