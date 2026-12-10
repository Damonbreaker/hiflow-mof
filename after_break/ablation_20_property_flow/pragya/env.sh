#!/usr/bin/env bash
# Ablation 20: property-conditioned, retrieval-anchored flow with CFG.
# Source from the pipeline root after pragya/common_env.sh.
#
#   ABL20_PROP    label column (co2_up_mean | co2_up_20k | h2o_up_mean |
#                 eads_co2_min | eads_co2_mean | eads_h2o_min | ...)
#   ABL20_FD=1    family-disjoint train set (no train MOF shares a parent with
#                 any val/test MOF). Separate data root, runs and cloud.
#   ABL20_MISSING null (keep unlabeled train frames on the CFG null branch) | drop

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_20_property_flow" ]; then
    echo "ablation_20_property_flow/ missing under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL20_ROOT="$PIPELINE_ROOT/after_break/ablation_20_property_flow"
# Default: H2O uptake, family-disjoint (property weakly composition-tied).
export ABL20_PROP="${ABL20_PROP:-h2o_up_mean}"
export ABL20_FD="${ABL20_FD:-1}"
export ABL20_MISSING="${ABL20_MISSING:-null}"
SUFFIX=""
[ "$ABL20_FD" = "1" ] && SUFFIX="_fd"
export ABL20_NAME="${ABL20_PROP}${SUFFIX}"
export ABL20_TAG="${ABL20_TAG:-ablation_20_${ABL20_NAME}}"

# Prefer extended labels (working capacity / selectivity) when present.
if [ -z "${ABL20_LABELS:-}" ]; then
    if [ -f "$ABL20_ROOT/labels/mof_labels_ext.csv" ]; then
        export ABL20_LABELS="$ABL20_ROOT/labels/mof_labels_ext.csv"
    else
        export ABL20_LABELS="$ABL20_ROOT/labels/mof_labels.csv"
    fi
else
    export ABL20_LABELS
fi
if [ -z "${ABL20_SRC_ROOT:-}" ]; then
    if [ -f "$PIPELINE_ROOT/data/odac_nle150/train.csv" ]; then
        ABL20_SRC_ROOT="$PIPELINE_ROOT/data/odac_nle150"
    elif [ -f "$PIPELINE_ROOT/baselines/crystalflow/data/odac_nle150/train.csv" ]; then
        ABL20_SRC_ROOT="$PIPELINE_ROOT/baselines/crystalflow/data/odac_nle150"
    else
        ABL20_SRC_ROOT="$PIPELINE_ROOT/data/odac_nle150"
    fi
fi
export ABL20_SRC_ROOT
export ABL20_DATA_ROOT="${ABL20_DATA_ROOT:-$PIPELINE_ROOT/data/odac_nle150_prop_${ABL20_NAME}}"
export ABL20_CLOUD="${ABL20_CLOUD:-$ABL20_ROOT/clouds/property_cloud_${ABL20_NAME}.pt}"

export ABL20_STAGE1_DIR="${ABL20_STAGE1_DIR:-$HYDRA_JOBS/singlerun/ablation_1_study/stage1_n}"
export ABL20_STAGE2_DIR="${ABL20_STAGE2_DIR:-$HYDRA_JOBS/singlerun/${ABL20_TAG}/stage2_prop}"
export ABL20_STAGE3_DIR="${ABL20_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL20_TAG}/stage3_flow}"
export ABL20_CRITIC_BACKBONE="${ABL20_CRITIC_BACKBONE:-escn}"
export ABL20_CRITIC_DIR="${ABL20_CRITIC_DIR:-$HYDRA_JOBS/singlerun/${ABL20_TAG}/critic_${ABL20_CRITIC_BACKBONE}}"

export ABL20_MAX_EPOCHS="${ABL20_MAX_EPOCHS:-3000}"
export ABL20_ES_PATIENCE="${ABL20_ES_PATIENCE:-50}"
case "$ABL20_CRITIC_BACKBONE" in
    mace) _default_epochs=60 ;;
    *)    _default_epochs=12 ;;   # batch-1 backbones (uma/escn/...): ~20k steps per epoch
esac
export ABL20_CRITIC_EPOCHS="${ABL20_CRITIC_EPOCHS:-$_default_epochs}"
export ABL20_CRITIC_PATIENCE="${ABL20_CRITIC_PATIENCE:-12}"
export ABL20_NEIGHBORS="${ABL20_NEIGHBORS:-5}"
export ABL20_NEIGHBOR_WEIGHT="${ABL20_NEIGHBOR_WEIGHT:-0.6}"
export ABL20_COND_DROPOUT="${ABL20_COND_DROPOUT:-0.15}"
export ABL20_EXCLUDE="${ABL20_EXCLUDE:-parent}"   # none | mof | parent (training start pool)
export ABL20_N_TOL="${ABL20_N_TOL:-10}"
export ABL20_GAMMAS="${ABL20_GAMMAS:-1.0 1.5 2.0 3.0}"
export ABL20_GAMMAS="${ABL20_GAMMAS//[+,]/ }"   # qsub -v passes 1.0+1.5+2.0

# MACE needs e3nn 0.4.4 on a side path (Ablation 15: install_mace_e3nn.sh).
_MACE_PY="$PIPELINE_ROOT/checkpoints/odac_mpnn/mace_py"
if [ -d "$_MACE_PY/e3nn" ] && { [ "$ABL20_CRITIC_BACKBONE" = "mace" ] || [ "${ABL20_EVAL_BACKBONE:-}" = "mace" ]; }; then
    export PYTHONPATH="$_MACE_PY${PYTHONPATH:+:$PYTHONPATH}"
fi

mkdir -p "$ABL20_ROOT/logs" "$ABL20_ROOT/clouds"

# Mean/std of the label over labelled train frames (written by make_property_dataset.py).
abl20_stats_overrides() {
    "$JOINT_PYTHON" - <<PY
import json
s = json.load(open("$ABL20_DATA_ROOT/property_stats.json"))
print(f"model.energy_total_mean={s['mean']:.6f} model.energy_total_std={s['std']:.6f}")
PY
}

abl20_best_ckpt() {
    "$JOINT_PYTHON" - <<PY
from pathlib import Path
d = Path("$1")
ckpts = sorted(d.glob("epoch=*.ckpt"), key=lambda p: p.stat().st_mtime)
if not ckpts:
    raise SystemExit(f"no epoch=*.ckpt in {d}")
print(ckpts[-1])
PY
}

echo "=== ablation_20 ($ABL20_NAME) ==="
echo "data root   : $ABL20_DATA_ROOT   (missing=$ABL20_MISSING family_disjoint=$ABL20_FD)"
echo "stage2/3    : $ABL20_STAGE2_DIR | $ABL20_STAGE3_DIR"
echo "critic      : $ABL20_CRITIC_DIR ($ABL20_CRITIC_BACKBONE)"
echo "cond_dropout=$ABL20_COND_DROPOUT  n_tol=$ABL20_N_TOL  gammas=$ABL20_GAMMAS"
