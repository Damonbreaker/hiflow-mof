#!/usr/bin/env bash
# Environment for Ablation 24 3D geometric JEPA (PaiNN + GemNet-OC) on PRAGYA.
# Source from the pipeline root after pragya/common_env.sh.
#
# Python environments:
#   * PaiNN & cache builder : JOINT_PYTHON (standard PyTorch + ASE + sklearn env).
#   * GemNet-OC             : FAIRCHEM1_PYTHON (fairchem-core==1.10.0 env built by
#                             after_break/ablation_15_trainable_mpnn/pragya/install_fairchem1.sh).

export ABL24_ROOT="$PIPELINE_ROOT/after_break/ablation_24_representations"
export ABL24_CACHE="${ABL24_CACHE:-$ABL24_ROOT/cache}"
export ABL24_OUT="${ABL24_OUT:-$ABL24_ROOT/runs_jepa_geom}"
export ABL24_LOGS="${ABL24_LOGS:-$ABL24_ROOT/logs_jepa_geom}"

if [ -z "${ABL24_CSV_DIR:-}" ]; then
    if [ -f "$PIPELINE_ROOT/data/odac_nle150/train.csv" ]; then
        ABL24_CSV_DIR="$PIPELINE_ROOT/data/odac_nle150"
    elif [ -f "$PIPELINE_ROOT/baselines/crystalflow/data/odac_nle150/train.csv" ]; then
        ABL24_CSV_DIR="$PIPELINE_ROOT/baselines/crystalflow/data/odac_nle150"
    else
        ABL24_CSV_DIR="$PIPELINE_ROOT/data/odac_nle150"
    fi
fi
export ABL24_CSV_DIR

export ABL24_PAINN_PYTHON="${ABL24_PAINN_PYTHON:-$JOINT_PYTHON}"
export ABL24_GEMNET_PYTHON="${ABL24_GEMNET_PYTHON:-${FAIRCHEM1_PYTHON:-$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_fairchem1/bin/python}}"
export PYTHONPATH="$PIPELINE_ROOT:$ABL24_ROOT:${PYTHONPATH:-}"

mkdir -p "$ABL24_CACHE" "$ABL24_OUT" "$ABL24_LOGS"
