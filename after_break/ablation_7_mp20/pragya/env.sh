#!/usr/bin/env bash
# Ablation 7 on MP-20. Frozen UMA, 50 Gaussians of total formation energy
# (per-atom energy times N), property-cloud neighbor start. Does not write
# the ODAC ablation-7 directories.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_7_mp20" ]; then
    echo "ablation_7_mp20/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL7MP_ROOT="$PIPELINE_ROOT/after_break/ablation_7_mp20"
export ABL7MP_TAG="${ABL7MP_TAG:-ablation_7_mp20}"
export ABL7MP_DATA="${ABL7MP_DATA:-$PIPELINE_ROOT/data/mp_20}"
export ABL7MP_CLOUD="${ABL7MP_CLOUD:-$ABL7MP_ROOT/property_cloud_train.pt}"
export ABL7MP_STAGE2_DIR="${ABL7MP_STAGE2_DIR:-$HYDRA_JOBS/singlerun/${ABL7MP_TAG}/stage2_energy}"
export ABL7MP_STAGE3_DIR="${ABL7MP_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL7MP_TAG}/stage3_flow}"
export ABL7MP_MAX_EPOCHS="${ABL7MP_MAX_EPOCHS:-3000}"
export ABL7MP_ES_PATIENCE="${ABL7MP_ES_PATIENCE:-50}"
export ABL7MP_NEIGHBORS="${ABL7MP_NEIGHBORS:-5}"
export ABL7MP_NEIGHBOR_WEIGHT="${ABL7MP_NEIGHBOR_WEIGHT:-0.6}"
# Train-cache total energy, formation_energy_per_atom * N, 27136 crystals.
export ABL7MP_ENERGY_MEAN="${ABL7MP_ENERGY_MEAN:--14.954388618469}"
export ABL7MP_ENERGY_STD="${ABL7MP_ENERGY_STD:-16.469409942627}"

mkdir -p "$ABL7MP_ROOT/logs"
echo "=== ablation_7_mp20 ==="
echo "Data     : $ABL7MP_DATA"
echo "Stage 2  : $ABL7MP_STAGE2_DIR"
echo "Stage 3  : $ABL7MP_STAGE3_DIR"
echo "Cloud    : $ABL7MP_CLOUD"
echo "energy mean=$ABL7MP_ENERGY_MEAN  std=$ABL7MP_ENERGY_STD"
echo "neighbors=$ABL7MP_NEIGHBORS  neighbor_weight=$ABL7MP_NEIGHBOR_WEIGHT"
