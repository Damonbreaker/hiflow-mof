#!/usr/bin/env bash
# Ablation 8. N>150 ODAC, MOFs disjoint from the N<=150 run.
# Same model as ablation 7 (energy Gaussian on z, property-cloud start, N copied).
# Does not source seq_env.sh, so it does not point at the N<=150 caches.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_8_gt150" ]; then
    echo "ablation_8_gt150/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

# seq_env.sh does this for ablation 7. Without it, the conda copy of
# aligned_pipeline is found first and has no callbacks module.
export PROJECT_ROOT="$PIPELINE_ROOT"
export PYTHONPATH="$PIPELINE_ROOT:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1

export ABL8_ROOT="$PIPELINE_ROOT/after_break/ablation_8_gt150"
export ABL8_TAG="${ABL8_TAG:-ablation_8_gt150}"
export ABL8_INDEX="$ABL8_ROOT/frame_index"
export ABL8_DATA="${ABL8_DATA:-$PIPELINE_ROOT/data/odac_gt150}"
export ABL8_EMBED="${ABL8_EMBED:-$PIPELINE_ROOT/outputs/uma_embeddings/odac_gt150}"
export ABL8_CLOUD="${ABL8_CLOUD:-$ABL8_ROOT/property_cloud_train.pt}"
export ABL8_STAGE2_DIR="${ABL8_STAGE2_DIR:-$HYDRA_JOBS/singlerun/${ABL8_TAG}/stage2_energy}"
export ABL8_STAGE3_DIR="${ABL8_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL8_TAG}/stage3_flow}"
export ABL8_XYZ_ROOT="${ABL8_XYZ_ROOT:-$HOME/~scratch/Jatin/Proj1/odac25_uma/data}"
export ABL8_UMA_PERFILE="${ABL8_UMA_PERFILE:-$HOME/~scratch/Jatin/Proj1/odac25_uma/data/uma_nodes_l012}"
export ABL8_MAX_EPOCHS="${ABL8_MAX_EPOCHS:-3000}"
export ABL8_ES_PATIENCE="${ABL8_ES_PATIENCE:-50}"
export ABL8_NEIGHBORS="${ABL8_NEIGHBORS:-5}"
export ABL8_NEIGHBOR_WEIGHT="${ABL8_NEIGHBOR_WEIGHT:-0.6}"

export JOINT_UMA_EMBED_TRAIN="$ABL8_EMBED/train_uma_l012.pt"
export JOINT_UMA_EMBED_VAL="$ABL8_EMBED/val_uma_l012.pt"
export JOINT_UMA_EMBED_TEST="$ABL8_EMBED/test_uma_l012.pt"

mkdir -p "$ABL8_ROOT/logs" "$ABL8_DATA" "$ABL8_EMBED"
echo "=== ablation_8_gt150 ==="
echo "PYTHONPATH   : $PYTHONPATH"
echo "Frame index : $ABL8_INDEX"
echo "CSVs        : $ABL8_DATA"
echo "UMA pack    : $ABL8_EMBED"
echo "Stage 2     : $ABL8_STAGE2_DIR"
echo "Stage 3     : $ABL8_STAGE3_DIR"
echo "XYZ root    : $ABL8_XYZ_ROOT"
echo "Per-file UMA: $ABL8_UMA_PERFILE"

abl8_energy_stat() {
    "$JOINT_PYTHON" - "$ABL8_INDEX/meta.json" "$1" << 'PY'
import json, sys
meta = json.load(open(sys.argv[1]))
print(meta[sys.argv[2]])
PY
}
