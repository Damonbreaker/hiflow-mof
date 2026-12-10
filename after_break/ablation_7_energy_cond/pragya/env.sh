#!/usr/bin/env bash
# Ablation 7. Source from the pipeline root after pragya/common_env.sh.
# Stage 2 is a new composition/lattice run conditioned on total energy.
# Stage 3 is a new flow. Neither writes into ablation 1 or ablation 6 dirs.

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_7_energy_cond" ]; then
    echo "ablation_7_energy_cond/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL7_ROOT="$PIPELINE_ROOT/after_break/ablation_7_energy_cond"
export ABL7_TAG="${ABL7_TAG:-ablation_7_energy_cond}"
export ABL7_CLOUD="${ABL7_CLOUD:-$ABL7_ROOT/property_cloud_train.pt}"
export ABL7_STAGE1_DIR="${ABL7_STAGE1_DIR:-$HYDRA_JOBS/singlerun/ablation_1_study/stage1_n}"
export ABL7_STAGE2_DIR="${ABL7_STAGE2_DIR:-$HYDRA_JOBS/singlerun/${ABL7_TAG}/stage2_energy}"
export ABL7_STAGE3_DIR="${ABL7_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL7_TAG}/stage3_flow}"
export ABL7_MAX_EPOCHS="${ABL7_MAX_EPOCHS:-3000}"
export ABL7_ES_PATIENCE="${ABL7_ES_PATIENCE:-50}"
export ABL7_NEIGHBORS="${ABL7_NEIGHBORS:-5}"
export ABL7_NEIGHBOR_WEIGHT="${ABL7_NEIGHBOR_WEIGHT:-0.6}"

mkdir -p "$ABL7_ROOT/logs"
echo "=== ablation_7_energy_cond ==="
echo "Stage 1 warm-start       : $ABL7_STAGE1_DIR"
echo "Stage 2 energy condition : $ABL7_STAGE2_DIR"
echo "Stage 3 flow             : $ABL7_STAGE3_DIR"
echo "Property cloud           : $ABL7_CLOUD"
echo "neighbors=$ABL7_NEIGHBORS  neighbor_weight=$ABL7_NEIGHBOR_WEIGHT"
echo "max_epochs=$ABL7_MAX_EPOCHS  early_stopping_patience=$ABL7_ES_PATIENCE"

abl7_best_ckpt() {
    local d="$1"
    "$JOINT_PYTHON" - <<PY
from pathlib import Path
d = Path("$d")
ckpts = sorted(d.glob("epoch=*.ckpt"), key=lambda p: p.stat().st_mtime)
if not ckpts:
    raise SystemExit(f"no epoch=*.ckpt in {d}")
print(ckpts[-1])
PY
}
