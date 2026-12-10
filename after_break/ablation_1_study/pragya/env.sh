#!/usr/bin/env bash
# Ablation-1 study env. Source from the pipeline root after pragya/common_env.sh.
#
# Exports stage run dirs under HYDRA_JOBS/singlerun/ablation_1_study/ and
# ABL1_CONF for Hydra searchpath (model=ab1_stage1_n / ab1_stage2_props).

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_1_study" ]; then
    echo "ablation_1_study/ not found under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi

# Reuse ODAC data / UMA embedding checks from the main sequential env.
source "$PIPELINE_ROOT/after_break/pragya/seq_env.sh"

export ABL1_ROOT="$PIPELINE_ROOT/after_break/ablation_1_study"
export ABL1_CONF="$ABL1_ROOT/conf"
export ABL1_TAG="${ABL1_TAG:-ablation_1_study}"

export ABL1_STAGE1_DIR="${ABL1_STAGE1_DIR:-$HYDRA_JOBS/singlerun/${ABL1_TAG}/stage1_n}"
export ABL1_STAGE1_HIER_DIR="${ABL1_STAGE1_HIER_DIR:-$HYDRA_JOBS/singlerun/${ABL1_TAG}/stage1_n_hier}"
export ABL1_STAGE2_DIR="${ABL1_STAGE2_DIR:-$HYDRA_JOBS/singlerun/${ABL1_TAG}/stage2_props}"
export ABL1_STAGE2_HIER_DIR="${ABL1_STAGE2_HIER_DIR:-$HYDRA_JOBS/singlerun/${ABL1_TAG}/stage2_props_hier}"
export ABL1_STAGE3_DIR="${ABL1_STAGE3_DIR:-$HYDRA_JOBS/singlerun/${ABL1_TAG}/stage3_flow_uma-ft-l1}"
export ABL1_STAGE3_HIER_DIR="${ABL1_STAGE3_HIER_DIR:-$HYDRA_JOBS/singlerun/${ABL1_TAG}/stage3_flow_hier_uma-ft-l1}"

# flat (default) | hier — which Stage-1 branch Stage 2/3/gen follow.
export ABL1_N_MODE="${ABL1_N_MODE:-flat}"
case "$ABL1_N_MODE" in
    flat)
        export SEQ_PARTA_RUN_DIR="$ABL1_STAGE2_DIR"
        export SEQ_PARTB_RUN_DIR="$ABL1_STAGE3_DIR"
        ;;
    hier)
        export SEQ_PARTA_RUN_DIR="$ABL1_STAGE2_HIER_DIR"
        export SEQ_PARTB_RUN_DIR="$ABL1_STAGE3_HIER_DIR"
        ;;
    *)
        echo "ABL1_N_MODE must be flat|hier, got $ABL1_N_MODE"
        exit 1
        ;;
esac

# Max epochs / early-stopping (override per-job if needed).
export ABL1_MAX_EPOCHS="${ABL1_MAX_EPOCHS:-3000}"
export ABL1_ES_PATIENCE="${ABL1_ES_PATIENCE:-50}"

mkdir -p "$ABL1_ROOT/logs"

echo "=== ablation_1_study ==="
echo "ABL1_N_MODE         : $ABL1_N_MODE"
echo "Stage 1 (N | z)     : $ABL1_STAGE1_DIR"
echo "Stage 1 hier (N)    : $ABL1_STAGE1_HIER_DIR"
echo "Stage 2 (comp+lat)  : $ABL1_STAGE2_DIR"
echo "Stage 2 hier        : $ABL1_STAGE2_HIER_DIR"
echo "Stage 3 (Part B)    : $ABL1_STAGE3_DIR"
echo "Stage 3 hier        : $ABL1_STAGE3_HIER_DIR"
echo "Active prior/flow   : $SEQ_PARTA_RUN_DIR  |  $SEQ_PARTB_RUN_DIR"
echo "max_epochs=$ABL1_MAX_EPOCHS  early_stopping_patience=$ABL1_ES_PATIENCE"

# Latest epoch=*.ckpt in a run dir (best ModelCheckpoint is also epoch=* here).
abl1_best_ckpt() {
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
