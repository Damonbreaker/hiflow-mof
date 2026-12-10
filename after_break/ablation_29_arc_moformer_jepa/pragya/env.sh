#!/usr/bin/env bash
# Ablation 29: ARC-MOF + MOFormer encoder + JEPA → MOFid (offline Pragya)
set -euo pipefail

PIPELINE_ROOT="${PIPELINE_ROOT:-${PBS_O_WORKDIR:-$PWD}}"
export PIPELINE_ROOT
cd "$PIPELINE_ROOT"

if [ ! -d "$PIPELINE_ROOT/after_break/ablation_29_arc_moformer_jepa" ]; then
    echo "ablation_29_arc_moformer_jepa missing under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi
if [ -f "$PIPELINE_ROOT/pragya/common_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/pragya/common_env.sh"
fi

export ABL29_ROOT="$PIPELINE_ROOT/after_break/ablation_29_arc_moformer_jepa"

# ARC data: prefer explicit env, then data/arc_mof, then data_arc symlink
if [ -z "${ABL29_ARC_ROOT:-}" ] || [ ! -f "${ABL29_ARC_ROOT}/overall_process.csv" ]; then
    if [ -f "$PIPELINE_ROOT/data/arc_mof/overall_process.csv" ]; then
        export ABL29_ARC_ROOT="$PIPELINE_ROOT/data/arc_mof"
    elif [ -f "$ABL29_ROOT/data_arc/overall_process.csv" ]; then
        export ABL29_ARC_ROOT="$ABL29_ROOT/data_arc"
    else
        export ABL29_ARC_ROOT="${ARC_MOF_ROOT:-$PIPELINE_ROOT/data/arc_mof}"
    fi
fi

export ABL29_PROP="${ABL29_PROP:-co2_wc}"
export ABL29_PROCESS="${ABL29_PROCESS:-post-combustion-vsa}"
export ABL29_PROP_COL="${ABL29_PROP_COL:-mmol/g_working_capacity}"
export ABL29_TAG="${ABL29_TAG:-ablation_29_${ABL29_PROP}}"
export ABL29_MAX_ROWS="${ABL29_MAX_ROWS:-50000}"
export ABL29_K="${ABL29_K:-5}"
export ABL29_EPOCHS="${ABL29_EPOCHS:-40}"
export ABL29_BATCH="${ABL29_BATCH:-128}"
export ABL29_MAX_LEN="${ABL29_MAX_LEN:-48}"
export ABL29_LR="${ABL29_LR:-2e-4}"
export ABL29_PATIENCE="${ABL29_PATIENCE:-10}"
export ABL29_NUM_WORKERS="${ABL29_NUM_WORKERS:-4}"
export ABL29_SKIP_PREP_IF_READY="${ABL29_SKIP_PREP_IF_READY:-1}"

export ABL29_LABELS="$ABL29_ROOT/labels"
export ABL29_TABLE="${ABL29_TABLE:-$ABL29_LABELS/mofid_arc_${ABL29_PROP}.csv}"
export ABL29_TRAIN="${ABL29_TRAIN:-$ABL29_LABELS/mofid_arc_${ABL29_PROP}_train.csv}"
export ABL29_VAL="${ABL29_VAL:-$ABL29_LABELS/mofid_arc_${ABL29_PROP}_val.csv}"
export ABL29_TEST="${ABL29_TEST:-$ABL29_LABELS/mofid_arc_${ABL29_PROP}_test.csv}"
export ABL29_PAIRS="${ABL29_PAIRS:-$ABL29_LABELS/jepa_pairs_train_${ABL29_PROP}.csv}"
export ABL29_PAIRS_VAL="${ABL29_PAIRS_VAL:-$ABL29_LABELS/jepa_pairs_val_${ABL29_PROP}.csv}"

export ABL29_CKPT_DIR="${ABL29_CKPT_DIR:-${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}/singlerun/${ABL29_TAG}}"
export ABL29_CKPT="${ABL29_CKPT:-$ABL29_CKPT_DIR/moformer_jepa.pt}"
export ABL29_PRED="${ABL29_PRED:-$ABL29_ROOT/results/pred_mofid_${ABL29_PROP}.csv}"
export ABL29_PRETRAIN="${ABL29_PRETRAIN:-$PIPELINE_ROOT/third_party/MOFormer/ckpt/pretraining/model_transformer_14.pth}"

mkdir -p "$ABL29_ROOT/logs" "$ABL29_LABELS" "$ABL29_ROOT/clouds" "$ABL29_ROOT/results" "$ABL29_CKPT_DIR"

echo "=== ablation_29 ($ABL29_PROP) ==="
echo "PIPELINE_ROOT=$PIPELINE_ROOT"
echo "arc     : $ABL29_ARC_ROOT"
echo "table   : $ABL29_TABLE  max_rows=$ABL29_MAX_ROWS"
echo "pairs   : $ABL29_PAIRS"
echo "valpair : $ABL29_PAIRS_VAL"
echo "ckpt    : $ABL29_CKPT"
echo "pretrain: $ABL29_PRETRAIN"
echo "epochs  : $ABL29_EPOCHS batch=$ABL29_BATCH"
