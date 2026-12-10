#!/usr/bin/env bash
# Ablation 27: SBU-chunk local CrystalFlow (retrieve → chunk refine → stitch).
if [ ! -d "$PIPELINE_ROOT/after_break/ablation_27_chunk_flow" ]; then
    echo "ablation_27_chunk_flow/ missing under PIPELINE_ROOT=$PIPELINE_ROOT"
    exit 1
fi
# Reuse Ab20 data roots / labels when present
if [ -f "$PIPELINE_ROOT/after_break/ablation_20_property_flow/pragya/env.sh" ]; then
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/after_break/ablation_20_property_flow/pragya/env.sh"
else
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/pragya/common_env.sh"
fi

export ABL27_ROOT="$PIPELINE_ROOT/after_break/ablation_27_chunk_flow"
# Default CO2 uptake for LEMO MOFid track; override with ABL27_PROP=h2o_up_mean if needed.
export ABL27_PROP="${ABL27_PROP:-${ABL20_PROP:-co2_up_mean}}"
export ABL27_FD="${ABL27_FD:-${ABL20_FD:-1}}"
SUFFIX=""
[ "$ABL27_FD" = "1" ] && SUFFIX="_fd"
export ABL27_NAME="${ABL27_PROP}${SUFFIX}"
export ABL27_TAG="${ABL27_TAG:-ablation_27_${ABL27_NAME}}"
mkdir -p "$ABL27_ROOT/labels"

# Data: prefer Ab20 property CSVs; fall back to plain ODAC
if [ -z "${ABL27_DATA_ROOT:-}" ]; then
    if [ -n "${ABL20_DATA_ROOT:-}" ] && [ -f "$ABL20_DATA_ROOT/train.csv" ]; then
        export ABL27_DATA_ROOT="$ABL20_DATA_ROOT"
    elif [ -f "$PIPELINE_ROOT/data/odac_nle150_prop_${ABL27_NAME}/train.csv" ]; then
        export ABL27_DATA_ROOT="$PIPELINE_ROOT/data/odac_nle150_prop_${ABL27_NAME}"
    else
        export ABL27_DATA_ROOT="${ABL20_SRC_ROOT:-$PIPELINE_ROOT/baselines/crystalflow/data/odac_nle150}"
    fi
fi
export ABL27_LABELS="${ABL27_LABELS:-${ABL20_LABELS:-$PIPELINE_ROOT/after_break/ablation_20_property_flow/labels/mof_labels_ext.csv}}"

export ABL27_CACHE="$ABL27_ROOT/clouds"
export ABL27_TRAIN_CACHE="${ABL27_TRAIN_CACHE:-$ABL27_CACHE/chunks_train_${ABL27_NAME}.pt}"
export ABL27_VAL_CACHE="${ABL27_VAL_CACHE:-$ABL27_CACHE/chunks_val_${ABL27_NAME}.pt}"
export ABL27_TEST_CACHE="${ABL27_TEST_CACHE:-$ABL27_CACHE/chunks_test_${ABL27_NAME}.pt}"

export ABL27_CKPT_DIR="${ABL27_CKPT_DIR:-$HYDRA_JOBS/singlerun/${ABL27_TAG}}"
export ABL27_CKPT="${ABL27_CKPT:-$ABL27_CKPT_DIR/chunk_flow.pt}"
export ABL27_MOFID_CKPT="${ABL27_MOFID_CKPT:-$ABL27_CKPT_DIR/mofid_inv.pt}"
export ABL27_OUT="${ABL27_OUT:-$ABL27_ROOT/results/refine_${ABL27_NAME}}"
export ABL27_POOL_RECIPE="${ABL27_POOL_RECIPE:-$ABL27_ROOT/labels/mofid_train_${ABL27_NAME}.csv}"

export ABL27_EPOCHS="${ABL27_EPOCHS:-200}"
export ABL27_BATCH="${ABL27_BATCH:-64}"
export ABL27_N_STEPS="${ABL27_N_STEPS:-50}"
export ABL27_NOISE="${ABL27_NOISE:-0.3}"
export ABL27_FREEZE="${ABL27_FREEZE:-0.2}"
export ABL27_N_TOL="${ABL27_N_TOL:-${ABL20_N_TOL:-10}}"
# Use ABL27_RETRIEVE_BY=mofid for LEMO inverse path (submit.sh all_mofid)
export ABL27_RETRIEVE_BY="${ABL27_RETRIEVE_BY:-property}"
export ABL27_CLOUD="${ABL27_CLOUD:-${ABL20_CLOUD:-}}"
export ABL27_LIMIT="${ABL27_LIMIT:-0}"
export ABL27_HIDDEN="${ABL27_HIDDEN:-128}"
export ABL27_LAYERS="${ABL27_LAYERS:-4}"
export ABL27_N_MIN="${ABL27_N_MIN:-1}"
export ABL27_N_MAX="${ABL27_N_MAX:-40}"
export ABL27_MOFID_EPOCHS="${ABL27_MOFID_EPOCHS:-80}"
export ABL27_MOFID_HIDDEN="${ABL27_MOFID_HIDDEN:-256}"

mkdir -p "$ABL27_ROOT/logs" "$ABL27_CACHE" "$ABL27_CKPT_DIR" "$ABL27_OUT" "$ABL27_ROOT/labels"

echo "=== ablation_27 ($ABL27_NAME) ==="
echo "data   : $ABL27_DATA_ROOT"
echo "labels : $ABL27_LABELS"
echo "caches : $ABL27_TRAIN_CACHE"
echo "ckpt   : $ABL27_CKPT"
echo "mofid  : $ABL27_MOFID_CKPT  retrieve_by=$ABL27_RETRIEVE_BY"
echo "out    : $ABL27_OUT"
