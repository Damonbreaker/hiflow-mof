#!/usr/bin/env bash
# Ablation 30: dual encoder (JEPA ‖ CLS-decode) — reuse Ab29 ARC pairs
PIPELINE_ROOT="${PIPELINE_ROOT:-${PBS_O_WORKDIR:-$PWD}}"
export PIPELINE_ROOT
cd "$PIPELINE_ROOT"

if [ -f "$PIPELINE_ROOT/pragya/common_env.sh" ]; then
    # shellcheck disable=SC1091
    source "$PIPELINE_ROOT/pragya/common_env.sh"
fi

export ABL30_ROOT="$PIPELINE_ROOT/after_break/ablation_30_dual_enc_jepa"
export ABL29_ROOT="$PIPELINE_ROOT/after_break/ablation_29_arc_moformer_jepa"

export ABL30_PROP="${ABL30_PROP:-co2_wc}"
# v2 tag (direct inverse); override ABL30_TAG to reuse v1 path if needed
export ABL30_TAG="${ABL30_TAG:-ablation_30_${ABL30_PROP}_v2}"
export ABL30_EPOCHS="${ABL30_EPOCHS:-40}"
export ABL30_BATCH="${ABL30_BATCH:-96}"
export ABL30_MAX_LEN="${ABL30_MAX_LEN:-48}"
export ABL30_K="${ABL30_K:-5}"
export ABL30_LR_JEPA="${ABL30_LR_JEPA:-1e-4}"
export ABL30_LR_CLS="${ABL30_LR_CLS:-3e-4}"
export ABL30_LR_BRIDGE="${ABL30_LR_BRIDGE:-2e-4}"
# v2 defaults: direct inverse heavy; light JEPA/bridge (encoders trainable)
export ABL30_W_CE="${ABL30_W_CE:-2.0}"
export ABL30_W_DIRECT="${ABL30_W_DIRECT:-3.0}"
export ABL30_W_INV="${ABL30_W_INV:-0.5}"
export ABL30_W_JEPA="${ABL30_W_JEPA:-0.25}"
export ABL30_CLS_WARMUP="${ABL30_CLS_WARMUP:-3}"
export ABL30_PATIENCE="${ABL30_PATIENCE:-12}"
export ABL30_NUM_WORKERS="${ABL30_NUM_WORKERS:-4}"

# Reuse Ab29 labels/pairs (already on cluster)
export ABL30_PAIRS="${ABL30_PAIRS:-$ABL29_ROOT/labels/jepa_pairs_train_${ABL30_PROP}.csv}"
export ABL30_PAIRS_VAL="${ABL30_PAIRS_VAL:-$ABL29_ROOT/labels/jepa_pairs_val_${ABL30_PROP}.csv}"
export ABL30_TRAIN="${ABL30_TRAIN:-$ABL29_ROOT/labels/mofid_arc_${ABL30_PROP}_train.csv}"
export ABL30_TEST="${ABL30_TEST:-$ABL29_ROOT/labels/mofid_arc_${ABL30_PROP}_test.csv}"

export ABL30_CKPT_DIR="${ABL30_CKPT_DIR:-${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}/singlerun/${ABL30_TAG}}"
export ABL30_CKPT="${ABL30_CKPT:-$ABL30_CKPT_DIR/dual_enc_jepa.pt}"
export ABL30_PRED="${ABL30_PRED:-$ABL30_ROOT/results/pred_mofid_dual_${ABL30_PROP}.csv}"
export ABL30_PRETRAIN="${ABL30_PRETRAIN:-$PIPELINE_ROOT/third_party/MOFormer/ckpt/pretraining/model_transformer_14.pth}"

mkdir -p "$ABL30_ROOT/logs" "$ABL30_ROOT/clouds" "$ABL30_ROOT/results" "$ABL30_CKPT_DIR"
echo "=== ablation_30 dual-enc ($ABL30_PROP) ==="
echo "pairs  : $ABL30_PAIRS"
echo "ckpt   : $ABL30_CKPT"
echo "batch  : $ABL30_BATCH  w_ce=$ABL30_W_CE w_direct=$ABL30_W_DIRECT w_inv=$ABL30_W_INV w_jepa=$ABL30_W_JEPA"
echo "warmup : cls=$ABL30_CLS_WARMUP  tag=$ABL30_TAG"
echo "lr     : jepa=$ABL30_LR_JEPA cls=$ABL30_LR_CLS bridge=$ABL30_LR_BRIDGE"
