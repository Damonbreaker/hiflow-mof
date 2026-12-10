#!/usr/bin/env bash
# Shared setup for after_break sequential ODAC jobs. Source from the pipeline
# root (PBS_O_WORKDIR) after pragya/common_env.sh.
#
# Exports: PROJECT_ROOT, PYTHONPATH, SEQ_CONF_DIR, ODAC_DATA_ROOT,
#          ODAC_EMBED_DIR, JOINT_UMA_EMBED_{TRAIN,VAL,TEST},
#          SEQ_PARTA_RUN_DIR, SEQ_PARTB_RUN_DIR

if [ ! -d "$PIPELINE_ROOT/after_break" ]; then
    echo "after_break/ not found under PIPELINE_ROOT=$PIPELINE_ROOT (qsub from the pipeline root)"
    exit 1
fi

JOINT_PYTHON="${JOINT_PYTHON:?Set JOINT_PYTHON in .env or common_env default}"
if [ ! -x "$JOINT_PYTHON" ]; then
    echo "JOINT_PYTHON is not executable: $JOINT_PYTHON"
    exit 1
fi

export PROJECT_ROOT="$PIPELINE_ROOT"
export PYTHONPATH="$PIPELINE_ROOT:${PYTHONPATH:-}"
export HYDRA_FULL_ERROR=1
unset JOINT_FORCE_NEW_RUN FORCE_NEW_RUN
export SEQ_CONF_DIR="$PIPELINE_ROOT/after_break/conf"

# Structures: data.root_path = $PROJECT_ROOT/data/odac_nle150 ({split}.csv + cached {split}.pt)
export ODAC_DATA_ROOT="$PIPELINE_ROOT/data/odac_nle150"
for split in train val test; do
    test -f "$ODAC_DATA_ROOT/$split.csv" || {
        echo "Missing structures: $ODAC_DATA_ROOT/$split.csv"
        echo "Copy CSVs: SRC=<dir with train/val/test.csv> bash pragya/install_odac_nle150_joint_data.sh"
        exit 1
    }
done

# UMA node embeddings ([N,384] per structure keyed by material_id). Take the
# first root that has all three ODAC splits (common_env may point
# UMA_EMBEDDINGS_ROOT at perov_uma_forward/ when that folder exists).
ODAC_EMBED_DIR=""
for root in "${SEQ_UMA_EMBEDDINGS_ROOT:-}" "${UMA_EMBEDDINGS_ROOT:-}" \
            "$PIPELINE_ROOT/outputs/uma_embeddings" \
            "$PIPELINE_ROOT/perov_uma_forward/outputs/uma_embeddings"; do
    [ -n "$root" ] || continue
    if [ -f "$root/odac_nle150/train_uma_l012.pt" ] \
        && [ -f "$root/odac_nle150/val_uma_l012.pt" ] \
        && [ -f "$root/odac_nle150/test_uma_l012.pt" ]; then
        ODAC_EMBED_DIR="$root/odac_nle150"
        break
    fi
done
if [ -z "$ODAC_EMBED_DIR" ]; then
    echo "No ODAC UMA caches ({train,val,test}_uma_l012.pt) found under:"
    echo "  \$SEQ_UMA_EMBEDDINGS_ROOT, \$UMA_EMBEDDINGS_ROOT, outputs/uma_embeddings, perov_uma_forward/outputs/uma_embeddings"
    exit 1
fi
export ODAC_EMBED_DIR
export JOINT_UMA_EMBED_TRAIN="$ODAC_EMBED_DIR/train_uma_l012.pt"
export JOINT_UMA_EMBED_VAL="$ODAC_EMBED_DIR/val_uma_l012.pt"
export JOINT_UMA_EMBED_TEST="$ODAC_EMBED_DIR/test_uma_l012.pt"

export SEQ_PARTA_RUN_DIR="${SEQ_PARTA_RUN_DIR:-$HYDRA_JOBS/singlerun/odac_nle150-seq-partA-prior}"
# Part B decoder: finetune (last UMA blocks trainable + REPA, l=1 vector
# coord head) | frozen. The old scalar-coord-head finetune run is uma-ft.
export PARTB_UMA="${PARTB_UMA:-finetune}"
case "$PARTB_UMA" in
    finetune) SEQ_PARTB_TAG=uma-ft-l1 ;;
    frozen)   SEQ_PARTB_TAG=uma-dec ;;
    *) echo "PARTB_UMA must be finetune or frozen, got $PARTB_UMA"; exit 1 ;;
esac
export SEQ_PARTB_TAG
export SEQ_PARTB_RUN_DIR="${SEQ_PARTB_RUN_DIR:-$HYDRA_JOBS/singlerun/odac_nle150-seq-partB-$SEQ_PARTB_TAG}"

echo "Structures (CSV)   : $ODAC_DATA_ROOT"
echo "UMA embeddings     : $ODAC_EMBED_DIR"
echo "Part A run dir     : $SEQ_PARTA_RUN_DIR"
echo "Part B run dir     : $SEQ_PARTB_RUN_DIR"

"$JOINT_PYTHON" -u after_break/scripts/check_odac_inputs.py \
    --data-root "$ODAC_DATA_ROOT" --embed-root "$ODAC_EMBED_DIR" \
    --n-min 1 --n-max 150 || exit 1
