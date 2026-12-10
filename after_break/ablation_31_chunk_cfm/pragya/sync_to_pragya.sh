#!/usr/bin/env bash
# Sync Ablation 31 (+ Ab27 deps/caches) to Pragya — run on LAPTOP.
#
#   export PRAGYA_HOST=chz258281@pragya.iitd.ac.in
#   export PRAGYA_ROOT=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
#   bash after_break/ablation_31_chunk_cfm/pragya/sync_to_pragya.sh
#
# Optional:
#   SYNC_DATA=1     also rsync property CSVs (if missing on cluster)
#   SYNC_CACHES=1   also rsync Ab27 chunk .pt caches (default 1)

set -euo pipefail

LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PRAGYA_HOST="${PRAGYA_HOST:?set PRAGYA_HOST e.g. USER@pragya.iitd.ac.in}"
PRAGYA_ROOT="${PRAGYA_ROOT:-/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline}"
REMOTE="${PRAGYA_HOST}:${PRAGYA_ROOT}"
SYNC_CACHES="${SYNC_CACHES:-1}"
SYNC_DATA="${SYNC_DATA:-0}"
PROP="${ABL31_PROP:-co2_up_mean}"
NAME="${PROP}_fd"

cd "$LOCAL_ROOT"
echo "LOCAL  : $LOCAL_ROOT"
echo "REMOTE : $REMOTE"

ssh "$PRAGYA_HOST" "mkdir -p \
  '$PRAGYA_ROOT/after_break/ablation_31_chunk_cfm' \
  '$PRAGYA_ROOT/after_break/ablation_27_chunk_flow/clouds' \
  '$PRAGYA_ROOT/after_break/ablation_20_property_flow/labels' \
  '$PRAGYA_ROOT/aligned_pipeline' \
  '$PRAGYA_ROOT/pragya'"

# 1) Ab31 code
rsync -avz --progress \
  --exclude '__pycache__/' \
  --exclude 'logs/' \
  --exclude 'results/' \
  after_break/ablation_31_chunk_cfm/ \
  "$REMOTE/after_break/ablation_31_chunk_cfm/"

# 2) Ab27 code (chunks.py, dataset, refine helpers, sbu path)
rsync -avz --progress \
  --exclude '__pycache__/' \
  --exclude 'logs/' \
  --exclude 'results/' \
  --exclude 'clouds/*.pt' \
  after_break/ablation_27_chunk_flow/ \
  "$REMOTE/after_break/ablation_27_chunk_flow/"

# 2b) Shared after_break helpers required by refine (property_cloud, etc.)
rsync -avz --progress \
  after_break/property_cloud.py \
  after_break/type_align.py \
  after_break/__init__.py \
  "$REMOTE/after_break/"

# 2c) aligned_pipeline (property_cloud / PropertyCloud lattice helpers)
# Minimal set — full package optional; recipe_distance no longer needs this at import.
rsync -avz --progress \
  --exclude '__pycache__/' \
  aligned_pipeline/__init__.py \
  aligned_pipeline/lattice_bridge.py \
  "$REMOTE/aligned_pipeline/"

# 3) Shared PBS env
rsync -avz --progress pragya/common_env.sh "$REMOTE/pragya/"

# 4) Chunk caches (skip rebuild on cluster if present locally)
if [ "$SYNC_CACHES" = "1" ]; then
  shopt -s nullglob
  CACHES=(
    after_break/ablation_27_chunk_flow/clouds/chunks_train_${NAME}.pt
    after_break/ablation_27_chunk_flow/clouds/chunks_val_${NAME}.pt
    after_break/ablation_27_chunk_flow/clouds/chunks_test_${NAME}.pt
  )
  EXIST=()
  for f in "${CACHES[@]}"; do [ -f "$f" ] && EXIST+=("$f"); done
  if [ "${#EXIST[@]}" -gt 0 ]; then
    rsync -avz --progress "${EXIST[@]}" \
      "$REMOTE/after_break/ablation_27_chunk_flow/clouds/"
  else
    echo "WARN: no local chunks_*_${NAME}.pt — build on Pragya via Ab27 build_cache"
  fi
fi

# 5) Optional property data + labels
if [ "$SYNC_DATA" = "1" ]; then
  DATA_DIR="data/odac_nle150_prop_${NAME}"
  if [ -d "$DATA_DIR" ]; then
    rsync -avz --progress \
      --include '*/' --include '*.csv' --exclude '*' \
      "$DATA_DIR/" "$REMOTE/$DATA_DIR/"
  fi
  LAB="after_break/ablation_20_property_flow/labels/mof_labels_ext.csv"
  if [ -f "$LAB" ]; then
    rsync -avz --progress "$LAB" \
      "$REMOTE/after_break/ablation_20_property_flow/labels/"
  fi
fi

cat <<EOF

=== Ab31 sync done ===
On Pragya:

  cd $PRAGYA_ROOT
  source /etc/profile.d/pbs.sh 2>/dev/null || true
  export PIPELINE_ROOT=$PRAGYA_ROOT
  export ABL31_PROP=$PROP
  export ABL31_BATCH=256
  export ABL31_AMP=1
  export ABL31_NUM_WORKERS=4
  export ABL31_COND_DIM=1
  export ABL31_TRAIN_START=neighbour

  # If chunk caches missing on cluster:
  #   bash after_break/ablation_27_chunk_flow/pragya/submit.sh build_cache

  # Drop stale refine jobs that crashed on missing imports, then:
  #   qdel <old_ab31_ids>
  export ABL31_CHUNK_CKPT=\$PWD/after_break/ablation_31_chunk_cfm/clouds/chunk_cfm_${NAME}.pt
  export ABL31_LATTICE_CKPT=\$PWD/after_break/ablation_31_chunk_cfm/clouds/lattice_head_${NAME}.pt
  # fallback to hydra ckpts if clouds/ empty:
  #   export ABL31_CHUNK_CKPT=\$PWD/hydra/singlerun/ablation_31_${NAME}/chunk_cfm.pt
  #   export ABL31_LATTICE_CKPT=\$PWD/hydra/singlerun/ablation_31_${NAME}/lattice_head.pt
  \$JOINT_PYTHON -c "from after_break.property_cloud import recipe_distance; print('OK')"
  FORCE=1 bash after_break/ablation_31_chunk_cfm/pragya/submit.sh refine_both

EOF
