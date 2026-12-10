#!/usr/bin/env bash
# Sync Ablation 29 + MOFormer + ARC label CSVs to Pragya (run on LAPTOP).
#
#   export PRAGYA_HOST=chz258281@pragya.iitd.ac.in   # or your login host
#   export PRAGYA_ROOT=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
#   export ARC_LOCAL=/media/user/New/Jatin/phd/obj1
#   bash after_break/ablation_29_arc_moformer_jepa/pragya/sync_to_pragya.sh
#
# Optional: SYNC_ARC_ZIP=1 to also copy ARCMOF_20230516.zip (~867MB; not needed for MOFid stage)

set -euo pipefail

LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PRAGYA_HOST="${PRAGYA_HOST:?set PRAGYA_HOST e.g. USER@pragya.iitd.ac.in}"
PRAGYA_ROOT="${PRAGYA_ROOT:-/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline}"
ARC_LOCAL="${ARC_LOCAL:-/media/user/New/Jatin/phd/obj1}"
REMOTE="${PRAGYA_HOST}:${PRAGYA_ROOT}"
SYNC_ARC_ZIP="${SYNC_ARC_ZIP:-0}"
SYNC_LOCAL_LABELS="${SYNC_LOCAL_LABELS:-1}"

cd "$LOCAL_ROOT"
echo "LOCAL  : $LOCAL_ROOT"
echo "REMOTE : $REMOTE"
echo "ARC    : $ARC_LOCAL"

ssh "$PRAGYA_HOST" "mkdir -p \
  '$PRAGYA_ROOT/after_break/ablation_29_arc_moformer_jepa' \
  '$PRAGYA_ROOT/after_break/ablation_27_chunk_flow' \
  '$PRAGYA_ROOT/third_party/MOFormer' \
  '$PRAGYA_ROOT/data/arc_mof' \
  '$PRAGYA_ROOT/pragya'"

# 1) Ablation 29 code (no huge smoke ckpts / local data symlink clutter)
rsync -avz --progress \
  --exclude '__pycache__/' \
  --exclude 'logs/' \
  --exclude 'clouds/smoke/' \
  --exclude 'data_arc' \
  after_break/ablation_29_arc_moformer_jepa/ \
  "$REMOTE/after_break/ablation_29_arc_moformer_jepa/"

# Vocab / recipe helpers from Ab27
rsync -avz --progress \
  after_break/ablation_27_chunk_flow/mofid_model.py \
  "$REMOTE/after_break/ablation_27_chunk_flow/"

# Shared pragya env
rsync -avz --progress \
  pragya/common_env.sh \
  "$REMOTE/pragya/"

# 2) Vendored MOFormer + pretrained weights
rsync -avz --progress \
  --exclude '__pycache__/' \
  --exclude '.git/' \
  third_party/MOFormer/ \
  "$REMOTE/third_party/MOFormer/"

# 3) ARC CSVs needed for prep (labels). Zip optional for later CIF refine.
rsync -avz --progress \
  "$ARC_LOCAL/overall_process.csv" \
  "$ARC_LOCAL/all_topology_lists.csv" \
  "$ARC_LOCAL/geometric_properties.csv" \
  "$REMOTE/data/arc_mof/"

if [ "$SYNC_ARC_ZIP" = "1" ]; then
  rsync -avz --progress \
    "$ARC_LOCAL/ARCMOF_20230516.zip" \
    "$REMOTE/data/arc_mof/"
fi

# 4) Optional: reuse local 50k tables/pairs so Pragya can skip heavy rebuild
if [ "$SYNC_LOCAL_LABELS" = "1" ]; then
  mkdir -p after_break/ablation_29_arc_moformer_jepa/labels
  shopt -s nullglob
  LABEL_FILES=(
    after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc.csv
    after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_train.csv
    after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_val.csv
    after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_test.csv
    after_break/ablation_29_arc_moformer_jepa/labels/jepa_pairs_train_co2_wc.csv
    after_break/ablation_29_arc_moformer_jepa/labels/jepa_pairs_val_co2_wc.csv
  )
  EXISTING=()
  for f in "${LABEL_FILES[@]}"; do
    [ -f "$f" ] && EXISTING+=("$f")
  done
  if [ "${#EXISTING[@]}" -gt 0 ]; then
    rsync -avz --progress "${EXISTING[@]}" \
      "$REMOTE/after_break/ablation_29_arc_moformer_jepa/labels/"
  else
    echo "no local co2_wc label/pair CSVs to sync (prep will build on cluster)"
  fi
fi

cat <<EOF

=== sync done ===
On Pragya login node:

  cd $PRAGYA_ROOT
  source /etc/profile.d/pbs.sh 2>/dev/null || true

  export PIPELINE_ROOT=$PRAGYA_ROOT
  export ABL29_ARC_ROOT=\$PIPELINE_ROOT/data/arc_mof
  export ABL29_MAX_ROWS=50000
  export ABL29_EPOCHS=40
  export ABL29_BATCH=32

  # If labels+pairs already synced from laptop:
  bash after_break/ablation_29_arc_moformer_jepa/pragya/submit.sh train_gen
  # Or full rebuild on cluster:
  # bash after_break/ablation_29_arc_moformer_jepa/pragya/submit.sh all

EOF
