#!/usr/bin/env bash
# Sync Ablation 30 code to Pragya (Ab29 labels/MOFormer already there).
set -euo pipefail
LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PRAGYA_HOST="${PRAGYA_HOST:?set PRAGYA_HOST}"
PRAGYA_ROOT="${PRAGYA_ROOT:-/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline}"
REMOTE="${PRAGYA_HOST}:${PRAGYA_ROOT}"
cd "$LOCAL_ROOT"

ssh "$PRAGYA_HOST" "mkdir -p '$PRAGYA_ROOT/after_break/ablation_30_dual_enc_jepa'"

rsync -avz --progress \
  --exclude '__pycache__/' --exclude 'logs/' --exclude 'clouds/' \
  after_break/ablation_30_dual_enc_jepa/ \
  "$REMOTE/after_break/ablation_30_dual_enc_jepa/"

# Ab30 imports Ab29 tokenizer/encoder — ensure Ab29 package is present
rsync -avz --progress \
  after_break/ablation_29_arc_moformer_jepa/mof_tokenizer_lite.py \
  after_break/ablation_29_arc_moformer_jepa/moformer_encoder.py \
  "$REMOTE/after_break/ablation_29_arc_moformer_jepa/"

cat <<EOF

=== synced Ab30 ===
On Pragya:

  cd $PRAGYA_ROOT
  source /etc/profile.d/pbs.sh 2>/dev/null || true
  export PIPELINE_ROOT=\$PWD
  export ABL30_BATCH=96 ABL30_EPOCHS=40 ABL30_W_CE=3.0 ABL30_W_INV=2.0
  FORCE=1 bash after_break/ablation_30_dual_enc_jepa/pragya/submit.sh train_gen

EOF
