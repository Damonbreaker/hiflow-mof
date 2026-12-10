#!/usr/bin/env bash
# Sync staged Ab30 code to Pragya (run on laptop).
set -euo pipefail
LOCAL_ROOT="${LOCAL_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
PRAGYA_HOST="${PRAGYA_HOST:?set PRAGYA_HOST e.g. USER@pragya.iitd.ac.in}"
PRAGYA_ROOT="${PRAGYA_ROOT:-/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline}"
REMOTE="${PRAGYA_HOST}:${PRAGYA_ROOT}"
cd "$LOCAL_ROOT"

ssh "$PRAGYA_HOST" "mkdir -p \
  '$PRAGYA_ROOT/after_break/ablation_30_dual_enc_jepa' \
  '$PRAGYA_ROOT/after_break/ablation_29_arc_moformer_jepa' \
  '$PRAGYA_ROOT/after_break/ablation_31_chunk_cfm'"

# Ab31 inference-side files only (refine --clash-relief + clash_relief.py); training code untouched
rsync -avz --progress \
  after_break/ablation_31_chunk_cfm/refine.py \
  after_break/ablation_31_chunk_cfm/clash_relief.py \
  after_break/ablation_31_chunk_cfm/check_ckpt_prop.py \
  "$REMOTE/after_break/ablation_31_chunk_cfm/"

rsync -avz --progress \
  --exclude '__pycache__/' --exclude 'logs/' --exclude 'clouds/' --exclude 'results/' \
  after_break/ablation_30_dual_enc_jepa/ \
  "$REMOTE/after_break/ablation_30_dual_enc_jepa/"

rsync -avz --progress \
  after_break/ablation_29_arc_moformer_jepa/mof_tokenizer_lite.py \
  after_break/ablation_29_arc_moformer_jepa/moformer_encoder.py \
  "$REMOTE/after_break/ablation_29_arc_moformer_jepa/"

# Shared helpers used by assemble_and_refine
rsync -avz --progress \
  after_break/property_cloud.py \
  after_break/type_align.py \
  "$REMOTE/after_break/"

cat <<EOF

=== synced Ab30 (translator/CFM + assemble→Ab31 bridge) ===
On Pragya:

  cd $PRAGYA_ROOT
  source /etc/profile.d/pbs.sh 2>/dev/null || true
  export PIPELINE_ROOT=\$PWD ABL30_PROP=co2_wc

  # Fix chain (OOF surrogate + de novo PORMake + clash relief + baselines; no generative retraining):
  #   bash after_break/ablation_30_dual_enc_jepa/pragya/run_fix_co2_wc.sh --dry-run
  #   bash after_break/ablation_30_dual_enc_jepa/pragya/run_fix_co2_wc.sh

  # CPU-only upgrades (no retraining):
  #   1) recipe -> co2_wc pre-filter head (~1 min):
  #     bash after_break/ablation_30_dual_enc_jepa/pragya/run_recipe_head.sh --dry-run
  #   2) shuffled-y* control on a finished bridge (--bridge DIR; default = v2 final bridge):
  #     bash after_break/ablation_30_dual_enc_jepa/pragya/run_shuffle_control.sh --dry-run
  #   3) multi-sample de novo: batched + sharded + resumable generation, buildability pre-check before the
  #      12-attempt trim, Ab31 = geometric relaxation of the de novo CIFs (add --gen-jobs 4 for 4x8 CPUs, --gpu if a
  #      GPU node starts; --n-queries 0 = all 5000; --gen-only = generation probe):
  #     bash after_break/ablation_30_dual_enc_jepa/pragya/run_multisample_denovo.sh --n-queries 500 --n-samples 32 \\
  #          --cfg-scale 2.5 --temperature 0.0 --denovo-max-rmsd 0.50 --gen-jobs 4 --dry-run

  #   4) UMA (uma-s-1p2, odac; ablation-7 settings) relaxation of the de novo MOFs of a finished bridge (GPU job;
  #      needs after_break/scripts/relax_eval_gen.py already on Pragya from ablation 7; --cpu if GPU nodes fail):
  #     bash after_break/ablation_30_dual_enc_jepa/pragya/run_uma_relax.sh --bridge DIR --n 100 --also-pre --dry-run

  #   5) reviewer checks on a finished bridge (CPU, minutes): full-ARC recipe novelty, recipe-stage control
  #      (head-ordered vs random buildable novel, eval folds 3,4), refreshed denovo_run_summary:
  #     bash after_break/ablation_30_dual_enc_jepa/pragya/run_reviewer_checks.sh --bridge DIR --dry-run

  # CFM neighbour (done) or pure-noise CFM:
  #   export ABL30_GOAL2=\${HYDRA_JOBS:-\$PWD/hydra}/singlerun/ablation_30_\${ABL30_PROP}_goal2_ar/goal2.pt
  #   bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh cfm_noise

  # After pred CSV exists — assemble ARC recipes → Ab31 --retrieve-by self (ARC co2_wc ckpt ONLY):
  export ABL30_PRED_CSV=\$PWD/after_break/ablation_30_dual_enc_jepa/results/pred_cfm_noise_\${ABL30_PROP}.csv
  export ABL30_ARC_ZIP=/home/chemical/phd/chz258281/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip
  export ABL30_AB31_CKPT=\${HYDRA_JOBS:-\$PWD/hydra}/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt
  export ABL30_LATTICE_MODE=inherit ABL30_DEDUP_RECIPES=1 ABL30_RUN_AB31=1
  # optional smoke: export ABL30_ASSEMBLE_MAX=50
  bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh assemble

  # 3D evaluation (CPU): train ARC co2_wc surrogate once, then score a finished bridge dir
  bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh arc_surrogate
  export ABL30_ASSEMBLE_OUT=\$PWD/after_break/ablation_30_dual_enc_jepa/results/assemble_bridge_\${ABL30_PROP}_final
  export ABL30_EVAL_PROP=\${HYDRA_JOBS:-\$PWD/hydra}/singlerun/ablation_30_\${ABL30_PROP}_staged/arc_co2_wc_surrogate.joblib
  bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh eval_e2e

EOF
