#!/usr/bin/env bash
# Submit A3-soft-UMA-dec + A3-blend50-UMA-dec on FairChem ODAC N<=150.
# Capped pilot: max 100 ep, ES patience 25 (resumes same RUN_DIR / last.ckpt).
#
# From pipeline root on PRAGYA:
#   cd $HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline
#   bash pragya/install_odac_nle150_joint_data.sh   # CSVs once
#   # ensure embeds: outputs/uma_embeddings/odac_nle150/{train,val,test}_uma_l012.pt
#   bash pragya/submit_odac_nle150_a3_uma_dec_to_3000.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A3-soft-UMA-dec ODAC N<=150 → 100 ep (ES25) ..."
qsub pragya/train_odac_nle150_joint_mean_soft_uma_dec_3000ep.pbs

echo "Submitting A3-blend50-UMA-dec ODAC N<=150 → 100 ep (ES25) ..."
qsub pragya/train_odac_nle150_joint_mean_blend50_uma_dec_3000ep.pbs

echo "Done."
qstat -u "$USER" 2>/dev/null | grep -iE 'odac_a3|uma_dec|odac_nle' || qstat -u "$USER" 2>/dev/null | head -20
