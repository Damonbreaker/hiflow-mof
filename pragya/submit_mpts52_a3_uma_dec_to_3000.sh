#!/usr/bin/env bash
# Submit A3-soft-UMA-dec + A3-blend50-UMA-dec on MPTS-52 (3000 ep, ES50).
# Run from pipeline root on PRAGYA:
#   cd $HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline
#   bash pragya/submit_mpts52_a3_uma_dec_to_3000.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A3-soft-UMA-dec → 3000 ep ..."
qsub pragya/train_mpts52_joint_mean_soft_uma_dec_3000ep.pbs

echo "Submitting A3-blend50-UMA-dec → 3000 ep ..."
qsub pragya/train_mpts52_joint_mean_blend50_uma_dec_3000ep.pbs

echo "Done."
qstat -u "$USER" 2>/dev/null | grep -iE 'a3s_uma|a3b_uma|uma_dec|mpts52' || qstat -u "$USER" 2>/dev/null | head -20
