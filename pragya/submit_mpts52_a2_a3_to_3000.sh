#!/usr/bin/env bash
# Submit A2 + A3-soft + A3-blend50 continuations to 3000 ep (ES patience=50).
# Leaves A1-3000 alone if already running.
# Run from pipeline root on PRAGYA:
#   cd $HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline
#   bash pragya/submit_mpts52_a2_a3_to_3000.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A2 → 3000 ep (ES patience=50) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_bitwise_3000ep.pbs

echo "Submitting A3-soft → 3000 ep (ES patience=50) ..."
qsub pragya/train_mpts52_joint_mean_soft_3000ep.pbs

echo "Submitting A3-blend50 → 3000 ep (ES patience=50) ..."
qsub pragya/train_mpts52_joint_mean_blend50_3000ep.pbs

echo "Done. A1-3000 (if running) left alone."
qstat -u "$USER" 2>/dev/null | grep -iE 'mpts52|a1|a2|a3|blend|soft' || qstat -u "$USER" 2>/dev/null | head -20
