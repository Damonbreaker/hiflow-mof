#!/usr/bin/env bash
# Resubmit A1 + A2 + A3-soft. Leave running A3-blend50 alone.
# Usage (from pipeline root on PRAGYA, after syncing GemNet + joint fixes):
#   bash pragya/submit_mpts52_a1_a2_a3soft.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A1 (CDVAE mean + CE, v5 GemNet OTF/symmetrize fix) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_ce_1000ep.pbs

echo "Submitting A2 (CDVAE mean + bitwise, v5 GemNet OTF/symmetrize fix) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_bitwise_1000ep.pbs

echo "Submitting A3-soft (v4 tempered soft type + skip nonfinite) ..."
qsub pragya/train_mpts52_joint_mean_soft_1000ep.pbs

echo "Done. Leave A3-blend50 alone if still running."
echo "Watch: pragya/logs/mpts52_{cdvae_uma_mean_ce,cdvae_uma_mean_bitwise,joint_mean_soft,joint_mean_blend50}_1000ep.log"
