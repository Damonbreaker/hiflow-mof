#!/usr/bin/env bash
# Submit A1 continuation to 3000 epochs (early-stop patience 50 on val_loss).
# Run from pipeline root on PRAGYA:
#   cd $HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline
#   bash pragya/submit_mpts52_a1_to_3000.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs
echo "Submitting A1 → 3000 ep (ES patience=50) from $ROOT"
qsub pragya/train_mpts52_cdvae_uma_mean_ce_3000ep.pbs
qstat -u "$USER" 2>/dev/null | grep -E 'mpts52_a1|a1_3k' || qstat -u "$USER" 2>/dev/null | head -20
