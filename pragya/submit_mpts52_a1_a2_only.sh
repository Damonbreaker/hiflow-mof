#!/usr/bin/env bash
# Resume A1 + A2 from existing v6 checkpoints (do not start fresh).
# A1: epoch≈702  A2: epoch≈946
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A1 resume (v6 @ ~ep702) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_ce_1000ep.pbs

echo "Submitting A2 resume (v6 @ ~ep946) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_bitwise_1000ep.pbs

echo "Done. Expect log lines: 'found checkpoint: .../epoch=...ckpt' and RESUME v6 banner."
