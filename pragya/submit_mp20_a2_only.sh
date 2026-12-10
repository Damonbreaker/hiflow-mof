#!/usr/bin/env bash
# Submit A2 (UMA mean + bitwise) on MP-20 for paper CDVAE Table-1 comparison.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "A2 on MP-20 (not mpts_52) — compare later to paper CDVAE RecEval on MP-20."
echo "Requires: data/mp_20/*.csv and UMA embeds mp_20/{train,val,test}_uma_l012.pt"
echo "Submitting ..."
qsub pragya/train_mp20_cdvae_uma_mean_bitwise_1000ep.pbs
echo "Log: pragya/logs/mp20_cdvae_uma_mean_bitwise_1000ep.log"
echo "Hydra run will be under:"
echo "  baselines/updated_Cdvae/outputs/hydra_jobs/singlerun/<date>/mp20-cdvae-uma-mean-bitwise-1000ep"
