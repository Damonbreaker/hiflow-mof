#!/usr/bin/env bash
# Submit MPTS-52 mean-pool ablations (full 1000-ep, v2 = NaN/Voronoi fixes):
#   A1 CE, A2 bitwise, A3-soft, A3-blend50
#
# IMPORTANT: sync this repo to PRAGYA before qsub, then:
#   bash pragya/submit_mpts52_mean_ablations.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs

echo "Submitting A1 (CDVAE mean + CE, graph_method=none) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_ce_1000ep.pbs

echo "Submitting A2 (CDVAE mean + bitwise, graph_method=none) ..."
qsub pragya/train_mpts52_cdvae_uma_mean_bitwise_1000ep.pbs

echo "Submitting A3-soft (stable soft-type costs, force new run) ..."
qsub pragya/train_mpts52_joint_mean_soft_1000ep.pbs

echo "Submitting A3-blend50 (50/50 soft/random type, force new run) ..."
qsub pragya/train_mpts52_joint_mean_blend50_1000ep.pbs

echo "Done. Watch pragya/logs/mpts52_*_1000ep.log"
echo "Expect expnames *-v2 and JOINT_FORCE_NEW_RUN=1 on A3 jobs."
