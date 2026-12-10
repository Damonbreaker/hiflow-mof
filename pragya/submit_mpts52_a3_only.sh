#!/usr/bin/env bash
# Resubmit A3-soft v5 + A3-blend50 v4 only. Leave A1/A2 alone.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p pragya/logs
echo "Submitting A3-soft v5 ..."
qsub pragya/train_mpts52_joint_mean_soft_1000ep.pbs
echo "Submitting A3-blend50 v4 ..."
qsub pragya/train_mpts52_joint_mean_blend50_1000ep.pbs
echo "Done. qstat -u \$USER"
