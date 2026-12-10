#!/bin/bash
# Submit the three soft-composition DNG type-bridge ablations (100 epochs each).
set -euo pipefail
cd "$(dirname "$0")/.."
qsub pragya/train_joint_perov_100ep_ablate_comp_soft_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_mix50_soft_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_blend50_dng.pbs
