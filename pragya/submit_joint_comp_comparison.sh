#!/bin/bash
# Two-way composition-weighting comparison on Perov-5 (100 ep each):
#   1) CoV adaptive loss weighting (original static warm-start)
#   2) Composition → hard types as CrystalFlow DNG type source
set -euo pipefail
cd "$(dirname "$0")/.."
qsub pragya/train_joint_perov_100ep_ablate_cov.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_dng.pbs
echo "Submitted: CoV + composition→DNG (hard). Compare vs joint_perov_100ep."
