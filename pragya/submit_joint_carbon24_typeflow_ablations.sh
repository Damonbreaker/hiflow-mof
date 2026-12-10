#!/bin/bash
# Submit the four Carbon-24 DNG type-flow ablations (300 epochs each).
# Requires: data/carbon_24/{train,val,test}.csv and UMA caches under
#   $UMA_EMBEDDINGS_ROOT/carbon_24/{train,val,test}_uma_l012.pt
set -euo pipefail
cd "$(dirname "$0")/.."
qsub pragya/train_joint_carbon24_300ep_ablate_comp_mix50_dng.pbs
qsub pragya/train_joint_carbon24_300ep_ablate_comp_dng_type_ce.pbs
qsub pragya/train_joint_carbon24_300ep_ablate_kl0.5_lat0.5_dng.pbs
qsub pragya/train_joint_carbon24_300ep_ablate_comp_dng.pbs
echo "Submitted 4 Carbon-24 300-epoch DNG ablation jobs."
