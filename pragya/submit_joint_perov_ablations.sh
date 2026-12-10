#!/bin/bash
# Submit joint Perov ablation jobs (100 epochs each).
set -euo pipefail
cd "$(dirname "$0")/.."
qsub pragya/train_joint_perov_100ep_ablate_beta0.1.pbs
qsub pragya/train_joint_perov_100ep_ablate_beta0.1_lattice1.pbs
qsub pragya/train_joint_perov_100ep_ablate_beta0.1_comp10_lattice1.pbs
qsub pragya/train_joint_perov_100ep_ablate_lat5_comp5.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_mix50_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_soft_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_mix50_soft_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_blend50_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_comp_dng_type_ce.pbs
qsub pragya/train_joint_perov_100ep_ablate_kl0.5_lat0.5_dng.pbs
qsub pragya/train_joint_perov_100ep_ablate_cov.pbs
qsub pragya/train_joint_perov_100ep_ablate_ewma.pbs
qsub pragya/train_joint_perov_100ep_ablate_rema.pbs
qsub pragya/train_joint_perov_100ep_ablate_dwema.pbs

