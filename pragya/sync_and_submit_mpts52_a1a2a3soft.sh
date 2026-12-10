#!/usr/bin/env bash
# Sync permanent A1/A2 GemNet + A3-soft NaN fixes to PRAGYA, then submit.
# Leaves A3-blend50 alone.
set -euo pipefail

LROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REMOTE="${PRAGYA_SSH:-chz258281@pragya.iitd.ac.in}"
RROOT="${PRAGYA_PIPELINE_ROOT:-/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline}"
SSH_OPTS=(-o ServerAliveInterval=30 -o BatchMode=yes)
if [[ -n "${PRAGYA_SSH_KEY:-}" ]]; then
  SSH_OPTS+=(-i "$PRAGYA_SSH_KEY" -o IdentitiesOnly=yes)
elif [[ -f /media/user/New/Jatin/sshkey ]]; then
  SSH_OPTS+=(-i /media/user/New/Jatin/sshkey -o IdentitiesOnly=yes)
fi

cd "$LROOT"
echo "Local:  $LROOT"
echo "Remote: $REMOTE:$RROOT"

rsync -avP -e "ssh ${SSH_OPTS[*]}" \
  baselines/updated_Cdvae/cdvae_upstream/cdvae/pl_modules/gemnet/utils.py \
  "$REMOTE:$RROOT/baselines/updated_Cdvae/cdvae_upstream/cdvae/pl_modules/gemnet/utils.py"

rsync -avP -e "ssh ${SSH_OPTS[*]}" \
  baselines/updated_Cdvae/cdvae_upstream/cdvae/pl_modules/gemnet/gemnet.py \
  "$REMOTE:$RROOT/baselines/updated_Cdvae/cdvae_upstream/cdvae/pl_modules/gemnet/gemnet.py"

rsync -avP -e "ssh ${SSH_OPTS[*]}" \
  aligned_pipeline/joint_model.py \
  "$REMOTE:$RROOT/aligned_pipeline/joint_model.py"

rsync -avP -e "ssh ${SSH_OPTS[*]}" \
  conf/crystalflow/model/joint_uma_global_flow_mean_soft_dng.yaml \
  "$REMOTE:$RROOT/conf/crystalflow/model/joint_uma_global_flow_mean_soft_dng.yaml"

rsync -avP -e "ssh ${SSH_OPTS[*]}" \
  pragya/train_mpts52_cdvae_uma_mean_ce_1000ep.pbs \
  pragya/train_mpts52_cdvae_uma_mean_bitwise_1000ep.pbs \
  pragya/train_mpts52_joint_mean_soft_1000ep.pbs \
  pragya/submit_mpts52_a1_a2_a3soft.sh \
  pragya/submit_mpts52_a1_a2_only.sh \
  "$REMOTE:$RROOT/pragya/"

ssh "${SSH_OPTS[@]}" "$REMOTE" "cd '$RROOT' && chmod +x pragya/submit_mpts52_a1_a2_a3soft.sh && bash pragya/submit_mpts52_a1_a2_a3soft.sh && qstat -u chz258281 | head -50"

echo "Synced + submitted A1-v5, A2-v5, A3-soft-v4. Leave blend50 alone."
