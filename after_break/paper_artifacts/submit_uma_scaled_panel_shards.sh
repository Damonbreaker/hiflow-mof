#!/bin/bash
# Submit 3 parallel GPU shards for Sprint-3 UMA panel (n=60), then print merge command.
# Usage (from repo root on a login node):
#   export UMA_CHECKPOINT=/path/to/uma-s-1p2.pt
#   bash after_break/paper_artifacts/submit_uma_scaled_panel_shards.sh
set -euo pipefail
cd "${PBS_O_WORKDIR:-$(git rev-parse --show-toplevel 2>/dev/null || pwd)}"
PA=after_break/paper_artifacts
PBS_SCRIPT="$PA/run_uma_scaled_panel.pbs"
N_TOTAL="${UMA_N_TOTAL:-60}"
N_SHARDS="${UMA_N_SHARDS:-3}"
mkdir -p "$PA/logs" "$PA/icml_baselines/uma_scaled_60"

if [ -z "${UMA_CHECKPOINT:-${UR_CKPT:-}}" ]; then
  echo "FATAL: set UMA_CHECKPOINT (or UR_CKPT) to uma-s-1p2.pt"
  exit 1
fi

echo "Submitting $N_SHARDS shards for n_total=$N_TOTAL"
JOBS=()
for i in $(seq 0 $((N_SHARDS - 1))); do
  JID=$(qsub -v "UMA_SHARD_IDX=$i,UMA_N_SHARDS=$N_SHARDS,UMA_N_TOTAL=$N_TOTAL,UMA_CHECKPOINT=${UMA_CHECKPOINT:-$UR_CKPT},UR_BRIDGE=${UR_BRIDGE:-},PAPER_BRIDGE_MS3ALL=${PAPER_BRIDGE_MS3ALL:-},ABL32_CKPT=${ABL32_CKPT:-},HYDRA_JOBS=${HYDRA_JOBS:-}" \
    -N "uma_s${i}" \
    -o "$PA/logs/uma_scaled_shard${i}.pbs.log" \
    "$PBS_SCRIPT")
  echo "  shard $i -> $JID"
  JOBS+=("$JID")
done

echo
echo "After all shards finish, merge with:"
echo "  source pragya/common_env.sh && source after_break/ablation_30_dual_enc_jepa/pragya/env_staged.sh"
echo "  PY=\${PAPER_PYTHON:-\${ABL30_PYTHON:-\$JOINT_PYTHON}}"
echo "  \$PY -u $PA/run_uma_scaled_panel.py --merge-only --out-dir $PA/icml_baselines/uma_scaled_60 --n-total $N_TOTAL"
echo
echo "Submitted: ${JOBS[*]}"
