#!/usr/bin/env bash
# Submit ablation-14 jobs from the pipeline root.
#   bash after_break/ablation_14_objectives/pragya/submit.sh
#   bash after_break/ablation_14_objectives/pragya/submit.sh diagnose
# Does not rebuild the neighbor table.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_14_objectives/logs

refuse_if_running() {
    local name="$1"
    local ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo $ids)" >&2
        exit 1
    fi
}

MODE="${1:-train}"
case "$MODE" in
    diagnose)
        refuse_if_running ab14_resid
        qsub -N ab14_resid \
          -o after_break/ablation_14_objectives/logs/latent_energy_residual.log \
          after_break/ablation_14_objectives/pragya/diagnose_residual.pbs
        ;;
    pca)
        refuse_if_running ab14_pca
        qsub -N ab14_pca \
          -o after_break/ablation_14_objectives/logs/latent_pca.log \
          after_break/ablation_14_objectives/pragya/diagnose_pca.pbs
        ;;
    train)
        submit_one() {
            local variant="$1"
            local name="$2"
            refuse_if_running "$name"
            qsub -N "$name" \
              -v "ABL14_VARIANT=$variant" \
              -o "after_break/ablation_14_objectives/logs/${variant}.log" \
              after_break/ablation_14_objectives/pragya/train.pbs
        }
        submit_one ascent ab14_asc
        submit_one dn_sum_cat ab14_sn_c
        submit_one dn_sum_bit ab14_sn_b
        submit_one dn_attn_cat ab14_at_c
        submit_one dn_attn_bit ab14_at_b
        submit_one lattice ab14_lat
        submit_one comp_cos ab14_cos
        submit_one comp_jac ab14_jac
        ;;
    *)
        echo "mode must be train | diagnose | pca" >&2
        exit 1
        ;;
esac
