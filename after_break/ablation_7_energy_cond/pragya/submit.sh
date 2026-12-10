#!/usr/bin/env bash
# Ablation 7. Stage 2 first. Stage 3 only after Stage 2 has a checkpoint.
# Leave ablation 6 job 140928 running. Do not resubmit it.
#
#   bash after_break/ablation_7_energy_cond/pragya/submit.sh stage2
#   bash after_break/ablation_7_energy_cond/pragya/submit.sh stage3
#   bash after_break/ablation_7_energy_cond/pragya/submit.sh gen
#   GEN_QUERIES=200 bash after_break/ablation_7_energy_cond/pragya/submit.sh relax
#   bash after_break/ablation_7_energy_cond/pragya/submit.sh gen5k
#   bash after_break/ablation_7_energy_cond/pragya/submit.sh view
#   bash after_break/ablation_7_energy_cond/pragya/submit.sh paper   # evidence for the paper
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_7_energy_cond/logs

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

MODE="${1:-stage2}"
case "$MODE" in
    stage2)
        refuse_if_running ab7_s2_energy
        qsub -N ab7_s2_energy \
          -o after_break/ablation_7_energy_cond/logs/stage2_energy.log \
          after_break/ablation_7_energy_cond/pragya/train_stage2.pbs
        ;;
    stage3)
        refuse_if_running ab7_s3_flow
        qsub -N ab7_s3_flow \
          -o after_break/ablation_7_energy_cond/logs/stage3_flow.log \
          after_break/ablation_7_energy_cond/pragya/train_stage3.pbs
        ;;
    gen)
        refuse_if_running ab7_gen
        qsub -N ab7_gen \
          -o after_break/ablation_7_energy_cond/logs/generate.log \
          after_break/ablation_7_energy_cond/pragya/generate.pbs
        ;;
    relax)
        refuse_if_running ab7_relax
        qsub -N ab7_relax \
          -v GEN_QUERIES="${GEN_QUERIES:-200}" \
          -o after_break/ablation_7_energy_cond/logs/relax.log \
          after_break/ablation_7_energy_cond/pragya/relax.pbs
        ;;
    gen5k)
        refuse_if_running ab7_gen5k
        qsub -N ab7_gen5k \
          -o after_break/ablation_7_energy_cond/logs/generate_q1000.log \
          after_break/ablation_7_energy_cond/pragya/generate_select.pbs
        ;;
    paper)
        refuse_if_running ab7_paper
        qsub -N ab7_paper \
          -v GEN_QUERIES="${GEN_QUERIES:-200}",ONLY="${ONLY:-retrieval flow steps20 steps5 w0 w03 w10 shuffle}" \
          -o after_break/ablation_7_energy_cond/logs/paper_eval.log \
          after_break/ablation_7_energy_cond/pragya/paper_eval.pbs
        ;;
    view)
        refuse_if_running ab7_view
        qsub -N ab7_view \
          -o after_break/ablation_7_energy_cond/logs/visualize.log \
          after_break/ablation_7_energy_cond/pragya/visualize.pbs
        ;;
    *)
        echo "mode must be stage2, stage3, gen, relax, gen5k, paper, or view" >&2
        exit 1
        ;;
esac
