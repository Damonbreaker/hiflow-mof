#!/usr/bin/env bash
# Submit ablation-15 jobs. Each job is one backbone and one task.
#   ./submit.sh                  # all 20
#   ./submit.sh mace             # the five MACE jobs
#   ./submit.sh mace stage2      # one job
# Run on PRAGYA from the pipeline root.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_15_trainable_mpnn/logs

refuse_if_running() {
    local name="$1"
    local ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo "$ids")" >&2
        exit 1
    fi
}

job_name() {
    local backbone="$1"
    local task="$2"
    local stem
    case "$backbone" in
        mace) stem=ab15m ;;
        uma) stem=ab15u ;;
        escn) stem=ab15e ;;
        equiformer_v2) stem=ab15q ;;
        *) echo "unknown backbone $backbone" >&2; exit 1 ;;
    esac
    case "$task" in
        stage2) echo "${stem}_s2" ;;
        ascent) echo "${stem}_asc" ;;
        delta_n) echo "${stem}_dn" ;;
        lattice) echo "${stem}_lat" ;;
        composition) echo "${stem}_cmp" ;;
        *) echo "unknown task $task" >&2; exit 1 ;;
    esac
}

submit_one() {
    local backbone="$1"
    local task="$2"
    local name
    name="$(job_name "$backbone" "$task")"
    refuse_if_running "$name"
    qsub -N "$name" \
      -v "ABL15_BACKBONE=$backbone,ABL15_TASK=$task" \
      -o "after_break/ablation_15_trainable_mpnn/logs/${backbone}_${task}.log" \
      after_break/ablation_15_trainable_mpnn/pragya/train.pbs
}

want_backbone="${1:-all}"
want_task="${2:-all}"
backbones=(mace uma escn equiformer_v2)
tasks=(stage2 ascent delta_n lattice composition)
if [ "$want_backbone" != "all" ]; then
    backbones=("$want_backbone")
fi
if [ "$want_task" != "all" ]; then
    tasks=("$want_task")
fi

for backbone in "${backbones[@]}"; do
    for task in "${tasks[@]}"; do
        submit_one "$backbone" "$task"
    done
done
