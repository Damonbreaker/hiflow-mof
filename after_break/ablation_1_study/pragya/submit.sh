#!/usr/bin/env bash
# Submit Ablation-1 stages. Run from anywhere; cd's to pipeline root.
#
#   bash .../submit.sh 1       # Stage 1 flat N only
#   bash .../submit.sh 1h      # Stage 1 hierarchical N only
#   bash .../submit.sh 2       # Stage 2 flat only
#   bash .../submit.sh 23      # Stage 2 flat → Stage 3 (afterok)
#   bash .../submit.sh 2h3     # Stage 2 hier → Stage 3 (afterok)
#   bash .../submit.sh 3       # Stage 3 Part B (flat branch)
#   bash .../submit.sh 123     # flat: 1 → 2 → 3
#   bash .../submit.sh 1h23    # hier: 1h → 2 → 3
#   bash .../submit.sh gen     # generate (ABL1_N_MODE, default flat)
#
# Resume after walltime: same mode again (picks up last.ckpt).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_1_study/logs

MODE="${1:-1}"

active_jobs() {
    qstat -u "$USER" 2>/dev/null | awk -v name="$1" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}'
}
refuse_if_active() {
    local ids
    ids=$(active_jobs "$1")
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$1 already queued/running: $(echo $ids)" >&2
        echo "Use FORCE=1 to override." >&2
        exit 1
    fi
}

case "$MODE" in
    1) refuse_if_active ab1_s1_n
       qsub after_break/ablation_1_study/pragya/train_stage1.pbs
       ;;
    1h) refuse_if_active ab1_s1_hier
        qsub after_break/ablation_1_study/pragya/train_stage1_hier.pbs
        ;;
    2) refuse_if_active ab1_s2_props
       qsub -v ABL1_N_MODE=flat \
         -o after_break/ablation_1_study/logs/stage2_props.log \
         after_break/ablation_1_study/pragya/train_stage2.pbs
       ;;
    2h) refuse_if_active ab1_s2_hier
        qsub -N ab1_s2_hier -v ABL1_N_MODE=hier \
          -o after_break/ablation_1_study/logs/stage2_props_hier.log \
          after_break/ablation_1_study/pragya/train_stage2.pbs
        ;;
    23)
       refuse_if_active ab1_s2_props
       refuse_if_active ab1_s3_flow
       JOB2=$(qsub -v ABL1_N_MODE=flat \
         -o after_break/ablation_1_study/logs/stage2_props.log \
         after_break/ablation_1_study/pragya/train_stage2.pbs)
       echo "Stage 2 flat: $JOB2"
       JOB3=$(qsub -W depend=afterok:"$JOB2" -v ABL1_N_MODE=flat \
         -o after_break/ablation_1_study/logs/stage3_flow.log \
         after_break/ablation_1_study/pragya/train_stage3.pbs)
       echo "Stage 3 flat (afterok Stage 2): $JOB3"
       ;;
    2h3)
       refuse_if_active ab1_s2_hier
       refuse_if_active ab1_s3_hier
       JOB2=$(qsub -N ab1_s2_hier -v ABL1_N_MODE=hier \
         -o after_break/ablation_1_study/logs/stage2_props_hier.log \
         after_break/ablation_1_study/pragya/train_stage2.pbs)
       echo "Stage 2 hier: $JOB2"
       JOB3=$(qsub -W depend=afterok:"$JOB2" -N ab1_s3_hier -v ABL1_N_MODE=hier \
         -o after_break/ablation_1_study/logs/stage3_flow_hier.log \
         after_break/ablation_1_study/pragya/train_stage3.pbs)
       echo "Stage 3 hier (afterok Stage 2): $JOB3"
       ;;
    3) refuse_if_active ab1_s3_flow
       qsub -v ABL1_N_MODE=flat \
         -o after_break/ablation_1_study/logs/stage3_flow.log \
         after_break/ablation_1_study/pragya/train_stage3.pbs
       ;;
    3h) refuse_if_active ab1_s3_hier
        qsub -N ab1_s3_hier -v ABL1_N_MODE=hier \
          -o after_break/ablation_1_study/logs/stage3_flow_hier.log \
          after_break/ablation_1_study/pragya/train_stage3.pbs
        ;;
    gen) refuse_if_active ab1_gen
         qsub -v ABL1_N_MODE="${ABL1_N_MODE:-flat}" \
           after_break/ablation_1_study/pragya/generate.pbs
         ;;
    123)
       refuse_if_active ab1_s1_n
       refuse_if_active ab1_s2_props
       refuse_if_active ab1_s3_flow
       JOB1=$(qsub after_break/ablation_1_study/pragya/train_stage1.pbs)
       echo "Stage 1 flat: $JOB1"
       JOB2=$(qsub -W depend=afterok:"$JOB1" -v ABL1_N_MODE=flat \
         -o after_break/ablation_1_study/logs/stage2_props.log \
         after_break/ablation_1_study/pragya/train_stage2.pbs)
       echo "Stage 2 flat: $JOB2"
       JOB3=$(qsub -W depend=afterok:"$JOB2" -v ABL1_N_MODE=flat \
         -o after_break/ablation_1_study/logs/stage3_flow.log \
         after_break/ablation_1_study/pragya/train_stage3.pbs)
       echo "Stage 3 flat: $JOB3"
       ;;
    1h23)
       refuse_if_active ab1_s1_hier
       refuse_if_active ab1_s2_hier
       refuse_if_active ab1_s3_hier
       JOB1=$(qsub after_break/ablation_1_study/pragya/train_stage1_hier.pbs)
       echo "Stage 1 hier: $JOB1"
       JOB2=$(qsub -W depend=afterok:"$JOB1" -N ab1_s2_hier -v ABL1_N_MODE=hier \
         -o after_break/ablation_1_study/logs/stage2_props_hier.log \
         after_break/ablation_1_study/pragya/train_stage2.pbs)
       echo "Stage 2 hier (afterok 1h): $JOB2"
       JOB3=$(qsub -W depend=afterok:"$JOB2" -N ab1_s3_hier -v ABL1_N_MODE=hier \
         -o after_break/ablation_1_study/logs/stage3_flow_hier.log \
         after_break/ablation_1_study/pragya/train_stage3.pbs)
       echo "Stage 3 hier / Part B (afterok 2h): $JOB3"
       ;;
    *)
       echo "usage: $0 [1|1h|2|2h|23|2h3|3|3h|123|1h23|gen]" >&2
       exit 1
       ;;
esac

qstat -u "$USER" 2>/dev/null | grep -iE 'ab1_' || qstat -u "$USER" 2>/dev/null | head -20
