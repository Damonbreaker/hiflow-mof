#!/usr/bin/env bash
# Hyper-parameter sweeps for Ablation 7 and Ablation 7 joint. See ../README.md.
#
#   bash after_break/ablation_sweep/pragya/submit.sh list
#   bash after_break/ablation_sweep/pragya/submit.sh infer                 # all inference variants on VAL, Ablation 7
#   VARIANTS="w02 w08 t10_l06" bash .../submit.sh infer
#   SPLIT=test VARIANTS="flow w08" bash .../submit.sh infer                # confirm a chosen setting on TEST
#   MODEL=ab7_joint bash .../submit.sh infer                               # the joint model, base setting
#   MODEL=sweep:s3_w10 bash .../submit.sh infer                            # a trained sweep run, judged by generation
#   bash .../submit.sh train s3 lr3e-4 sched_p3 uma_lr3e-5                 # one job per name
#   bash .../submit.sh train joint pw01 pw03 monflow plr3e-4
#   bash .../submit.sh train s3 core                                       # preset: lr3e-4 sched_p3 uma_lr3e-5 w08 w10
#   SW_MAX_EPOCHS=100 NGPUS=2 bash .../submit.sh train s3 lr3e-4
#   bash .../submit.sh rank                                                # table of finished/partial training sweeps
# DEPEND=<jobid> delays any submission until that job succeeded.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
mkdir -p after_break/ablation_sweep/logs
PYBIN="${JOINT_PYTHON:-python3}"
SW="after_break/ablation_sweep"

refuse_if_running() {
    local name="$1" ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo $ids); FORCE=1 to submit anyway" >&2
        return 1
    fi
}

passthru() {
    local v="" k
    for k in UMA_CHECKPOINT METRICS_PYTHON NGPUS PARTB_BATCH SW_MAX_EPOCHS SW_ES_PATIENCE SW_TAG; do
        [ -n "${!k:-}" ] && v+=",$k=${!k}"
    done
    echo "$v"
}

cmd="${1:-}"; shift || true
case "$cmd" in
list) "$PYBIN" $SW/grid.py describe ;;
infer)
    V="MODEL=${MODEL:-ab7},SPLIT=${SPLIT:-val}"
    [ -n "${GEN_QUERIES:-}" ] && V+=",GEN_QUERIES=$GEN_QUERIES"
    [ -n "${VARIANTS:-}" ] && V+=",VARIANTS=$(echo "$VARIANTS" | tr ' ,' '++')"
    V+="$(passthru)"
    name="ab7_infsw"
    refuse_if_running "$name" || exit 1
    qsub -N "$name" ${DEPEND:+-W depend=afterok:$DEPEND} -v "$V" $SW/pragya/infer_sweep.pbs ;;
train)
    fam="${1:?family s3|joint}"; shift
    names=("$@")
    [ "${#names[@]}" -gt 0 ] || { echo "give names (see: list) or 'core'" >&2; exit 2; }
    if [ "${names[0]}" = core ]; then
        case "$fam" in
            s3)    names=(lr3e-4 sched_p3 uma_lr3e-5 w08 w10) ;;
            joint) names=(pw01 pw03 monflow plr3e-4) ;;
        esac
    fi
    for n in "${names[@]}"; do
        "$PYBIN" $SW/grid.py train-overrides "$fam" "$n" >/dev/null || { echo "unknown $fam/$n" >&2; continue; }
        jn="sw${fam:0:1}_${n}"; jn="${jn:0:15}"   # PBS name limit 15; unique per grid name
        refuse_if_running "$jn" || continue
        qsub -N "$jn" -o "$SW/logs/${fam}_${n}.log" ${DEPEND:+-W depend=afterok:$DEPEND} \
            -v "FAMILY=$fam,NAME=$n$(passthru)" $SW/pragya/train_sweep.pbs
    done ;;
rank)
    "$PYBIN" $SW/rank_sweep.py train --jobs-root "${HYDRA_JOBS:?set HYDRA_JOBS}/singlerun" \
        --out $SW/train_ranking.md ;;
*) sed -n 2,16p "$0"; exit 2 ;;
esac
