#!/usr/bin/env bash
# Ablation 26 — recipe-matched RetFlow (LEMO hybrid)
#
#   bash after_break/ablation_26_recipe_retflow/pragya/submit.sh prep
#   bash .../submit.sh stage2 | stage3 | gen | score
#   bash .../submit.sh all
#   bash .../submit.sh arc_labels   # download ARC-MOF process tables (CPU)
#   bash .../submit.sh diagnose     # recipe vs energy retrieval hit rates
#
# Knobs:
#   ABL26_PROP=h2o_up_mean|co2_up_mean|co2_h2o_log_ratio|...
#   ABL20_FD=1   ABL20_N_TOL=10   ABL26_REQUIRE_SAME_TOPO=0|1
#   ABL26_RETRIEVE_BY=recipe|energy
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_26_recipe_retflow/logs
PBS_DIR=after_break/ablation_26_recipe_retflow/pragya

VARS="ABL26_PROP=${ABL26_PROP:-h2o_up_mean},ABL20_FD=${ABL20_FD:-1},ABL20_MISSING=${ABL20_MISSING:-null}"
VARS+=",ABL20_N_TOL=${ABL20_N_TOL:-10},ABL20_NEIGHBORS=${ABL20_NEIGHBORS:-5}"
VARS+=",ABL26_RETRIEVE_BY=${ABL26_RETRIEVE_BY:-recipe}"
VARS+=",ABL26_REQUIRE_SAME_TOPO=${ABL26_REQUIRE_SAME_TOPO:-0}"
[ -n "${ABL20_LABELS:-}" ] && VARS+=",ABL20_LABELS=${ABL20_LABELS}"
[ -n "${ABL20_GAMMAS:-}" ] && VARS+=",ABL20_GAMMAS=$(echo "$ABL20_GAMMAS" | tr ' ,' '++')"
[ -n "${QUERY_SPLIT:-}" ] && VARS+=",QUERY_SPLIT=${QUERY_SPLIT}"
[ -n "${GEN_QUERIES:-}" ] && VARS+=",GEN_QUERIES=${GEN_QUERIES}"
[ -n "${GEN_SUFFIX:-}" ] && VARS+=",GEN_SUFFIX=${GEN_SUFFIX}"

submit() {
    local name="$1" file="$2"; shift 2
    if [ "${FORCE:-0}" != "1" ] && [ "${NO_CHECK:-0}" != "1" ]; then
        local ids
        ids=$(qstat -u "${USER:-}" 2>/dev/null | awk -v n="$name" '$4==n && ($10=="R"||$10=="Q"||$10=="H"){print $1}' || true)
        if [ -n "$ids" ]; then echo "$name already queued ($ids); FORCE=1 to override" >&2; exit 1; fi
    fi
    qsub -N "$name" -v "$VARS" "$@" "$PBS_DIR/$file"
}

MODE="${1:-}"
case "$MODE" in
    prep)   submit ab26_prep prep_data.pbs ;;
    stage2) submit ab26_s2 train_stage2.pbs ;;
    stage3) submit ab26_s3 train_stage3.pbs ;;
    gen)    submit ab26_gen generate.pbs ;;
    score)  submit ab26_score score.pbs ;;
    arc_labels)
        # CPU interactive / short job: download ARC-MOF tables
        bash after_break/ablation_26_recipe_retflow/download_arc_mof_labels.sh
        ;;
    diagnose)
        source pragya/common_env.sh 2>/dev/null || true
        source after_break/ablation_26_recipe_retflow/pragya/env.sh
        "$JOINT_PYTHON" -u after_break/ablation_26_recipe_retflow/diagnose_recipe_retrieval.py \
            --cloud "$ABL20_CLOUD" \
            --queries "$ABL20_DATA_ROOT/queries_test_recipe.csv" \
            --k "${ABL20_NEIGHBORS:-5}" --n-tol "${ABL20_N_TOL:-10}" \
            --out "$ABL26_ROOT/labels/diagnose_${ABL20_NAME}.json"
        ;;
    all)
        export NO_CHECK=1
        P=$(submit ab26_prep prep_data.pbs); echo "prep  : $P"
        S2=$(submit ab26_s2 train_stage2.pbs -W depend=afterok:"$P"); echo "stage2: $S2"
        S3=$(submit ab26_s3 train_stage3.pbs -W depend=afterok:"$S2"); echo "stage3: $S3"
        G=$(submit ab26_gen generate.pbs -W depend=afterok:"$S3"); echo "gen   : $G"
        # Score if an Ab20 critic already exists; otherwise gen-only
        SC=$(submit ab26_score score.pbs -W depend=afterok:"$G"); echo "score : $SC"
        echo "Gate: frac_flow_beats_retrieval_sur > 0.5 on unseen (scores_recipe.json)"
        ;;
    *)
        echo "usage: submit.sh prep|stage2|stage3|gen|score|arc_labels|diagnose|all" >&2
        exit 1 ;;
esac
