#!/usr/bin/env bash
# Ablation 20 job submission. Run from anywhere; it cds to the pipeline root.
#
#   bash after_break/ablation_20_property_flow/pragya/submit.sh prep
#   bash .../submit.sh stage2 | critic | stage3 | gen | score | relax
#   bash .../submit.sh screen          # CPU: derive labels + headroom ranking
#   bash .../submit.sh energy_start    # DFT-energy retrieval + score (needs Stage 3)
#   bash .../submit.sh property_start  # property retrieval + score (needs Stage 3)
#   bash .../submit.sh all_beats       # train + energy-start only
#   bash .../submit.sh dual_beats      # train + property-start AND energy-start
#   bash .../submit.sh all             # train + property-nearest gen/score
#
# Knobs (environment, all optional):
#   ABL20_PROP=h2o_up_mean   ABL20_FD=0|1   ABL20_MISSING=null|drop
#   ABL20_LABELS=.../mof_labels_ext.csv   (after screen)
#   ABL20_CRITIC_BACKBONE=escn   ABL20_EVAL_BACKBONE=mace
#   CRITIC_BACKBONES="escn mace"   (all mode: one critic job per backbone)
#   ABL20_GAMMAS="1.0 1.5 2.0 3.0" (use + as separator: 1.0+2.0)
#   QUERY_SPLIT=test|val   FORCE=1 (skip the already-queued check)
#   ABL20_DFT_TRAIN_CACHE=/path/to/odac_nle150/train.pt
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_20_property_flow/logs
PBS_DIR=after_break/ablation_20_property_flow/pragya

VARS="ABL20_PROP=${ABL20_PROP:-h2o_up_mean},ABL20_FD=${ABL20_FD:-1},ABL20_MISSING=${ABL20_MISSING:-null}"
VARS+=",ABL20_CRITIC_BACKBONE=${ABL20_CRITIC_BACKBONE:-escn}"
VARS+=",ABL20_N_TOL=${ABL20_N_TOL:-10}"
VARS+=",ABL20_NEIGHBORS=${ABL20_NEIGHBORS:-5}"
[ -n "${ABL20_EVAL_BACKBONE:-}" ] && VARS+=",ABL20_EVAL_BACKBONE=${ABL20_EVAL_BACKBONE}"
[ -n "${ABL20_LABELS:-}" ] && VARS+=",ABL20_LABELS=${ABL20_LABELS}"
[ -n "${ABL20_GAMMAS:-}" ] && VARS+=",ABL20_GAMMAS=$(echo "$ABL20_GAMMAS" | tr ' ,' '++')"
[ -n "${QUERY_SPLIT:-}" ] && VARS+=",QUERY_SPLIT=${QUERY_SPLIT}"
[ -n "${GEN_QUERIES:-}" ] && VARS+=",GEN_QUERIES=${GEN_QUERIES}"
[ -n "${GEN_SUFFIX:-}" ] && VARS+=",GEN_SUFFIX=${GEN_SUFFIX}"
[ -n "${ABL20_RETRIEVAL_CLOUD:-}" ] && VARS+=",ABL20_RETRIEVAL_CLOUD=${ABL20_RETRIEVAL_CLOUD}"
[ -n "${ABL20_DFT_TRAIN_CACHE:-}" ] && VARS+=",ABL20_DFT_TRAIN_CACHE=${ABL20_DFT_TRAIN_CACHE}"
ESCN_CHECKPOINT="${ESCN_CHECKPOINT:-$ROOT/checkpoints/odac_mpnn/eSCN-S2EF-ODAC.pt}"
VARS+=",ESCN_CHECKPOINT=${ESCN_CHECKPOINT}"
for v in MACE_CHECKPOINT UMA_CHECKPOINT EQUIFORMER_V2_CHECKPOINT METRICS_PYTHON FAIRCHEM1_PYTHON; do
    [ -n "${!v:-}" ] && VARS+=",$v=${!v}"
done

submit() {  # submit <pbs name> <pbs file> [extra qsub args...]
    local name="$1" file="$2"; shift 2
    if [ "${FORCE:-0}" != "1" ] && [ "${NO_CHECK:-0}" != "1" ]; then
        local ids
        ids=$(qstat -u "${USER:-}" 2>/dev/null | awk -v n="$name" '$4==n && ($10=="R"||$10=="Q"||$10=="H"){print $1}' || true)
        if [ -n "$ids" ]; then echo "$name already queued/running ($ids); FORCE=1 to override" >&2; exit 1; fi
    fi
    qsub -N "$name" -v "$VARS" "$@" "$PBS_DIR/$file"
}

MODE="${1:-}"
case "$MODE" in
    prep)   submit ab20_prep prep_data.pbs ;;
    stage2) submit ab20_s2 train_stage2.pbs ;;
    critic) submit ab20_crit train_critic.pbs ;;
    stage3) submit ab20_s3 train_stage3.pbs ;;
    gen)    submit ab20_gen generate.pbs ;;
    score)
        [ -n "${GEN_SUFFIX:-}" ] && VARS="${VARS},GEN_SUFFIX=${GEN_SUFFIX}"
        submit ab20_score score.pbs
        ;;
    relax)  submit ab20_relax relax.pbs ;;
    screen)
        submit ab20_screen screen.pbs
        ;;
    energy_start)
        VARS="${VARS},GEN_SUFFIX=${GEN_SUFFIX:-_energy_start}"
        submit ab20_estart energy_start.pbs
        ;;
    property_start)
        VARS="${VARS},GEN_SUFFIX=${GEN_SUFFIX:-_property_start}"
        submit ab20_pstart property_start.pbs
        ;;
    all_beats)
        # Objective chain: train property RetFlow, then energy-start gen/score.
        export NO_CHECK=1
        P=$(submit ab20_prep prep_data.pbs)
        echo "prep   : $P"
        S2=$(submit ab20_s2 train_stage2.pbs -W depend=afterok:"$P")
        echo "stage2 : $S2"
        S3=$(submit ab20_s3 train_stage3.pbs -W depend=afterok:"$S2")
        echo "stage3 : $S3"
        DEPS="$S3"
        for BB in ${CRITIC_BACKBONES:-escn}; do
            BBVARS="$(echo "$VARS" | sed "s/ABL20_CRITIC_BACKBONE=[^,]*/ABL20_CRITIC_BACKBONE=$BB/")"
            C=$(qsub -N "ab20_crit_$BB" -v "$BBVARS" -W depend=afterok:"$P" "$PBS_DIR/train_critic.pbs")
            echo "critic $BB : $C"
            DEPS="$DEPS:$C"
        done
        EVARS="${VARS},GEN_SUFFIX=${GEN_SUFFIX:-_energy_start}"
        E=$(qsub -N ab20_estart -v "$EVARS" -W depend=afterok:"$DEPS" "$PBS_DIR/energy_start.pbs")
        echo "energy_start : $E"
        echo "objective: unseen frac_flow_beats_retrieval_sur > 0.5 (see BEATS_NEIGHBOUR_*.json)"
        ;;
    dual_beats)
        # Train once, then BOTH property-start and energy-start gen/score in parallel.
        export NO_CHECK=1
        P=$(submit ab20_prep prep_data.pbs)
        echo "prep   : $P"
        S2=$(submit ab20_s2 train_stage2.pbs -W depend=afterok:"$P")
        echo "stage2 : $S2"
        S3=$(submit ab20_s3 train_stage3.pbs -W depend=afterok:"$S2")
        echo "stage3 : $S3"
        DEPS="$S3"
        for BB in ${CRITIC_BACKBONES:-escn}; do
            BBVARS="$(echo "$VARS" | sed "s/ABL20_CRITIC_BACKBONE=[^,]*/ABL20_CRITIC_BACKBONE=$BB/")"
            C=$(qsub -N "ab20_crit_$BB" -v "$BBVARS" -W depend=afterok:"$P" "$PBS_DIR/train_critic.pbs")
            echo "critic $BB : $C"
            DEPS="$DEPS:$C"
        done
        PVARS="${VARS},GEN_SUFFIX=_property_start"
        PS=$(qsub -N ab20_pstart -v "$PVARS" -W depend=afterok:"$DEPS" "$PBS_DIR/property_start.pbs")
        echo "property_start : $PS"
        EVARS="${VARS},GEN_SUFFIX=_energy_start"
        ES=$(qsub -N ab20_estart -v "$EVARS" -W depend=afterok:"$DEPS" "$PBS_DIR/energy_start.pbs")
        echo "energy_start   : $ES"
        echo "outputs: BEATS_PROPERTY_*.json  and  BEATS_NEIGHBOUR_*.json"
        ;;
    all)
        export NO_CHECK=1
        P=$(submit ab20_prep prep_data.pbs)
        echo "prep   : $P"
        S2=$(submit ab20_s2 train_stage2.pbs -W depend=afterok:"$P")
        echo "stage2 : $S2"
        S3=$(submit ab20_s3 train_stage3.pbs -W depend=afterok:"$S2")
        echo "stage3 : $S3"
        G=$(submit ab20_gen generate.pbs -W depend=afterok:"$S3")
        echo "gen    : $G"
        DEPS="$G"
        for BB in ${CRITIC_BACKBONES:-escn}; do
            BBVARS="$(echo "$VARS" | sed "s/ABL20_CRITIC_BACKBONE=[^,]*/ABL20_CRITIC_BACKBONE=$BB/")"
            C=$(qsub -N "ab20_crit_$BB" -v "$BBVARS" -W depend=afterok:"$P" "$PBS_DIR/train_critic.pbs")
            echo "critic $BB : $C"
            DEPS="$DEPS:$C"
        done
        SC=$(qsub -N ab20_score -v "$VARS" -W depend=afterok:"$DEPS" "$PBS_DIR/score.pbs")
        echo "score  : $SC"
        ;;
    *)
        echo "usage: submit.sh prep|stage2|critic|stage3|gen|score|relax|screen|energy_start|property_start|all_beats|dual_beats|all" >&2
        exit 1 ;;
esac
