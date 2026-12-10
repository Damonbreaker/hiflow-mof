#!/usr/bin/env bash
# PRAGYA submission helper for Ablation 24 trainable 3D JEPA (PaiNN + GemNet-OC).
#
# 1) Sync code from local machine to PRAGYA:
#    rsync -av --exclude '__pycache__' --exclude '*.pyc' \
#      --exclude 'runs_jepa_geom' --exclude 'logs_jepa_geom' \
#      after_break/ablation_24_representations/ \
#      chz258281@pragya.iitd.ac.in:'~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline/after_break/ablation_24_representations/'
#
# 2) Ensure fairchem-core==1.10.0 env exists for GemNet-OC (if not already built):
#    bash after_break/ablation_15_trainable_mpnn/pragya/install_fairchem1.sh
#    (If building from scratch without offline wheels, copy JOINT_PYTHON and run:
#     pip install --no-deps fairchem-core==1.10.0; requires torch_scatter/sparse/cluster + ase.)
#
# 3) Build rep_*.pt and geom_*.pt caches on PRAGYA:
#    bash after_break/ablation_24_representations/pragya/submit.sh cache
#
# 4) Submit sweeps (wait for cache with DEPEND=<cache_jobid> if just queued):
#    bash after_break/ablation_24_representations/pragya/submit.sh list
#    bash after_break/ablation_24_representations/pragya/submit.sh run painn all
#    bash after_break/ablation_24_representations/pragya/submit.sh run gemnet_oc core
#    bash after_break/ablation_24_representations/pragya/submit.sh run gemnet_oc all
#    bash after_break/ablation_24_representations/pragya/submit.sh run all seeds
#    bash after_break/ablation_24_representations/pragya/submit.sh summarize
#
# Optional env overrides: DEPEND=<jobid> FORCE=1 EPOCHS=30 PAINN_BATCH=64 GEMNET_BATCH=8 GEMNET_ACCUM=4
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
D="after_break/ablation_24_representations"
mkdir -p "$D/logs_jepa_geom"

EG="0,2,5,10,20"
PAINN_BS="${PAINN_BATCH:-64}"
GEMNET_BS="${GEMNET_BATCH:-8}"
GEMNET_ACCUM="${GEMNET_ACCUM:-4}"

refuse_if_running() {
    local name="$1" ids
    ids=$(qstat -u "$USER" 2>/dev/null | awk -v name="$name" \
        '$4 == name && ($10 == "R" || $10 == "Q" || $10 == "H") {print $1}')
    if [ -n "$ids" ] && [ "${FORCE:-0}" != "1" ]; then
        echo "$name already queued/running: $(echo $ids); FORCE=1 to submit anyway" >&2
        return 1
    fi
}

encoder_defaults() {
    local enc="$1"
    if [ "$enc" = "painn" ]; then
        echo "--layers 4 --hidden 128 --batch $PAINN_BS --grad-accum 1"
    else
        echo "--layers 4 --hidden 128 --batch $GEMNET_BS --grad-accum $GEMNET_ACCUM"
    fi
}

# Build the sweep matrix for a given encoder.
# Outputs lines: "<group>|<tag>|<extra_args>"
emit_jobs() {
    local enc="$1"
    local edef
    edef="$(encoder_defaults "$enc")"
    local base="$edef --gap 5 --mask 0.25 --noise 0 --ema 0.999 --beta 1 --rank-max 5 --epochs ${EPOCHS:-30} --eval-gaps $EG"
    cat <<EOF
core|${enc}_base|$base --seed 0
core|${enc}_gap2|$base --gap 2 --seed 0
sweep|${enc}_gap0|$base --gap 0 --seed 0
core|${enc}_gap10|$base --gap 10 --seed 0
core|${enc}_gap20|$base --gap 20 --seed 0
core|${enc}_mask0|$base --mask 0 --seed 0
core|${enc}_mask50|$base --mask 0.5 --seed 0
core|${enc}_mask100|$base --mask 1.0 --seed 0
sweep|${enc}_noise10|$base --noise 0.1 --seed 0
sweep|${enc}_noise50|$base --noise 0.5 --seed 0
sweep|${enc}_ema99|$base --ema 0.99 --seed 0
sweep|${enc}_beta01|$base --beta 0.1 --seed 0
sweep|${enc}_beta10|$base --beta 10 --seed 0
core|${enc}_rank50|$base --rank-max 50 --seed 0
seeds|${enc}_base_s1|$base --seed 1
seeds|${enc}_base_s2|$base --seed 2
seeds|${enc}_rank50_s1|$base --rank-max 50 --seed 1
seeds|${enc}_rank50_s2|$base --rank-max 50 --seed 2
EOF
}

cmd="${1:-}"
shift || true

case "$cmd" in
cache)
    refuse_if_running "ab24_cache" || exit 1
    qsub ${DEPEND:+-W depend=afterok:$DEPEND} "$D/pragya/build_cache.pbs"
    ;;
list)
    for enc in painn gemnet_oc; do
        echo "=== $enc ==="
        emit_jobs "$enc"
    done
    ;;
run)
    which_enc="${1:?usage: run <painn|gemnet_oc|all> [all|core|sweep|seeds|<tag> ...]}"
    shift || true
    sel=("$@")
    if [ "${#sel[@]}" -eq 0 ]; then
        sel=(all)
    fi
    encs=()
    case "$which_enc" in
        painn|gemnet_oc) encs=("$which_enc") ;;
        all) encs=(painn gemnet_oc) ;;
        *) echo "Unknown encoder '$which_enc' (expected painn|gemnet_oc|all)" >&2; exit 2 ;;
    esac

    for enc in "${encs[@]}"; do
        while IFS='|' read -r grp tag args; do
            match=0
            for s in "${sel[@]}"; do
                if [ "$s" = "all" ] || [ "$s" = "$grp" ] || [ "$s" = "$tag" ]; then
                    match=1; break
                fi
                if [ "$s" = "sweep" ] && { [ "$grp" = "core" ] || [ "$grp" = "sweep" ]; }; then
                    match=1; break
                fi
            done
            [ "$match" -eq 1 ] || continue
            if [ -f "$D/runs_jepa_geom/$tag.json" ] && [ "${FORCE:-0}" != "1" ]; then
                echo "skip existing $tag.json"
                continue
            fi
            jn="a24_${enc:0:1}_${tag#${enc}_}"
            jn="${jn:0:15}"
            refuse_if_running "$jn" || continue
            enc_args="${args// /__}"
            enc_args="${enc_args//,/::}"
            echo "qsub $tag ($enc)"
            qsub -N "$jn" \
                -o "$D/logs_jepa_geom/${tag}.log" \
                ${DEPEND:+-W depend=afterok:$DEPEND} \
                -v "ENCODER=$enc,TAG=$tag,EXTRA_ARGS=$enc_args${FORCE:+,FORCE=$FORCE}" \
                "$D/pragya/train_geom.pbs"
        done < <(emit_jobs "$enc")
    done
    ;;
summarize)
    python3 "$D/summarize_jepa_geom.py" "$D/runs_jepa_geom"
    ;;
*)
    sed -n '2,23p' "$0"
    exit 2
    ;;
esac
