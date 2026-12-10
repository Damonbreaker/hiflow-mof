#!/usr/bin/env bash
# Ablation 20, local side: labels -> audit/probe -> sync to PRAGYA -> submit chain.
#
#   bash after_break/ablation_20_property_flow/run_all.sh            # all steps
#   STEP=labels|probe|sync|submit bash .../run_all.sh               # one step
#
# Environment (defaults in brackets):
#   PRAGYA_HOST   [chz258281@pragya.iitd.ac.in]
#   REMOTE_ROOT   [/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline]
#   NLE150        [/media/user/New/Jatin/fairhcem_dataset_filtered/odac25_categories/Nle150]
#   ABL20_PROP    [co2_up_mean]   CRITIC_BACKBONES ["escn"]   ABL20_FD [0]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"
PRAGYA_HOST="${PRAGYA_HOST:-chz258281@pragya.iitd.ac.in}"
REMOTE_ROOT="${REMOTE_ROOT:-/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline}"
NLE150="${NLE150:-/media/user/New/Jatin/fairhcem_dataset_filtered/odac25_categories/Nle150}"
LOCAL_PY="${LOCAL_PY:-/home/user/anaconda3/envs/ani/bin/python}"
STEP="${STEP:-all}"
L="$HERE/labels"
want() { [ "$STEP" = all ] || [ "$STEP" = "$1" ]; }

if want labels; then
    echo "== labels (resumable; reads ~440 GB) =="
    PYTHONPATH=/tmp/pylib:${PYTHONPATH:-} bash "$L/run_local_labels.sh"
fi

if want probe; then
    echo "== parent audit + label probe =="
    PYTHONPATH=/tmp/pylib:${PYTHONPATH:-} "$LOCAL_PY" "$HERE/audit_parent_leakage.py" \
        --frames "$NLE150/all_frames.csv" --out "$L/parent_audit.json" \
        --flags-csv "$L/parent_flags.csv"
    PYTHONPATH=/tmp/pylib:${PYTHONPATH:-} "$LOCAL_PY" "$HERE/label_probe.py" \
        --frames "$NLE150/all_frames.csv" --labels "$L/mof_labels.csv" \
        --out "$L/label_probe.json"
fi

if want sync; then
    echo "== sync code + labels to $PRAGYA_HOST =="
    ssh "$PRAGYA_HOST" "mkdir -p '$REMOTE_ROOT/after_break' '$REMOTE_ROOT/diffcsp/pl_modules'"
    rsync -avP --exclude '__pycache__' --exclude 'scan_cache' --exclude 'logs' \
        "$HERE" "$ROOT/after_break/conf" "$ROOT/after_break/scripts" \
        "$ROOT/after_break/seq_flow.py" "$ROOT/after_break/structure_critic.py" \
        "$ROOT/after_break/property_cloud.py" "$ROOT/after_break/families.py" \
        "$ROOT/after_break/crystal_graph_utils.py" "$ROOT/after_break/graph_energy_ascent.py" \
        "$ROOT/after_break/tests" \
        "$PRAGYA_HOST:$REMOTE_ROOT/after_break/"
    ssh "$PRAGYA_HOST" "mkdir -p '$REMOTE_ROOT/after_break/ablation_7_energy_cond/pragya'"
    rsync -avP "$ROOT/after_break/ablation_7_energy_cond/pragya/" \
        "$PRAGYA_HOST:$REMOTE_ROOT/after_break/ablation_7_energy_cond/pragya/"
    rsync -avP "$ROOT/diffcsp/pl_modules/flow.py" "$PRAGYA_HOST:$REMOTE_ROOT/diffcsp/pl_modules/"
fi

if want submit; then
    echo "== submit chain on PRAGYA =="
    ssh "$PRAGYA_HOST" "cd '$REMOTE_ROOT' && \
        ABL20_PROP='${ABL20_PROP:-co2_up_mean}' ABL20_FD='${ABL20_FD:-0}' \
        CRITIC_BACKBONES='${CRITIC_BACKBONES:-escn}' \
        bash after_break/ablation_20_property_flow/pragya/submit.sh all"
fi
echo "done: STEP=$STEP"
