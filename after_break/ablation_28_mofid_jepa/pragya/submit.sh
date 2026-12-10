#!/usr/bin/env bash
# Ablation 28 — MOFid JEPA → assemble → Ab27 chunks
#
#   Requires Ab27 mofid tables first:
#     ABL27_PROP=co2_up_mean bash .../ablation_27.../submit.sh mofid_prep
#
#   bash .../ablation_28.../submit.sh pairs|train|gen|all
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_28_mofid_jepa/logs
PBS_DIR=after_break/ablation_28_mofid_jepa/pragya

VARS="ABL28_PROP=${ABL28_PROP:-co2_up_mean},ABL28_FD=${ABL28_FD:-1}"
VARS+=",ABL28_K=${ABL28_K:-5},ABL28_EPOCHS=${ABL28_EPOCHS:-60}"
VARS+=",ABL28_LIMIT=${ABL28_LIMIT:-0}"
[ -n "${ABL28_CHUNK_CKPT:-}" ] && VARS+=",ABL28_CHUNK_CKPT=${ABL28_CHUNK_CKPT}"
[ -n "${ABL27_LABELS:-}" ] && VARS+=",ABL27_LABELS=${ABL27_LABELS}"

submit() {
    local name="$1" file="$2"; shift 2
    if [ "${FORCE:-0}" != "1" ] && [ "${NO_CHECK:-0}" != "1" ]; then
        local ids
        ids=$(qstat -u "${USER:-}" 2>/dev/null | awk -v n="$name" '$4==n && ($10=="R"||$10=="Q"||$10=="H"){print $1}' || true)
        if [ -n "$ids" ]; then echo "$name already queued ($ids); FORCE=1" >&2; exit 1; fi
    fi
    qsub -N "$name" -v "$VARS" "$@" "$PBS_DIR/$file"
}

case "${1:-}" in
    pairs) submit ab28_pairs pairs.pbs ;;
    train) submit ab28_train train.pbs ;;
    gen)   submit ab28_gen generate.pbs ;;
    all)
        export NO_CHECK=1
        P=$(submit ab28_pairs pairs.pbs); echo "pairs: $P"
        T=$(submit ab28_train train.pbs -W depend=afterok:"$P"); echo "train: $T"
        G=$(submit ab28_gen generate.pbs -W depend=afterok:"$T"); echo "gen  : $G"
        ;;
    *) echo "usage: submit.sh pairs|train|gen|all" >&2; exit 1 ;;
esac
