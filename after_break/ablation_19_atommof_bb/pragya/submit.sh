#!/usr/bin/env bash
# Submit Ablation 19 jobs from pipeline root.
# Usage: bash after_break/ablation_19_atommof_bb/pragya/submit.sh [analyze|steer|both]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_19_atommof_bb/logs
MODE="${1:-both}"

submit_one() {
    local script="$1"
    qsub "$script"
}

case "$MODE" in
    analyze)
        submit_one after_break/ablation_19_atommof_bb/pragya/analyze.pbs
        ;;
    steer)
        submit_one after_break/ablation_19_atommof_bb/pragya/steer.pbs
        ;;
    both)
        submit_one after_break/ablation_19_atommof_bb/pragya/analyze.pbs
        submit_one after_break/ablation_19_atommof_bb/pragya/steer.pbs
        ;;
    *)
        echo "usage: $0 [analyze|steer|both]"
        exit 1
        ;;
esac
