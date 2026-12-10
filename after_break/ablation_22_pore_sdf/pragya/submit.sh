#!/usr/bin/env bash
# bash after_break/ablation_22_pore_sdf/pragya/submit.sh cache|probe|all
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
mkdir -p after_break/ablation_22_pore_sdf/logs
D=after_break/ablation_22_pore_sdf/pragya
V="ABL22_FRAMES=${ABL22_FRAMES:-4},ABL22_TARGETS=$(echo "${ABL22_TARGETS:-co2_up_mean}" | tr ' ' '+')"
[ -n "${ABL22_PYTHON:-}" ] && V+=",ABL22_PYTHON=$ABL22_PYTHON"
case "${1:-}" in
cache) qsub -v "$V" "$D/build_cache.pbs" ;;
probe) qsub -v "$V" "$D/probe.pbs" ;;
all) c=$(qsub -v "$V" "$D/build_cache.pbs"); echo "cache $c"; qsub -W depend=afterok:"$c" -v "$V" "$D/probe.pbs" ;;
*) echo "usage: $0 cache|probe|all" >&2; exit 2 ;;
esac
