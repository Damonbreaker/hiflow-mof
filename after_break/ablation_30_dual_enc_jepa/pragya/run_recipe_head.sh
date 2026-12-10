#!/usr/bin/env bash
# Train the recipe -> co2_wc pre-filter head (CPU, ~1 min, one PBS job rp_head_cpu).
# goal1_cfm_noise.pt (and its goal2) are READ-ONLY; the head is a NEW file next to them.
#
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_recipe_head.sh --dry-run
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_recipe_head.sh [--out PATH]
set -eo pipefail
DRY=0; OUT_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --out) OUT_ARG="$2"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT}"
die() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
ok()  { echo "  ok   $*"; }
source pragya/common_env.sh >/dev/null
source after_break/ablation_30_dual_enc_jepa/pragya/env_staged.sh >/dev/null
A30=after_break/ablation_30_dual_enc_jepa
PY="${ABL30_PYTHON:-$JOINT_PYTHON}"
[ -x "$PY" ] || die "JOINT_PYTHON not executable: '$PY'"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

G1="${ABL30_GOAL1_CFM:-$ABL30_CKPT_DIR/goal1_cfm_noise.pt}"
OUT="${OUT_ARG:-$ABL30_CKPT_DIR/recipe_prop_head.pt}"
VAL="${ABL30_VAL:-$ABL29_ROOT/labels/mofid_arc_${ABL30_PROP}_val.csv}"

echo "=== preflight (CPU) ==="
for f in "$G1" "$ABL30_TRAIN" $A30/train_recipe_prop_head.py $A30/recipe_prop_head.py $A30/pragya/recipe_head_cpu.pbs; do
  [ -s "$f" ] || die "missing: $f (sync from the laptop?)"
done
ok "goal1 cfm noise ckpt (read-only)=$G1"
[ -s "$VAL" ] && ok "ARC val (report only)=$VAL" || echo "  WARN no val csv at $VAL"
[ -e "$OUT" ] && die "$OUT already exists (use --out NEW_PATH)"
"$PY" -c "import torch, scipy, pandas" || die "need torch+scipy+pandas in $PY"
find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
j="$(find_job rp_head_cpu)"; [ -z "$j" ] || die "rp_head_cpu already queued/running ($j)"
ok "out=$OUT"

mkdir -p "$ROOT/$A30/logs"
VARS="ABL30_PROP=${ABL30_PROP},PIPELINE_ROOT=${PIPELINE_ROOT},ABL30_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_TRAIN=${ABL30_TRAIN},ABL30_CKPT_DIR=${ABL30_CKPT_DIR},RP_HEAD_OUT=${OUT}"
LOG="$ROOT/$A30/logs/rp_head_cpu.log"
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub -N rp_head_cpu -o $LOG -v \"$VARS\" $A30/pragya/recipe_head_cpu.pbs"
else
  qsub -N rp_head_cpu -o "$LOG" -v "$VARS" "$A30/pragya/recipe_head_cpu.pbs"
  echo "watch:   qstat -u \$USER ; tail -f $LOG"
  echo "metrics: ${OUT%.pt}.json   (also printed at the end of the log)"
fi
