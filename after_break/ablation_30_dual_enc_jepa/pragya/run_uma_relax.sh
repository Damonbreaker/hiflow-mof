#!/usr/bin/env bash
# UMA (uma-s-1p2, odac) relaxation of the de novo MOFs of a finished bridge (ablation-7 settings).
# Read-only on the bridge; writes only <bridge>/uma_relax*/ . One PBS job (uma_rlx_gpu, or uma_rlx_cpu with --cpu).
# Subset first: structures are deduplicated by recipe and a seeded prefix is taken (n=100 is a prefix of n=400).
#
#   bash $S/pragya/run_uma_relax.sh --bridge $S/results/assemble_bridge_co2_wc_ms3all_n64 --dry-run
#   bash $S/pragya/run_uma_relax.sh --bridge ... --n 100 --also-pre          # pilot (GPU)
#   bash $S/pragya/run_uma_relax.sh --bridge ... --n 100 --also-pre --cpu    # if GPU nodes will not start
# Resubmit the same command after a time-budget stop (exit 2) - finished structures are skipped.
set -eo pipefail
DRY=0; BRIDGE_ARG=""; N=100; ALSO_PRE=0; CPU=0; OUT_NOTE=""; SAVE=0; WALL=""; FMAX=0.1; STEPS=500
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --n) N="$2"; shift ;;
    --also-pre) ALSO_PRE=1 ;;
    --cpu) CPU=1 ;;
    --save-cifs) SAVE=1 ;;
    --walltime) WALL="$2"; shift ;;
    --fmax) FMAX="$2"; shift ;;
    --steps) STEPS="$2"; shift ;;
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
A30=after_break/ablation_30_dual_enc_jepa
[ -n "$BRIDGE_ARG" ] || die "--bridge DIR is required"
BRIDGE="$BRIDGE_ARG"
case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac

echo "=== preflight ==="
[ -s "$BRIDGE/assembly_log.csv" ] || die "no assembly_log.csv in $BRIDGE"
[ -s "$BRIDGE/ab31_refine/results.json" ] || die "no ab31_refine/results.json in $BRIDGE (bridge unfinished?)"
ok "bridge=$BRIDGE"
CK="${UMA_CHECKPOINT:-}"
[ -n "$CK" ] && [ -f "$CK" ] || die "UMA_CHECKPOINT not a file ('$CK'); set it in .env (ablation 7 uses the same)"
ok "UMA checkpoint=$CK"
for f in $A30/uma_relax_mofs.py $A30/pragya/uma_relax_mofs.pbs; do
  [ -f "$f" ] || die "$f not synced"
done
[ -f $A30/relax_eval_gen.py ] || [ -f after_break/scripts/relax_eval_gen.py ] || die "relax_eval_gen.py missing (rsync $A30/relax_eval_gen.py)"
ok "scripts present"
find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
for nm in uma_rlx_gpu uma_rlx_cpu; do
  j="$(find_job $nm)"; [ -z "$j" ] || die "$nm already queued/running ($j)"
done
ok "no conflicting uma_rlx job"

if [ "$CPU" -eq 1 ]; then NAME=uma_rlx_cpu; DEV=cpu; RES="select=1:ncpus=16:mem=96gb"; else NAME=uma_rlx_gpu; DEV=cuda; RES=""; fi
mkdir -p "$ROOT/$A30/logs"
LOG="$ROOT/$A30/logs/$NAME.log"
MIN=660
if [ -n "$WALL" ]; then  # time budget = walltime minus 30 min
  IFS=: read -r wh wm _ <<<"$WALL"; MIN=$(( 10#$wh * 60 + 10#${wm:-0} - 30 )); [ "$MIN" -gt 10 ] || MIN=10
fi
VARS="PIPELINE_ROOT=${PIPELINE_ROOT},UR_BRIDGE=${BRIDGE},UR_CKPT=${CK},UR_N=${N},UR_ALSO_PRE=${ALSO_PRE},UR_SAVE_CIFS=${SAVE},UR_DEVICE=${DEV},UR_FMAX=${FMAX},UR_STEPS=${STEPS},UR_MINUTES=${MIN}"
OPTS=(-N "$NAME" -o "$LOG" -v "$VARS")
[ -n "$RES" ] && OPTS+=(-l "$RES")
[ -n "$WALL" ] && OPTS+=(-l "walltime=$WALL")
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub ${OPTS[*]} $A30/pragya/uma_relax_mofs.pbs"
else
  qsub "${OPTS[@]}" "$A30/pragya/uma_relax_mofs.pbs"
  echo "watch:   qstat -u \$USER ; tail -f $LOG"
  echo "result:  $BRIDGE/uma_relax/uma_relax_summary.json (per-structure: results.jsonl)"
fi
