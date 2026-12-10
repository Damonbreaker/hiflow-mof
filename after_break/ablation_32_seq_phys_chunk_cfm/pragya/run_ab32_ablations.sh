#!/usr/bin/env bash
# Leave-one-out Ab32 ablations (train to val convergence) on the existing 6k halo cache + 20-MOF UMA.
# Writes only ablation_32_abl_* tags — never the base/v2/Ab31 checkpoints.
#
#   bash $S/pragya/run_ab32_ablations.sh --bridge $B --dry-run
#   bash $S/pragya/run_ab32_ablations.sh --bridge $B
set -eo pipefail
DRY=0; BRIDGE_ARG=""; N=20; GPU=0; WALL="24:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --n) N="$2"; shift ;;
    --gpu) GPU=1 ;;
    --walltime) WALL="$2"; shift ;;
    *) echo "unknown: $1" >&2; exit 2 ;;
  esac
  shift
done
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
export PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT}"
die() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
ok() { echo "  ok   $*"; }
source pragya/common_env.sh >/dev/null
A32=after_break/ablation_32_seq_phys_chunk_cfm
[ -n "$BRIDGE_ARG" ] || die "--bridge required"
BRIDGE="$BRIDGE_ARG"; case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac
CACHE="$ROOT/$A32/clouds/halo_train_co2_wc.pt"
VAL="$ROOT/$A32/clouds/halo_val_co2_wc.pt"
[ -s "$CACHE" ] || die "missing 6k cache $CACHE (run base Ab32 cache first)"
[ -s "$BRIDGE/assembly_log.csv" ] || die "bad bridge"
[ -f "$A32/pragya/ab32_ablation_stage.pbs" ] || die "missing ablation PBS"
ok "bridge=$BRIDGE cache=$CACHE"

if [ "$GPU" -eq 1 ]; then DEV=cuda; RES="select=1:ncpus=8:ngpus=1:mem=64gb"
else DEV=cpu; RES="select=1:ncpus=16:mem=96gb"; fi
LOGD="$ROOT/$A32/logs"; mkdir -p "$LOGD"
mins() { IFS=: read -r h m _ <<<"$1"; local v=$((10#$h*60+10#${m:-0}-30)); [ "$v" -gt 10 ] || v=10; echo "$v"; }
BASE="PIPELINE_ROOT=${PIPELINE_ROOT},AB32_TRAIN_CACHE=${CACHE},AB32_VAL_CACHE=${VAL},AB32_BRIDGE=${BRIDGE},AB32_N=${N},AB32_EPOCHS=150,AB32_PATIENCE=12,AB32_MIN_DELTA=1e-5,AB32_BATCH=128,AB32_EMA=0.999,AB32_WARMUP=3,AB32_MIN_LR=1e-6,AB32_MINUTES=$(mins "$WALL"),UMA_CKPT=${UMA_CHECKPOINT}"

ABLS=(no_halo parallel_stages no_physics no_strain_prior)
DEPS=()
for abl in "${ABLS[@]}"; do
  name="ab32abl_${abl}"
  short="a32_${abl}"
  vars="$BASE,AB32_ABL=$abl,AB32_DEVICE=$DEV"
  opts=(-N "$short" -o "$LOGD/${name}.log" -l "$RES" -l "walltime=$WALL" -v "$vars")
  if [ "$DRY" -eq 1 ]; then
    echo "[dry-run] qsub ${opts[*]} $A32/pragya/ab32_ablation_stage.pbs"
    DEPS+=("DRY_$abl")
  else
    jid="$(qsub "${opts[@]}" "$A32/pragya/ab32_ablation_stage.pbs")"
    echo "$abl: $jid"
    DEPS+=("$jid")
  fi
done

dep_join() {
  local s="" d
  for d in "$@"; do
    case "$d" in DRY_*) echo "afterok:DRY"; return;; esac
    s="${s:+$s:}$d"
  done
  echo "afterok:$s"
}
MERGE_VARS="PIPELINE_ROOT=${PIPELINE_ROOT},AB32_BRIDGE=${BRIDGE}"
MERGE_PBS="$A32/pragya/ab32_ablation_merge.pbs"
[ -f "$MERGE_PBS" ] || die "missing $MERGE_PBS"
DEP_STR="$(dep_join "${DEPS[@]}")"
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub -N a32_merge -o $LOGD/ab32_abl_merge.log -l select=1:ncpus=2:mem=8gb -l walltime=00:30:00 -v \"$MERGE_VARS\" -W depend=$DEP_STR $MERGE_PBS"
else
  qsub -N a32_merge -o "$LOGD/ab32_abl_merge.log" -l "select=1:ncpus=2:mem=8gb" -l "walltime=00:30:00" \
    -v "$MERGE_VARS" -W "depend=$DEP_STR" "$MERGE_PBS"
fi
echo "table: $BRIDGE/ab32_ablation_table.md"
