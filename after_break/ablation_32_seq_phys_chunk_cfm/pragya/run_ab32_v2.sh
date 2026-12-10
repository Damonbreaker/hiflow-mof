#!/usr/bin/env bash
# Ab32-v2: 20k-cell halo cache + convergence train (EMA/cosine/patience) + 20-MOF UMA vs base.
# NEVER writes hydra/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt
#
#   bash $S/pragya/run_ab32_v2.sh --bridge $B --dry-run
#   bash $S/pragya/run_ab32_v2.sh --bridge $B
set -eo pipefail
DRY=0; BRIDGE_ARG=""; STAGE=all; N=20; GPU=0; CELLS=20000; VAL_CELLS=1000; CPC=8
W_CACHE="12:00:00"; W_TRAIN="24:00:00"; W_CMP="24:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --stage) STAGE="$2"; shift ;;
    --n) N="$2"; shift ;;
    --gpu) GPU=1 ;;
    --cells) CELLS="$2"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"; cd "$ROOT"
export PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT}"
die() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
ok() { echo "  ok   $*"; }
source pragya/common_env.sh >/dev/null
A32=after_break/ablation_32_seq_phys_chunk_cfm
TAG=ablation_32_co2_wc_seq_phys_v2
[ -n "$BRIDGE_ARG" ] || die "--bridge DIR required"
BRIDGE="$BRIDGE_ARG"; case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac

# Prefer ODAC co2_up_mean_fd as specified; allow AB32_DATA_ROOT override
DATA=""
for d in \
  "${AB32_DATA_ROOT:-}" \
  "$ROOT/data/odac_nle150_prop_co2_up_mean_fd" \
  "$ROOT/data/odac_nle150_prop_co2_wc" \
  "$ROOT/data/odac_nle150_prop_co2_wc_mean_fd" \
  "$ROOT/data/arc_co2_wc_mean_fd"; do
  [ -n "$d" ] && [ -s "$d/train.csv" ] && { DATA="$d"; break; }
done
[ -n "$DATA" ] || die "no train.csv found (set AB32_DATA_ROOT=\$PWD/data/odac_nle150_prop_co2_up_mean_fd)"

HYDRA="${HYDRA_JOBS:-$ROOT/hydra}"
CKPT="$HYDRA/singlerun/$TAG/seq_phys_cfm.pt"
BASE_CKPT="$HYDRA/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt"
TRAIN_CACHE="$ROOT/$A32/clouds/halo_train_co2_wc_20k.pt"
VAL_CACHE="$ROOT/$A32/clouds/halo_val_co2_wc_20k.pt"
case "$CKPT" in *ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt) die "v2 ckpt path collides with base";; esac

echo "=== preflight Ab32-v2 ==="
[ -s "$BRIDGE/assembly_log.csv" ] || die "bad bridge"
ok "bridge=$BRIDGE"
[ -s "$BASE_CKPT" ] || die "base Ab32 ckpt missing (needed for comparison): $BASE_CKPT"
ok "base ckpt (read-only)=$BASE_CKPT"
ok "data=$DATA"
[ -f "$A32/pragya/ab32_v2_stage.pbs" ] || die "missing ab32_v2_stage.pbs"
ok "v2 out ckpt=$CKPT"

if [ "$GPU" -eq 1 ]; then DEV=cuda; RES="select=1:ncpus=8:ngpus=1:mem=64gb"
else DEV=cpu; RES="select=1:ncpus=16:mem=96gb"; fi
LOGD="$ROOT/$A32/logs"; mkdir -p "$LOGD"
mins() { IFS=: read -r h m _ <<<"$1"; local v=$((10#$h*60+10#${m:-0}-30)); [ "$v" -gt 10 ] || v=10; echo "$v"; }
YS=""
for c in "$ROOT/after_break/ablation_31_chunk_cfm/clouds/chunks_train_co2_wc_mean_fd.pt" \
         "$ROOT/after_break/ablation_27_chunk_flow/clouds/chunks_train_co2_wc_mean_fd.pt"; do
  [ -s "$c" ] && { YS="$c"; break; }
done
BASE="PIPELINE_ROOT=${PIPELINE_ROOT},AB32_DATA_ROOT=${DATA},AB32_TRAIN_CACHE=${TRAIN_CACHE},AB32_VAL_CACHE=${VAL_CACHE},AB32_CKPT=${CKPT},AB32_BASE_CKPT=${BASE_CKPT},AB32_BRIDGE=${BRIDGE},AB32_N=${N},AB32_TAG=${TAG},AB32_SOLVER=heun"
[ -n "$YS" ] && BASE="$BASE,AB32_YSTATS=${YS}"
submit() {
  local name="$1" st="$2" res="$3" wall="$4" dev="$5" extra="$6" dep="${7:-}"
  local vars="$BASE,AB32_STAGE=$st,AB32_DEVICE=$dev,AB32_MINUTES=$(mins "$wall")${extra:+,$extra}"
  local opts=(-N "$name" -o "$LOGD/$name.log" -l "$res" -l "walltime=$wall" -v "$vars")
  [ -n "$dep" ] && opts+=(-W "depend=afterok:$dep")
  if [ "$DRY" -eq 1 ]; then echo "[dry-run] qsub ${opts[*]} $A32/pragya/ab32_v2_stage.pbs"; echo "DRY_$st"
  else qsub "${opts[@]}" "$A32/pragya/ab32_v2_stage.pbs"; fi
}
JC=""; JT=""
if [ "$STAGE" = all ] || [ "$STAGE" = cache ]; then
  JC="$(submit ab32v2_cache cache "select=1:ncpus=8:mem=96gb" "$W_CACHE" cpu "AB32_CELLS=$CELLS,AB32_VAL_CELLS=$VAL_CELLS,AB32_CPC=$CPC")"
  echo "cache: $JC"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  JT="$(submit ab32v2_train train "$RES" "$W_TRAIN" "$DEV" "AB32_EPOCHS=150,AB32_PATIENCE=12,AB32_MIN_DELTA=1e-5,AB32_BATCH=128,AB32_HIDDEN=192,AB32_LAYERS=6,AB32_EMA=0.999,AB32_WARMUP=3,AB32_MIN_LR=1e-6,AB32_W_BOND=80,AB32_W_REP=20,AB32_REP_D0=1.45,AB32_MAX_ROT=10,AB32_SHIFT_SIGMA=0.20,AB32_P_CLEAN=0.30,AB32_HALO_NOISE=0.04" "$JC")"
  echo "train: $JT"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = compare ]; then
  JCMP="$(submit ab32v2_cmp compare "$RES" "$W_CMP" "$DEV" "UMA_CKPT=${UMA_CHECKPOINT}" "$JT")"
  echo "compare: $JCMP"
fi
echo "result: $BRIDGE/uma_relax_ab32_v2/ab32_v2_vs_ab32_base_vs_pre.md"
echo "ckpt:   $CKPT  (base untouched)"
