#!/usr/bin/env bash
# Ab32 (physics-informed sequential halo chunk CFM): halo cache -> train -> refine the 20 bridge MOFs -> UMA
# comparison  pre (raw PORMake)  vs  ab31 (+relief)  vs  ab32_seq_phys  on the SAME MOFs as uma_relax_mofs.py --n 20.
#
# Safe by construction: never writes to any Ab30 / Ab31 checkpoint (own dir hydra/singlerun/ablation_32_co2_wc_seq_phys),
# only writes <bridge>/ab32_seq_phys and <bridge>/uma_relax_ab32; CPU by default (GPU nodes were unreliable); no mail (#PBS -m n).
#
#   bash $S/pragya/run_ab32_seq_phys.sh --bridge $B --dry-run                 # preflight + print the qsub lines
#   bash $S/pragya/run_ab32_seq_phys.sh --bridge $B                           # cache -> train -> compare (afterok chain)
#   bash $S/pragya/run_ab32_seq_phys.sh --bridge $B --stage compare --n 20    # only refine + UMA (needs a trained ckpt)
#   bash $S/pragya/run_ab32_seq_phys.sh --bridge $B --gpu                     # train + UMA on a GPU node
# pre/ab31 UMA rows are REUSED from <bridge>/uma_relax/results.jsonl (job uma_rlx_cpu); only ab32 is relaxed.
# PBS note: afterok dependents are deleted if the parent fails - check each stage's log, then resubmit with --stage.
set -eo pipefail
DRY=0; BRIDGE_ARG=""; STAGE=all; N=20; GPU=0; PASSES=1; CELLS=6000; VAL_CELLS=600; CPC=8; EPOCHS=20; BATCH=128
SHIFT=0.15; HALO_NOISE=0.04; SIG_MAX=0.08; P_CLEAN=0.25
W_CACHE="06:00:00"; W_TRAIN="24:00:00"; W_CMP="12:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --stage) STAGE="$2"; shift ;;
    --n) N="$2"; shift ;;
    --gpu) GPU=1 ;;
    --passes) PASSES="$2"; shift ;;
    --cells) CELLS="$2"; shift ;;
    --chunks-per-cell) CPC="$2"; shift ;;
    --epochs) EPOCHS="$2"; shift ;;
    --batch) BATCH="$2"; shift ;;
    --shift-sigma) SHIFT="$2"; shift ;;
    --halo-noise) HALO_NOISE="$2"; shift ;;
    --sigma-local-max) SIG_MAX="$2"; shift ;;
    --p-clean-internal) P_CLEAN="$2"; shift ;;
    --train-walltime) W_TRAIN="$2"; shift ;;
    --cmp-walltime) W_CMP="$2"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$STAGE" in all|cache|train|compare) ;; *) echo "--stage must be all|cache|train|compare" >&2; exit 2 ;; esac
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT}"
die() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
ok()  { echo "  ok   $*"; }
source pragya/common_env.sh >/dev/null
A32=after_break/ablation_32_seq_phys_chunk_cfm
[ -n "$BRIDGE_ARG" ] || die "--bridge DIR is required"
BRIDGE="$BRIDGE_ARG"; case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac

echo "=== preflight ==="
for f in halo.py seq_net.py seq_flow.py physics.py halo_data.py metrics.py build_halo_cache.py train_seq_phys_cfm.py \
         refine_sequential.py uma_compare_stages.py pragya/ab32_stage.pbs; do
  [ -f "$A32/$f" ] || die "$A32/$f not synced"
done
for f in after_break/ablation_27_chunk_flow/chunks.py after_break/ablation_21_cg_gnn/sbu.py after_break/ablation_30_dual_enc_jepa/uma_relax_mofs.py; do
  [ -f "$f" ] || die "$f missing (needed read-only by Ab32)"
done
ok "Ab32 scripts + Ab21/Ab27/Ab30 helpers present"
[ -s "$BRIDGE/assembly_log.csv" ] && [ -s "$BRIDGE/ab31_refine/results.json" ] && [ -s "$BRIDGE/ab31_queries.csv" ] \
  || die "$BRIDGE is not a finished bridge (assembly_log.csv, ab31_refine/results.json, ab31_queries.csv)"
ok "bridge=$BRIDGE"

DATA="${AB32_DATA_ROOT:-$ROOT/data/arc_co2_wc_mean_fd}"
YS=""
for c in "$ROOT/after_break/ablation_27_chunk_flow/clouds/chunks_train_co2_wc_mean_fd.pt" "$ROOT/after_break/ablation_31_chunk_cfm/clouds/chunks_train_co2_wc_mean_fd.pt"; do
  [ -s "$c" ] && { YS="$c"; break; }
done
TRAIN_CACHE="$ROOT/$A32/clouds/halo_train_co2_wc.pt"
VAL_CACHE="$ROOT/$A32/clouds/halo_val_co2_wc.pt"
CKPT_DIR="${HYDRA_JOBS:-$ROOT/hydra}/singlerun/ablation_32_co2_wc_seq_phys"
CKPT="$CKPT_DIR/seq_phys_cfm.pt"
case "$CKPT" in */chunk_cfm.pt) die "refusing to use the Ab31 checkpoint name" ;; esac
if [ "$STAGE" = all ] || [ "$STAGE" = cache ]; then
  [ -s "$DATA/train.csv" ] || die "missing $DATA/train.csv (ARC co2_wc CIF table from ab31_arc_cache; set AB32_DATA_ROOT)"
  ok "ARC CSV: $DATA/train.csv"
  [ -n "$YS" ] && ok "y-stats (matches the Ab31 co2_wc ckpt): $YS" || echo "  WARN no Ab27/Ab31 chunks_train_co2_wc_mean_fd.pt found: y_mean/y_std will be recomputed from the CSV sample"
fi
if [ "$STAGE" = compare ]; then [ -s "$CKPT" ] || die "no trained ckpt at $CKPT (run --stage train first)"; ok "ckpt $CKPT"; fi
if [ "$STAGE" = all ] || [ "$STAGE" = compare ]; then
  CK="${UMA_CHECKPOINT:-}"; [ -n "$CK" ] && [ -f "$CK" ] || die "UMA_CHECKPOINT not a file ('$CK'); set it in .env"
  ok "UMA checkpoint=$CK"
  NR=0; [ -f "$BRIDGE/uma_relax/results.jsonl" ] && NR="$(grep -c '"status": "\(converged\|max_steps\)"' "$BRIDGE/uma_relax/results.jsonl" || true)"
  echo "  info $NR finished pre/ab31 UMA rows will be reused from $BRIDGE/uma_relax/results.jsonl (need $((2*N)) for no recompute)"
fi
find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
for nm in ab32_cache ab32_train ab32_cmp_cpu ab32_cmp_gpu; do
  j="$(find_job $nm)"; [ -z "$j" ] || die "$nm already queued/running ($j)"
done
ok "no conflicting ab32 job"

LOGD="$ROOT/$A32/logs"; mkdir -p "$LOGD"
mins() { IFS=: read -r h m _ <<<"$1"; local v=$(( 10#$h * 60 + 10#${m:-0} - 30 )); [ "$v" -gt 10 ] || v=10; echo "$v"; }
if [ "$GPU" -eq 1 ]; then
  DEV=cuda; RES_T="select=1:ncpus=8:ngpus=1:mem=64gb"; RES_C="select=1:ncpus=8:ngpus=1:mem=64gb"; CN=ab32_cmp_gpu; TN=ab32_train
else
  DEV=cpu;  RES_T="select=1:ncpus=16:mem=96gb";         RES_C="select=1:ncpus=16:mem=96gb";         CN=ab32_cmp_cpu; TN=ab32_train
fi
BASE="PIPELINE_ROOT=${PIPELINE_ROOT},AB32_DATA_ROOT=${DATA},AB32_TRAIN_CACHE=${TRAIN_CACHE},AB32_VAL_CACHE=${VAL_CACHE},AB32_CKPT=${CKPT},AB32_BRIDGE=${BRIDGE},AB32_N=${N},AB32_PASSES=${PASSES}"
[ -n "$YS" ] && BASE="$BASE,AB32_YSTATS=${YS}"
submit() {  # name stage resources walltime device extra_vars [depend]
  local name="$1" st="$2" res="$3" wall="$4" dev="$5" extra="$6" dep="${7:-}"
  local vars="$BASE,AB32_STAGE=$st,AB32_DEVICE=$dev,AB32_MINUTES=$(mins "$wall")${extra:+,$extra}"
  local opts=(-N "$name" -o "$LOGD/$name.log" -l "$res" -l "walltime=$wall" -v "$vars")
  [ -n "$dep" ] && opts+=(-W "depend=afterok:$dep")
  if [ "$DRY" -eq 1 ]; then echo "[dry-run] qsub ${opts[*]} $A32/pragya/ab32_stage.pbs" >&2; echo "DRYJOB_$st"
  else qsub "${opts[@]}" "$A32/pragya/ab32_stage.pbs"; fi
}
J_CACHE=""; J_TRAIN=""
if [ "$STAGE" = all ] || [ "$STAGE" = cache ]; then
  J_CACHE="$(submit ab32_cache cache "select=1:ncpus=8:mem=96gb" "$W_CACHE" cpu "AB32_CELLS=$CELLS,AB32_VAL_CELLS=$VAL_CELLS,AB32_CPC=$CPC")"
  echo "cache:   $J_CACHE"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
  J_TRAIN="$(submit "$TN" train "$RES_T" "$W_TRAIN" "$DEV" "AB32_EPOCHS=$EPOCHS,AB32_BATCH=$BATCH,AB32_SHIFT_SIGMA=$SHIFT,AB32_HALO_NOISE=$HALO_NOISE,AB32_SIGMA_LOCAL_MAX=$SIG_MAX,AB32_P_CLEAN=$P_CLEAN" "$J_CACHE")"
  echo "train:   $J_TRAIN"
fi
if [ "$STAGE" = all ] || [ "$STAGE" = compare ]; then
  J_CMP="$(submit "$CN" compare "$RES_C" "$W_CMP" "$DEV" "UMA_CKPT=${UMA_CHECKPOINT}" "$J_TRAIN")"
  echo "compare: $J_CMP"
fi
echo "watch:   qstat -u \$USER   (logs: $LOGD/ab32_*.log, appear when each job ends)"
echo "result:  $BRIDGE/uma_relax_ab32/ab32_vs_ab31_vs_pre.md   (+ $BRIDGE/ab32_seq_phys/results.json)"
echo "ckpt:    $CKPT   (Ab30/Ab31 checkpoints untouched)"
