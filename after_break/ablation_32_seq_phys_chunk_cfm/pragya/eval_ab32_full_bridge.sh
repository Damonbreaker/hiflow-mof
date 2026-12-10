#!/usr/bin/env bash
# Full-bridge Ab32 eval on assemble_bridge_co2_wc_ms3all_n64 (all ~4,331 de novo PORMake CIFs).
# CPU only, 8 refine shards, no clash relief, Ab32/Ab31/Ab30 checkpoints read-only.
#
# Writes:
#   <bridge>/ab32_refine/                  refined CIFs + results.json
#   <bridge>/ab32_full_bridge_summary.md   valid-CIF rates + OOF surrogate MAE/r
#   <bridge>/ab32_full_bridge_summary.json
#   <bridge>/ab32_full_bridge_rows.csv
#
#   bash $S/pragya/eval_ab32_full_bridge.sh --bridge $B --dry-run
#   bash $S/pragya/eval_ab32_full_bridge.sh --bridge $B
set -eo pipefail
DRY=0; BRIDGE_ARG=""; WORKERS=8; PASSES=1; STEPS=50; WALL="48:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --workers) WORKERS="$2"; shift ;;
    --passes) PASSES="$2"; shift ;;
    --steps) STEPS="$2"; shift ;;
    --walltime) WALL="$2"; shift ;;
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
A32=after_break/ablation_32_seq_phys_chunk_cfm
A30=after_break/ablation_30_dual_enc_jepa
export PYTHONPATH="$ROOT/$A30${PYTHONPATH:+:$PYTHONPATH}"  # surrogate pickle imports arc_cif_features
PY="${AB32_PYTHON:-${ABL30_PYTHON:-$JOINT_PYTHON}}"
[ -x "$PY" ] || die "python not executable: '$PY'"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

[ -n "$BRIDGE_ARG" ] || die "--bridge DIR is required"
BRIDGE="$BRIDGE_ARG"; case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac
CKPT="${AB32_CKPT:-$HYDRA/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt}"
SUR="${AB32_EVAL_PROP:-${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}}"

echo "=== preflight (CPU full-bridge Ab32) ==="
for f in eval_ab32_full_bridge.py refine_sequential.py seq_flow.py halo.py pragya/eval_ab32_full_bridge.pbs; do
  [ -f "$A32/$f" ] || die "$A32/$f not synced"
done
for f in eval_e2e_cifs.py check_full_arc_novelty.py arc_cif_features.py; do
  [ -f "$A30/$f" ] || die "$A30/$f missing (read-only helpers)"
done
ok "scripts present"
[ -s "$BRIDGE/assembly_log.csv" ] && [ -s "$BRIDGE/ab31_refine/results.json" ] \
  || die "$BRIDGE is not a finished bridge"
ok "bridge=$BRIDGE"
[ -s "$CKPT" ] || die "missing Ab32 ckpt $CKPT (train Ab32 first; do NOT point at Ab31 chunk_cfm.pt)"
case "$CKPT" in *chunk_cfm.pt*|*/ablation_31/*) die "refusing Ab31 ckpt $CKPT" ;; esac
ok "Ab32 ckpt (read-only)=$CKPT"
[ -s "$SUR" ] || die "missing OOF surrogate $SUR"
"$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble'; print('  ok   surrogate models:', len(b['models']))" "$SUR" \
  || die "surrogate not a loadable OOF bundle: $SUR"
[ -s "$BRIDGE/full_arc_novelty_recipes.csv" ] \
  && ok "strict-novelty table present" \
  || echo "  WARN no full_arc_novelty_recipes.csv (strict-novel block will be skipped; run reviewer checks first)"
[ -s "$BRIDGE/e2e_eval.csv" ] && ok "e2e_eval.csv present" || echo "  WARN no e2e_eval.csv (denovo set taken from ab31_refine ∩ assembly_log)"

find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
j="$(find_job ab32_full_br)"; [ -z "$j" ] || die "ab32_full_br already queued/running ($j)"
ok "no conflicting ab32_full_br job"

LOGD="$ROOT/$A32/logs"; mkdir -p "$LOGD"
VARS="PIPELINE_ROOT=${PIPELINE_ROOT},AB32_BRIDGE=${BRIDGE},AB32_CKPT=${CKPT},AB32_EVAL_PROP=${SUR},AB32_WORKERS=${WORKERS},AB32_PASSES=${PASSES},AB32_STEPS=${STEPS},AB32_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_CKPT_DIR=${ABL30_CKPT_DIR}"
LOG="$LOGD/ab32_full_br.log"
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub -N ab32_full_br -o $LOG -l select=1:ncpus=${WORKERS}:mem=96gb -l walltime=$WALL -v \"$VARS\" $A32/pragya/eval_ab32_full_bridge.pbs"
else
  qsub -N ab32_full_br -o "$LOG" -l "select=1:ncpus=${WORKERS}:mem=96gb" -l "walltime=$WALL" -v "$VARS" \
    "$A32/pragya/eval_ab32_full_bridge.pbs"
  echo "watch:  qstat -u \$USER ; # log appears when the job ends: $LOG"
  echo "result: $BRIDGE/ab32_full_bridge_summary.md"
  echo "refine: $BRIDGE/ab32_refine/"
fi
