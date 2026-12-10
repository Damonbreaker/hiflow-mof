#!/usr/bin/env bash
# Shuffled-y* control on the de novo structures of an existing bridge (default: the v2 final bridge, 169 de novo).
# CPU only; Ab31 co2_wc checkpoint and surrogate are read-only. One PBS job (sh_ctrl_cpu).
#
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_shuffle_control.sh --dry-run
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_shuffle_control.sh [--bridge DIR] [--shuffles 2] [--out DIR]
set -eo pipefail
DRY=0; BRIDGE_ARG=""; SHUF=2; OUT_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --shuffles) SHUF="$2"; shift ;;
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
A31=after_break/ablation_31_chunk_cfm
PY="${ABL30_PYTHON:-$JOINT_PYTHON}"
export PYTHONPATH="$ROOT/$A30${PYTHONPATH:+:$PYTHONPATH}"
[ -x "$PY" ] || die "JOINT_PYTHON not executable: '$PY'"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

BRIDGE="${BRIDGE_ARG:-$ABL30_ROOT/results/assemble_bridge_co2_wc_final_v2}"
SUR="${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}"
AB31_CKPT="$HYDRA/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt"
OUT="${OUT_ARG:-$BRIDGE/shuffle_y_control}"

echo "=== preflight (CPU) ==="
[ -s "$BRIDGE/ab31_queries_denovo.csv" ] || [ -s "$BRIDGE/ab31_queries.csv" ] || die "no ab31_queries*.csv in $BRIDGE"
[ -s "$BRIDGE/assembly_log.csv" ] || die "no assembly_log.csv in $BRIDGE"
ok "bridge=$BRIDGE"
[ -s "$AB31_CKPT" ] || die "missing Ab31 ckpt $AB31_CKPT"
"$PY" "$A31/check_ckpt_prop.py" --ckpt "$AB31_CKPT" \
  --cache-json "$PIPELINE_ROOT/$A31/clouds/chunks_train_co2_wc_mean_fd.json" \
  --want-prop co2_wc_mean >/dev/null 2>&1 || die "Ab31 ckpt failed co2_wc validation"
ok "Ab31 ckpt (co2_wc, read-only)=$AB31_CKPT"
"$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble'; print('  ok   surrogate models:', len(b['models']), 'n_train', b.get('n_train'))" "$SUR" \
  || die "surrogate not a loadable OOF bundle: $SUR"
for f in $A30/shuffle_y_control.py $A30/eval_e2e_cifs.py $A31/refine.py $A30/pragya/shuffle_control_cpu.pbs; do
  [ -f "$f" ] || die "$f not synced (run sync_staged.sh from the laptop)"
done
grep -q -- "--seed" $A31/refine.py || die "ablation_31 refine.py lacks --seed (sync)"
ok "scripts present"
find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
j="$(find_job sh_ctrl_cpu)"; [ -z "$j" ] || die "sh_ctrl_cpu already queued/running ($j)"
[ -e "$OUT/shuffle_y_control.json" ] && die "$OUT/shuffle_y_control.json exists (use --out NEW_DIR)"
ok "no conflicting job; out=$OUT"

mkdir -p "$ROOT/$A30/logs"
VARS="PIPELINE_ROOT=${PIPELINE_ROOT},ABL30_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_ASSEMBLE_OUT=${BRIDGE},ABL30_AB31_CKPT=${AB31_CKPT},ABL30_EVAL_PROP=${SUR},ABL30_CTRL_OUT=${OUT},ABL30_CTRL_SHUFFLES=${SHUF}"
LOG="$ROOT/$A30/logs/sh_ctrl_cpu.log"
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub -N sh_ctrl_cpu -o $LOG -v \"$VARS\" $A30/pragya/shuffle_control_cpu.pbs"
else
  qsub -N sh_ctrl_cpu -o "$LOG" -v "$VARS" "$A30/pragya/shuffle_control_cpu.pbs"
  echo "watch:  qstat -u \$USER ; tail -f $LOG"
  echo "result: $OUT/shuffle_y_control.md"
fi
