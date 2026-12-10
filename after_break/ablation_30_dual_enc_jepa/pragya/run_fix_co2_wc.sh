#!/usr/bin/env bash
# ARC co2_wc fix chain (run on Pragya login node; submits PBS only). NO generative retraining:
# goal1_cfm_noise.pt, goal2 AR and ablation_31_co2_wc_mean_fd/chunk_cfm.pt are read-only inputs.
#
#   S1 fx_sur       CPU  5-fold OOF RDF/pore MLP surrogate (skipped if a valid OOF bundle exists)
#   S2 fx_asm_ref   GPU  assemble (exact template | de novo PORMake for novel recipes | fallback template)
#                        + Ab31 refine --clash-relief  -> results/assemble_bridge_co2_wc_final_v2
#   S3 fx_eval_v2 / fx_eval_base   CPU eval_assemble_bridge (ckpt read from results.json)
#      fx_e2e_v2  / fx_e2e_base    CPU eval_e2e_cifs (OOF surrogate, baselines, refine_effect)
#   S4 fx_rpt       CPU  FINAL_REPORT.{json,md} -> results/final_co2_wc_e2e_v2
#
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_fix_co2_wc.sh --dry-run
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_fix_co2_wc.sh
# env: ABL30_PORMAKE_PY (default $HOME/envs/pormake/bin/python), FIX_RETRAIN_SUR=1, FIX_ALLOW_NO_PORMAKE=1
set -eo pipefail

DRY=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    *) echo "unknown arg: $a" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT}"
die() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
ok()  { echo "  ok   $*"; }

source pragya/common_env.sh >/dev/null
source after_break/ablation_30_dual_enc_jepa/pragya/env_staged.sh >/dev/null

PROP=co2_wc
A30=after_break/ablation_30_dual_enc_jepa
PY="${ABL30_PYTHON:-$JOINT_PYTHON}"
[ -x "$PY" ] || die "JOINT_PYTHON not executable: '$PY'"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

echo "=== Stage 0: preflight ==="
ARC_ZIP=""
for c in "${ABL30_ARC_ZIP:-}" "$HOME/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip" "$PIPELINE_ROOT/../obj1/ARCMOF_20230516.zip"; do
  if [ -n "$c" ] && [ -f "$c" ]; then ARC_ZIP="$(readlink -f "$c")"; break; fi
done
[ -n "$ARC_ZIP" ] || die "ARCMOF_20230516.zip not found (export ABL30_ARC_ZIP)"
ok "ARC zip=$ARC_ZIP"

PRED_CFM="$ABL30_ROOT/results/pred_cfm_noise_${PROP}.csv"
BASE_PRED="$ABL30_ROOT/results/pred_translator_${PROP}.csv"
BRIDGE_BASE="$ABL30_ROOT/results/assemble_bridge_${PROP}"
BRIDGE_V2="${FIX_BRIDGE:-$ABL30_ROOT/results/assemble_bridge_${PROP}_final_v2}"
RPT_OUT="${FIX_RPT_OUT:-$ABL30_ROOT/results/final_${PROP}_e2e_v2}"
SUR="${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}"
AB31_CKPT="$HYDRA/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt"
for f in "$PRED_CFM" "$BASE_PRED" "$BRIDGE_BASE/ab31_refine/results.json" "$ABL30_TRAIN"; do
  [ -s "$f" ] || die "missing input: $f"
done
ok "pred(final)=$PRED_CFM"
ok "baseline bridge=$BRIDGE_BASE"

"$PY" after_break/ablation_31_chunk_cfm/check_ckpt_prop.py --ckpt "$AB31_CKPT" \
  --cache-json "$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm/clouds/chunks_train_co2_wc_mean_fd.json" \
  --want-prop co2_wc_mean >/dev/null 2>&1 || die "Ab31 ckpt failed co2_wc validation: $AB31_CKPT"
ok "Ab31 ckpt (co2_wc, read-only)=$AB31_CKPT"
"$PY" -c "import sklearn, joblib, ase, scipy" || die "need sklearn+joblib+ase+scipy in $PY"
ok "sklearn/joblib/ase/scipy in $PY"
[ -f after_break/ablation_31_chunk_cfm/clash_relief.py ] || die "clash_relief.py not synced"
grep -q -- "--clash-relief" after_break/ablation_31_chunk_cfm/refine.py || die "refine.py lacks --clash-relief (sync ablation_31)"

PMPY="${ABL30_PORMAKE_PY:-$HOME/envs/pormake/bin/python}"
PM_ST="$("$PMPY" "$A30/pormake_denovo.py" --status 2>/dev/null | tail -n 1 || true)"
if echo "$PM_ST" | grep -q '"importable": true'; then
  ok "pormake ($PMPY): $PM_ST"
elif [ "${FIX_ALLOW_NO_PORMAKE:-0}" = "1" ]; then
  echo "  WARN pormake not importable in '$PMPY' -> novel recipes fall back to templates (blocker logged)"
  PMPY=""
else
  die "pormake not importable in '$PMPY'. Install once on the login node:
      $PY -m venv \$HOME/envs/pormake && \$HOME/envs/pormake/bin/pip install pormake threadpoolctl
    (or FIX_ALLOW_NO_PORMAKE=1 to run template-only)"
fi

SUR_SKIP=0
if [ -s "$SUR" ] && [ "${FIX_RETRAIN_SUR:-0}" != "1" ] && \
   "$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble' and b.get('n_train',0)>=30000" "$SUR" 2>/dev/null; then
  SUR_SKIP=1; ok "OOF surrogate exists (full pool) -> skip S1: $SUR"
else
  ok "S1 will train OOF surrogate -> $SUR (existing file is legacy/partial or FIX_RETRAIN_SUR=1)"
fi

find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
for n in ab30_arc_sur ab30_eval_e2e fx_sur fx_asm_ref fx_e2e_v2 fx_e2e_base fx_rpt; do
  j="$(find_job "$n")"
  [ -z "$j" ] || die "job '$n' queued/running ($j) - stale design or duplicate; qdel $j first"
done
[ -e "$BRIDGE_V2/ab31_refine/results.json" ] && die "$BRIDGE_V2 already has results.json (set FIX_BRIDGE=... or move it)"
ok "no conflicting jobs; v2 bridge=$BRIDGE_V2"

BASE_VARS="ABL30_PROP=${PROP},PIPELINE_ROOT=${PIPELINE_ROOT},ABL30_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_TRAIN=${ABL30_TRAIN},ABL30_ARC_ZIP=${ARC_ZIP},ABL30_CKPT_DIR=${ABL30_CKPT_DIR},ABL30_SURROGATE=${SUR}"
submit() {  # name script vars [dep]
  local name="$1" script="$2" vars="$3" dep="${4:-}"
  local depargs=()
  [ -n "$dep" ] && depargs=(-W "depend=afterok:${dep}")
  local log="$ROOT/$A30/logs/${name}.log"
  if [ "$DRY" -eq 1 ]; then
    echo "  [dry-run] qsub -N $name -o $log ${depargs[*]:-} -v \"$vars\" $script" >&2
    echo "DRY_$name"; return
  fi
  qsub -N "$name" -o "$log" -v "$vars" "${depargs[@]}" "$script"
}
join_dep() { local out=""; for x in "$@"; do [ -n "$x" ] && out="${out:+$out:}$x"; done; echo "$out"; }

echo "=== S1 surrogate ==="
SUR_ID=""
[ "$SUR_SKIP" -eq 1 ] || SUR_ID="$(submit fx_sur $A30/pragya/arc_surrogate.pbs "${BASE_VARS},ABL30_SUR_MAX_TRAIN=0")"
echo "  surrogate: ${SUR_ID:-reused}"

echo "=== S2 assemble (de novo PORMake) + Ab31 refine --clash-relief ==="
ASM_VARS="${BASE_VARS},ABL30_PRED_CSV=${PRED_CFM},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_RUN_AB31=1,ABL30_AB31_CKPT=${AB31_CKPT},ABL30_LATTICE_MODE=inherit,ABL30_DEDUP_RECIPES=1,ABL30_ASSEMBLE_MODE=auto,ABL30_AB31_STEPS=50,ABL30_CLASH_RELIEF=1,ABL30_EVAL_PROP=,ABL31_PROP=co2_wc_mean,ABL31_NAME=co2_wc_mean_fd,ABL31_TAG=ablation_31_co2_wc_mean_fd"
[ -n "$PMPY" ] && ASM_VARS+=",ABL30_PORMAKE_PY=${PMPY}"
ASM_ID="$(submit fx_asm_ref $A30/pragya/assemble_refine.pbs "$ASM_VARS")"
echo "  assemble_refine: $ASM_ID"

echo "=== S3 evals ==="
EV2_ID="$(submit fx_eval_v2 $A30/pragya/eval_assemble.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_PRED_CSV=${PRED_CFM}" "$ASM_ID")"
EVB_ID="$(submit fx_eval_base $A30/pragya/eval_assemble.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_BASE},ABL30_PRED_CSV=${BASE_PRED}")"
E2V_ID="$(submit fx_e2e_v2 $A30/pragya/eval_e2e.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_EVAL_PROP=${SUR}" "$(join_dep "$ASM_ID" "$SUR_ID")")"
E2B_ID="$(submit fx_e2e_base $A30/pragya/eval_e2e.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_BASE},ABL30_EVAL_PROP=${SUR}" "$SUR_ID")"
echo "  eval_v2=$EV2_ID eval_base=$EVB_ID e2e_v2=$E2V_ID e2e_base=$E2B_ID"

echo "=== S4 FINAL_REPORT ==="
RPT_VARS="${BASE_VARS},RPT_BASE_BRIDGE=${BRIDGE_BASE},RPT_FINAL_BRIDGE=${BRIDGE_V2},RPT_BASE_PRED=${BASE_PRED},RPT_FINAL_PRED=${PRED_CFM},RPT_OUT=${RPT_OUT}"
RPT_ID="$(submit fx_rpt $A30/pragya/final_report.pbs "$RPT_VARS" "$(join_dep "$EV2_ID" "$EVB_ID" "$E2V_ID" "$E2B_ID")")"
echo "  report: $RPT_ID"
echo
echo "=== FIX CHAIN SUBMITTED$([ "$DRY" -eq 1 ] && echo ' (DRY-RUN, nothing queued)') ==="
echo "  outputs: $RPT_OUT/FINAL_REPORT.{json,md}   bridge: $BRIDGE_V2"
echo "  watch:   qstat -u \$USER ; tail -f $A30/logs/fx_asm_ref.log"
