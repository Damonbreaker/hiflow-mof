#!/usr/bin/env bash
# ARC co2_wc fix chain, CPU-ONLY (use while GPU nodes fail to start jobs, PBS Exit_status -3).
# NO generative retraining; goal1_cfm_noise.pt / goal2 AR / ablation_31_co2_wc_mean_fd/chunk_cfm.pt read-only.
#
#   fc_sur_oof   CPU  5-fold OOF RDF/pore MLP surrogate (skipped if a valid full-pool bundle exists;
#                     waits for a still-running fx_sur if there is one)
#   fc_asm_cpu   CPU  assemble (exact template | de novo PORMake | fallback) + Ab31 refine of the de novo
#                     rows ONLY on CPU + merge_refine (reuse finished template refine from the OLD final
#                     bridge) + clash relief over the merged set  -> assemble_bridge_co2_wc_final_v2
#   fc_eval_v2 / fc_eval_base / fc_e2e_v2 / fc_e2e_base   CPU evals
#   fc_rpt_v2    CPU  FINAL_REPORT.{json,md} -> results/final_co2_wc_e2e_v2
#
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_fix_cpu_co2_wc.sh --dry-run
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_fix_cpu_co2_wc.sh
set -eo pipefail

DRY=0
FINISH=0   # --finish: assemble + evals + surrogate already done; submit ONLY fc_e2e_v2, fc_e2e_base, fc_rpt_v2
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --finish) FINISH=1 ;;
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
A31=after_break/ablation_31_chunk_cfm
PY="${ABL30_PYTHON:-$JOINT_PYTHON}"
# surrogate joblib bundles reference module arc_cif_features; make it importable for load checks
export PYTHONPATH="$ROOT/$A30${PYTHONPATH:+:$PYTHONPATH}"
[ -x "$PY" ] || die "JOINT_PYTHON not executable: '$PY'"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

echo "=== Stage 0: preflight (CPU-only) ==="
ARC_ZIP=""
for c in "${ABL30_ARC_ZIP:-}" "$HOME/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip" "$PIPELINE_ROOT/../obj1/ARCMOF_20230516.zip"; do
  if [ -n "$c" ] && [ -f "$c" ]; then ARC_ZIP="$(readlink -f "$c")"; break; fi
done
[ -n "$ARC_ZIP" ] || die "ARCMOF_20230516.zip not found (export ABL30_ARC_ZIP)"
ok "ARC zip=$ARC_ZIP"

PRED_CFM="$ABL30_ROOT/results/pred_cfm_noise_${PROP}.csv"
BASE_PRED="$ABL30_ROOT/results/pred_translator_${PROP}.csv"
BRIDGE_BASE="$ABL30_ROOT/results/assemble_bridge_${PROP}"
BRIDGE_OLD="${FIX_OLD_BRIDGE:-$ABL30_ROOT/results/assemble_bridge_${PROP}_final}"
BRIDGE_V2="${FIX_BRIDGE:-$ABL30_ROOT/results/assemble_bridge_${PROP}_final_v2}"
RPT_OUT="${FIX_RPT_OUT:-$ABL30_ROOT/results/final_${PROP}_e2e_v2}"
SUR="${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}"
AB31_CKPT="$HYDRA/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt"
for f in "$PRED_CFM" "$BASE_PRED" "$BRIDGE_BASE/ab31_refine/results.json" "$BRIDGE_OLD/ab31_refine/results.json" \
         "$BRIDGE_OLD/assembly_log.csv" "$ABL30_TRAIN" "$AB31_CKPT"; do
  [ -s "$f" ] || die "missing input: $f"
done
ok "pred(final)=$PRED_CFM"
ok "old finished final bridge (template refine reused)=$BRIDGE_OLD"
ok "baseline bridge=$BRIDGE_BASE"
"$PY" "$A31/check_ckpt_prop.py" --ckpt "$AB31_CKPT" \
  --cache-json "$PIPELINE_ROOT/$A31/clouds/chunks_train_co2_wc_mean_fd.json" \
  --want-prop co2_wc_mean >/dev/null 2>&1 || die "Ab31 ckpt failed co2_wc validation: $AB31_CKPT"
ok "Ab31 ckpt (co2_wc, read-only)=$AB31_CKPT"
"$PY" -c "import sklearn, joblib, ase, scipy, torch" || die "need sklearn+joblib+ase+scipy+torch in $PY"
ok "sklearn/joblib/ase/scipy/torch in $PY"
for f in $A31/clash_relief.py $A30/merge_refine.py $A30/pragya/assemble_refine_cpu.pbs; do
  [ -f "$f" ] || die "$f not synced (run sync_staged.sh from the laptop)"
done
grep -q -- "--refine-only-denovo" $A30/assemble_and_refine.py || die "assemble_and_refine.py lacks --refine-only-denovo (sync)"
ok "CPU path files present"

PMPY="${ABL30_PORMAKE_PY:-$HOME/envs/pormake/bin/python}"
PM_ST="$("$PMPY" "$A30/pormake_denovo.py" --status 2>/dev/null | tail -n 1 || true)"
if echo "$PM_ST" | grep -q '"importable": true'; then
  ok "pormake ($PMPY): $PM_ST"
elif [ "${FIX_ALLOW_NO_PORMAKE:-0}" = "1" ]; then
  echo "  WARN pormake not importable in '$PMPY' -> novel recipes fall back to templates (blocker logged)"
  PMPY=""
else
  die "pormake not importable in '$PMPY' (FIX_ALLOW_NO_PORMAKE=1 to run template-only)"
fi

find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
# Leftovers from the GPU-design chain must be gone: a held fx_asm_ref/fx_eval_v2 would collide on the v2 dir.
for n in fx_asm_ref fx_eval_v2 fx_e2e_v2 fx_e2e_base fx_rpt gpu_test fc_sur_oof fc_asm_cpu fc_eval_v2 fc_eval_base fc_e2e_v2 fc_e2e_base fc_rpt_v2; do
  j="$(find_job "$n")"
  [ -z "$j" ] || die "job '$n' queued/running/held ($j) - qdel $j first"
done
if [ "$FINISH" -eq 0 ]; then
  [ -e "$BRIDGE_V2/ab31_refine/results.json" ] && die "$BRIDGE_V2 already has results.json (use --finish to only run e2e + report, or FIX_BRIDGE=...)"
else
  for f in "$BRIDGE_V2/ab31_refine/results.json" "$BRIDGE_V2/assembly_log.csv" "$BRIDGE_V2/eval_summary.json" "$BRIDGE_BASE/eval_summary.json"; do
    [ -s "$f" ] || die "--finish needs finished stage output: $f"
  done
  ok "--finish: v2 assemble/refine/eval and baseline eval outputs present"
fi
ok "no conflicting jobs; v2 bridge=$BRIDGE_V2"

SUR_ID_EXISTING="$(find_job fx_sur)"
SUR_SKIP=0
if [ -n "$SUR_ID_EXISTING" ]; then
  ok "fx_sur still running ($SUR_ID_EXISTING) -> evals depend on it"
elif [ -s "$SUR" ] && [ "${FIX_RETRAIN_SUR:-0}" != "1" ] && \
   "$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble' and b.get('n_train',0)>=30000" "$SUR" 2>/dev/null; then
  SUR_SKIP=1; ok "OOF surrogate exists (full pool) -> skip surrogate job: $SUR"
else
  ok "will train OOF surrogate -> $SUR (no valid full-pool bundle)"
fi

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
mkdir -p "$ROOT/$A30/logs"

if [ "$FINISH" -eq 1 ]; then
  [ "$SUR_SKIP" -eq 1 ] || die "--finish needs a valid OOF surrogate bundle at $SUR (load check failed; see above)"
  echo "=== FINISH: e2e (surrogate) + report only ==="
  E2V_ID="$(submit fc_e2e_v2 $A30/pragya/eval_e2e.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_EVAL_PROP=${SUR}")"
  E2B_ID="$(submit fc_e2e_base $A30/pragya/eval_e2e.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_BASE},ABL30_EVAL_PROP=${SUR}")"
  RPT_VARS="${BASE_VARS},RPT_BASE_BRIDGE=${BRIDGE_BASE},RPT_FINAL_BRIDGE=${BRIDGE_V2},RPT_BASE_PRED=${BASE_PRED},RPT_FINAL_PRED=${PRED_CFM},RPT_OUT=${RPT_OUT}"
  RPT_ID="$(submit fc_rpt_v2 $A30/pragya/final_report.pbs "$RPT_VARS" "$(join_dep "$E2V_ID" "$E2B_ID")")"
  echo "  e2e_v2=$E2V_ID e2e_base=$E2B_ID report=$RPT_ID"
  echo "=== FINISH CHAIN SUBMITTED$([ "$DRY" -eq 1 ] && echo ' (DRY-RUN)') ==="
  echo "  report: $RPT_OUT/FINAL_REPORT.md   watch: qstat -u \$USER ; tail -f $A30/logs/fc_e2e_v2.log"
  exit 0
fi

echo "=== S1 surrogate ==="
SUR_ID="$SUR_ID_EXISTING"
if [ -z "$SUR_ID" ] && [ "$SUR_SKIP" -eq 0 ]; then
  SUR_ID="$(submit fc_sur_oof $A30/pragya/arc_surrogate.pbs "${BASE_VARS},ABL30_SUR_MAX_TRAIN=0")"
fi
echo "  surrogate: ${SUR_ID:-reused}"

echo "=== S2 CPU assemble + de novo refine + merge + relief ==="
ASM_VARS="${BASE_VARS},ABL30_PRED_CSV=${PRED_CFM},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_OLD_BRIDGE=${BRIDGE_OLD},ABL30_AB31_CKPT=${AB31_CKPT},ABL30_AB31_STEPS=50"
[ -n "$PMPY" ] && ASM_VARS+=",ABL30_PORMAKE_PY=${PMPY}"
ASM_ID="$(submit fc_asm_cpu $A30/pragya/assemble_refine_cpu.pbs "$ASM_VARS")"
echo "  assemble_refine_cpu: $ASM_ID"

echo "=== S3 evals ==="
EV2_ID="$(submit fc_eval_v2 $A30/pragya/eval_assemble.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_PRED_CSV=${PRED_CFM}" "$ASM_ID")"
EVB_ID="$(submit fc_eval_base $A30/pragya/eval_assemble.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_BASE},ABL30_PRED_CSV=${BASE_PRED}")"
E2V_ID="$(submit fc_e2e_v2 $A30/pragya/eval_e2e.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_V2},ABL30_EVAL_PROP=${SUR}" "$(join_dep "$ASM_ID" "$SUR_ID")")"
E2B_ID="$(submit fc_e2e_base $A30/pragya/eval_e2e.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_BASE},ABL30_EVAL_PROP=${SUR}" "$SUR_ID")"
echo "  eval_v2=$EV2_ID eval_base=$EVB_ID e2e_v2=$E2V_ID e2e_base=$E2B_ID"

echo "=== S4 FINAL_REPORT ==="
RPT_VARS="${BASE_VARS},RPT_BASE_BRIDGE=${BRIDGE_BASE},RPT_FINAL_BRIDGE=${BRIDGE_V2},RPT_BASE_PRED=${BASE_PRED},RPT_FINAL_PRED=${PRED_CFM},RPT_OUT=${RPT_OUT}"
RPT_ID="$(submit fc_rpt_v2 $A30/pragya/final_report.pbs "$RPT_VARS" "$(join_dep "$EV2_ID" "$EVB_ID" "$E2V_ID" "$E2B_ID")")"
echo "  report: $RPT_ID"
echo
echo "=== CPU FIX CHAIN SUBMITTED$([ "$DRY" -eq 1 ] && echo ' (DRY-RUN, nothing queued)') ==="
echo "  outputs: $RPT_OUT/FINAL_REPORT.{json,md}   bridge: $BRIDGE_V2"
echo "  watch:   qstat -u \$USER ; tail -f $A30/logs/fc_asm_cpu.log"
