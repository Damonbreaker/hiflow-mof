#!/usr/bin/env bash
# Full-ARC novelty check + recipe-stage control (+ refreshed denovo_run_summary) on a finished bridge. CPU, ~minutes.
# One PBS job (rev_chk_cpu). Read-only on checkpoints / ab31_refine / uma_relax / shuffle_y_control.
#
#   bash $S/pragya/run_reviewer_checks.sh --bridge $S/results/assemble_bridge_co2_wc_ms3all_n64 --dry-run
#   bash $S/pragya/run_reviewer_checks.sh --bridge $S/results/assemble_bridge_co2_wc_ms3all_n64
# --candidates defaults to results/pred_cfm_noise_co2_wc_<TAG>_candidates.csv (TAG = bridge name after assemble_bridge_co2_wc_).
set -eo pipefail
DRY=0; BRIDGE_ARG=""; CANDS_ARG=""; SEEDS=5; BOOT=2000
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --candidates) CANDS_ARG="$2"; shift ;;
    --seeds) SEEDS="$2"; shift ;;
    --boot) BOOT="$2"; shift ;;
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
export PYTHONPATH="$ROOT/$A30${PYTHONPATH:+:$PYTHONPATH}"  # surrogate pickle imports arc_cif_features
[ -x "$PY" ] || die "python not executable: '$PY'"
[ -n "$BRIDGE_ARG" ] || die "--bridge DIR is required"
BRIDGE="$BRIDGE_ARG"; case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac
TAG="${BRIDGE##*/assemble_bridge_co2_wc_}"
CANDS="${CANDS_ARG:-$ABL30_ROOT/results/pred_cfm_noise_co2_wc_${TAG}_candidates.csv}"
case "$CANDS" in /*) ;; *) CANDS="$ROOT/$CANDS" ;; esac
SUR="${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}"
ZIP="${ABL30_ARC_ZIP:-$HOME/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip}"
GENSTATS="${CANDS%_candidates.csv}_gen_stats.json"

echo "=== preflight (CPU) ==="
for f in e2e_eval.csv assembly_log.csv pormake_denovo/denovo_results_all.jsonl; do [ -s "$BRIDGE/$f" ] || die "missing $BRIDGE/$f"; done
ok "bridge=$BRIDGE"
[ -s "$BRIDGE/pormake_denovo/precheck_results.jsonl" ] && ok "precheck_results.jsonl present" || echo "  warn no precheck_results.jsonl (buildable == built)"
[ -s "$CANDS" ] || die "candidates csv not found: $CANDS (pass --candidates)"
ok "candidates=$CANDS"
"$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble' and len(b['models'])>=5" "$SUR" \
  || die "surrogate not a 5-fold OOF bundle: $SUR"
ok "surrogate=$SUR"
for f in $A30/check_full_arc_novelty.py $A30/recipe_stage_control.py $A30/summarize_denovo_run.py $A30/eval_e2e_cifs.py $A30/pragya/reviewer_checks_cpu.pbs; do
  [ -f "$f" ] || die "$f not synced (run sync_staged.sh from the laptop)"
done
for f in train val test; do [ -s "after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_${f}.csv" ] || die "missing ARC label split: $f"; done
ok "scripts + ARC train/val/test labels present"
[ -f "$ZIP" ] && ok "ARC zip=$ZIP" || echo "  warn ARC zip not found ($ZIP): novelty falls back to the labelled splits only"
find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
j="$(find_job rev_chk_cpu)"; [ -z "$j" ] || die "rev_chk_cpu already queued/running ($j)"
ok "no conflicting rev_chk_cpu job (other running jobs are left alone)"

mkdir -p "$ROOT/$A30/logs"
LOG="$ROOT/$A30/logs/rev_chk_cpu.log"
VARS="PIPELINE_ROOT=${PIPELINE_ROOT},ABL30_PYTHON=${PY},RC_BRIDGE=${BRIDGE},RC_CANDS=${CANDS},RC_SUR=${SUR},RC_ZIP=${ZIP},RC_SEEDS=${SEEDS},RC_BOOT=${BOOT}"
[ -s "$GENSTATS" ] && VARS="$VARS,RC_GEN_STATS=${GENSTATS}"
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub -N rev_chk_cpu -o $LOG -v \"$VARS\" $A30/pragya/reviewer_checks_cpu.pbs"
else
  qsub -N rev_chk_cpu -o "$LOG" -v "$VARS" "$A30/pragya/reviewer_checks_cpu.pbs"
  echo "watch:   qstat -u \$USER ; tail -f $LOG"
  echo "results: cat $BRIDGE/full_arc_novelty.md $BRIDGE/recipe_stage_control.md"
fi
