#!/usr/bin/env bash
# Publication results package (tables + 300 DPI figures + showcase CIFs/HTML).
# CPU PBS job. Never retrains goal1_cfm_noise.pt / goal2.pt / seq_phys_cfm.pt.
#
#   bash after_break/paper_artifacts/pragya/run_paper_package.sh --bridge $B --dry-run
#   bash after_break/paper_artifacts/pragya/run_paper_package.sh --bridge $B
#
# Flags:
#   --bridge DIR           ms3all_n64 bridge (required)
#   --bridge-v2 DIR        optional v2 bridge for Table 1
#   --bridge-msq500 DIR    optional msq500 bridge for Table 1
#   --candidates CSV       ms3all candidates (default: sibling pred_*_candidates.csv)
#   --no-controls          skip recipe_stage_control + strict_novel re-run
#   --no-ab32-distinct     skip Ab32 refine on 524 strict-novel distinct recipes
#   --ab32-all-distinct    also/instead refine all ~1167 distinct recipes
#   --out DIR              default after_break/paper_artifacts
set -eo pipefail
DRY=0; BRIDGE_ARG=""; V2=""; MSQ=""; CANDS=""; OUT_ARG=""
CTRL=1; AB32D=1; AB32ALL=0; WORKERS=8; WALL="48:00:00"
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --bridge) BRIDGE_ARG="$2"; shift ;;
    --bridge-v2) V2="$2"; shift ;;
    --bridge-msq500) MSQ="$2"; shift ;;
    --candidates) CANDS="$2"; shift ;;
    --out) OUT_ARG="$2"; shift ;;
    --no-controls) CTRL=0 ;;
    --no-ab32-distinct) AB32D=0 ;;
    --ab32-all-distinct) AB32ALL=1 ;;
    --workers) WORKERS="$2"; shift ;;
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
PA=after_break/paper_artifacts
A30=after_break/ablation_30_dual_enc_jepa
A32=after_break/ablation_32_seq_phys_chunk_cfm
export PYTHONPATH="$ROOT/$A30:$ROOT/$PA${PYTHONPATH:+:$PYTHONPATH}"
PY="${PAPER_PYTHON:-${ABL30_PYTHON:-$JOINT_PYTHON}}"
[ -x "$PY" ] || die "python not executable: $PY"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

[ -n "$BRIDGE_ARG" ] || die "--bridge DIR is required"
BRIDGE="$BRIDGE_ARG"; case "$BRIDGE" in /*) ;; *) BRIDGE="$ROOT/$BRIDGE" ;; esac
OUT="${OUT_ARG:-$ROOT/$PA}"; case "$OUT" in /*) ;; *) OUT="$ROOT/$OUT" ;; esac
CKPT="${PAPER_AB32_CKPT:-$HYDRA/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt}"
SUR="${PAPER_EVAL_PROP:-${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}}"
if [ -z "$CANDS" ]; then
  for c in "$BRIDGE/../pred_cfm_noise_co2_wc_ms3all_n64_candidates.csv" \
           "$ROOT/$A30/results/pred_cfm_noise_co2_wc_ms3all_n64_candidates.csv"; do
    [ -s "$c" ] && { CANDS="$c"; break; }
  done
fi

echo "=== preflight (paper package) ==="
for f in gather_paper_artifacts.py visualize_test_inference.py viz_crystal.py pragya/run_paper_package.pbs; do
  [ -f "$PA/$f" ] || die "$PA/$f not synced"
done
for f in recipe_stage_control.py eval_strict_novel_subset.py eval_e2e_cifs.py check_full_arc_novelty.py arc_cif_features.py; do
  [ -f "$A30/$f" ] || die "$A30/$f missing"
done
[ -f "$A32/refine_sequential.py" ] || die "Ab32 refine_sequential.py missing"
ok "scripts present"
[ -s "$BRIDGE/assembly_log.csv" ] && [ -s "$BRIDGE/e2e_eval.csv" ] || die "bridge incomplete: $BRIDGE"
ok "bridge=$BRIDGE"
[ -s "$CKPT" ] || die "missing Ab32 ckpt $CKPT"
case "$CKPT" in *chunk_cfm.pt*|*/ablation_31/*) die "refusing Ab31 ckpt $CKPT" ;; esac
ok "Ab32 ckpt (read-only)=$CKPT"
[ -s "$SUR" ] || die "missing surrogate $SUR"
"$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble'; print('  ok   surrogate models:', len(b['models']))" "$SUR" \
  || die "surrogate not loadable (is PYTHONPATH set for arc_cif_features?): $SUR"
[ "$CTRL" -eq 1 ] && { [ -n "$CANDS" ] && [ -s "$CANDS" ] || die "--rerun-controls needs candidates CSV (set --candidates)"; ok "candidates=$CANDS"; }
[ -s "$BRIDGE/full_arc_novelty_recipes.csv" ] && ok "novelty table" || echo "  WARN no full_arc_novelty_recipes.csv"

find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
j="$(find_job paper_pkg)"; [ -z "$j" ] || die "paper_pkg already queued/running ($j)"
ok "no conflicting paper_pkg job; out=$OUT"

LOGD="$ROOT/$PA/logs"; mkdir -p "$LOGD"
abs() { case "$1" in /*) echo "$1";; *) echo "$ROOT/$1";; esac; }
VARS="PIPELINE_ROOT=${PIPELINE_ROOT},PAPER_BRIDGE_MS3ALL=${BRIDGE},PAPER_OUT=${OUT},PAPER_EVAL_PROP=${SUR},PAPER_AB32_CKPT=${CKPT},PAPER_WORKERS=${WORKERS},PAPER_RERUN_CONTROLS=${CTRL},PAPER_AB32_DISTINCT=${AB32D},PAPER_AB32_ALL_DISTINCT=${AB32ALL},PAPER_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_CKPT_DIR=${ABL30_CKPT_DIR}"
[ -n "$CANDS" ] && VARS="$VARS,PAPER_CANDIDATES=$(abs "$CANDS")"
[ -n "$V2" ] && VARS="$VARS,PAPER_BRIDGE_V2=$(abs "$V2")"
[ -n "$MSQ" ] && VARS="$VARS,PAPER_BRIDGE_MSQ500=$(abs "$MSQ")"
LOG="$LOGD/paper_pkg.log"
if [ "$DRY" -eq 1 ]; then
  echo "[dry-run] qsub -N paper_pkg -o $LOG -l select=1:ncpus=${WORKERS}:mem=96gb -l walltime=$WALL -v \"$VARS\" $PA/pragya/run_paper_package.pbs"
else
  qsub -N paper_pkg -o "$LOG" -l "select=1:ncpus=${WORKERS}:mem=96gb" -l "walltime=$WALL" -v "$VARS" \
    "$PA/pragya/run_paper_package.pbs"
  echo "watch:  qstat -u \$USER"
  echo "result: $OUT/tables/  $OUT/figures/  $OUT/showcase_3d_viewer.html"
fi
