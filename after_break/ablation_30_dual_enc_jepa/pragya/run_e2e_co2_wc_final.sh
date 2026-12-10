#!/usr/bin/env bash
# FINAL ARC co2_wc e2e launcher (run on Pragya login node; submits PBS only, no GPU work here).
#
#   Stage 0  preflight (no qsub until every check passes)
#   Stage 1  Ab30 Goal1 CFM start_mode=noise  (train)            afterok → Stage 2
#   Stage 2  Ab30 generate → pred_cfm_noise_co2_wc.csv            afterok → diag, Stage 3
#            + diagnose_pred_csv (CPU)
#   Stage 3  PORMake assemble + Ab31 refine (co2_wc ckpt ONLY)    afterok → Stage 4
#            → results/assemble_bridge_co2_wc_final
#   Stage 4  eval_assemble_bridge (final + baseline)              afterok → report
#            → FINAL_REPORT.json / FINAL_REPORT.md
#
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_e2e_co2_wc_final.sh            # submit chain
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_e2e_co2_wc_final.sh --dry-run  # preflight + print qsubs only
#   bash after_break/ablation_30_dual_enc_jepa/pragya/run_e2e_co2_wc_final.sh --force    # retrain Goal1 even if valid; allow duplicate job names
#
# Epoch budget (env overridable): FINAL_G1_EPOCHS=500 FINAL_G1_PATIENCE=100 FINAL_AB31_EPOCHS=200
set -eo pipefail

DRY=0
FORCE=0
for a in "$@"; do
  case "$a" in
    --dry-run) DRY=1 ;;
    --force) FORCE=1 ;;
    *) echo "unknown arg: $a" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
export PIPELINE_ROOT="${PIPELINE_ROOT:-$ROOT}"

die() { echo "PREFLIGHT FAIL: $*" >&2; exit 1; }
ok()  { echo "  ok   $*"; }

[ -f pragya/common_env.sh ] || die "pragya/common_env.sh missing under $ROOT"
# shellcheck disable=SC1091
source pragya/common_env.sh >/dev/null
# shellcheck disable=SC1091
source after_break/ablation_30_dual_enc_jepa/pragya/env_staged.sh >/dev/null

# ---------- epoch / walltime plan ----------
G1_EPOCHS="${FINAL_G1_EPOCHS:-500}"
G1_PATIENCE="${FINAL_G1_PATIENCE:-100}"
AB31_EPOCHS="${FINAL_AB31_EPOCHS:-200}"
PROP=co2_wc
AB31_PROP=co2_wc_mean
AB31_NAME=co2_wc_mean_fd
AB31_TAG=ablation_31_co2_wc_mean_fd

# ---------- Stage 0: preflight ----------
echo "=== Stage 0: preflight (ROOT=$ROOT) ==="
[ -d "$PIPELINE_ROOT/after_break/ablation_30_dual_enc_jepa" ] || die "PIPELINE_ROOT invalid: $PIPELINE_ROOT"
ok "PIPELINE_ROOT=$PIPELINE_ROOT"

PY="${ABL30_PYTHON:-$JOINT_PYTHON}"
[ -n "$PY" ] && [ -x "$PY" ] || die "JOINT_PYTHON not executable: '$PY'"
ok "python=$PY"

ARC_ZIP=""
for c in "${ABL30_ARC_ZIP:-}" "$HOME/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip" "$PIPELINE_ROOT/../obj1/ARCMOF_20230516.zip"; do
  if [ -n "$c" ] && [ -f "$c" ]; then ARC_ZIP="$(readlink -f "$c")"; break; fi
done
[ -n "$ARC_ZIP" ] || die "ARCMOF_20230516.zip not found — export ABL30_ARC_ZIP=/abs/path/ARCMOF_20230516.zip"
ok "ARC zip=$ARC_ZIP"

HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"
# Goal2 must be the AR checkpoint (has recipe_tok), NOT the old 3-head $ABL30_CKPT_DIR/goal2.pt
G2="${FINAL_GOAL2:-$HYDRA/singlerun/ablation_30_${PROP}_goal2_ar/goal2.pt}"
export ABL30_GOAL2="$G2"
G2_DIR="$(dirname "$G2")"
[ -s "$G2_DIR/vocab.json" ] && export ABL30_VOCAB="$G2_DIR/vocab.json"
for f in "$G2" "$ABL30_VOCAB" "$ABL30_PAIRS" "$ABL30_PAIRS_VAL" "$ABL30_TEST" "$ABL30_TRAIN"; do
  [ -s "$f" ] || die "missing input: $f (Goal2 AR expected at $G2; override with FINAL_GOAL2=/abs/path)"
done
"$PY" - "$G2" <<'PY' || die "Goal2 AR ckpt invalid: $G2 (need recipe_tok; expected .../ablation_30_co2_wc_goal2_ar/goal2.pt)"
import os, sys, torch
root = os.environ["PIPELINE_ROOT"]
sys.path[:0] = [root + "/after_break/ablation_30_dual_enc_jepa",
                root + "/after_break/ablation_29_arc_moformer_jepa"]
p = sys.argv[1]
blob = torch.load(p, map_location="cpu", weights_only=False)
assert "recipe_tok" in blob, f"no recipe_tok in {p}; keys={list(blob)[:8]}"
from staged_models import Goal2AR
m = Goal2AR.load(p, map_location="cpu")   # strict state_dict load
print("  goal2 AR ok: recipe_vocab=%d" % m.recipe_tok.vocab_size)
PY
ok "Goal2 AR ckpt loads (recipe_tok present): $G2"
ok "vocab=$ABL30_VOCAB"

BASE_PRED="$ABL30_ROOT/results/pred_translator_${PROP}.csv"
PRED_CFM="$ABL30_ROOT/results/pred_cfm_noise_${PROP}.csv"
BRIDGE_BASE="$ABL30_ROOT/results/assemble_bridge_${PROP}"
BRIDGE_FINAL="$ABL30_ROOT/results/assemble_bridge_${PROP}_final"
RPT_OUT="$ABL30_ROOT/results/final_${PROP}_e2e"
G1="$ABL30_CKPT_DIR/goal1_cfm_noise.pt"
G1_JSON="${G1%.pt}.json"
[ -s "$BASE_PRED" ] || die "baseline pred missing: $BASE_PRED"
ok "baseline pred=$BASE_PRED"

# Baseline refine must be complete (eval + report depend on it). Auto-restore the one
# case we created by mistake: a *_partial_* dir holding the finished results.json.
if [ ! -s "$BRIDGE_BASE/ab31_refine/results.json" ]; then
  mapfile -t PARTIAL < <(ls -d "$BRIDGE_BASE"/ab31_refine_partial_* 2>/dev/null || true)
  if [ "${#PARTIAL[@]}" -eq 1 ] && [ -s "${PARTIAL[0]}/results.json" ] && [ ! -e "$BRIDGE_BASE/ab31_refine" ]; then
    mv "${PARTIAL[0]}" "$BRIDGE_BASE/ab31_refine"
    echo "  fix  restored ${PARTIAL[0]} -> $BRIDGE_BASE/ab31_refine"
  else
    die "baseline ab31_refine/results.json missing (see $BRIDGE_BASE; partial dirs: ${PARTIAL[*]:-none})"
  fi
fi
ok "baseline ab31_refine/results.json present"

# Ab31 ckpt — co2_wc only. Validate by path, prop tag, and y-scale vs ARC cache.
AB31_CKPT="$HYDRA/singlerun/${AB31_TAG}/chunk_cfm.pt"
AB31_CACHE_JSON="$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm/clouds/chunks_train_${AB31_NAME}.json"
AB31_CACHE_PT="$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm/clouds/chunks_train_${AB31_NAME}.pt"
AB31_VAL_PT="$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm/clouds/chunks_val_${AB31_NAME}.pt"
CKPT_CHECK="$PIPELINE_ROOT/after_break/ablation_31_chunk_cfm/check_ckpt_prop.py"
[ -f "$CKPT_CHECK" ] || die "missing $CKPT_CHECK (sync ablation_31_chunk_cfm)"
set +e
CK_OUT="$("$PY" "$CKPT_CHECK" --ckpt "$AB31_CKPT" --cache-json "$AB31_CACHE_JSON" --want-prop "$AB31_PROP" 2>&1)"
CK_RC=$?
set -e
echo "  $CK_OUT" | tail -n 2
AB31_NEED_TRAIN=0
AB31_NEED_CACHE=0
if [ "$CK_RC" -eq 0 ]; then
  ok "Ab31 ckpt validated (co2_wc)"
elif [ "$CK_RC" -eq 4 ]; then
  die "Ab31 ckpt path forbidden (co2_up/ODAC)"
else
  AB31_NEED_TRAIN=1
  if [ ! -s "$AB31_CACHE_PT" ] || [ ! -s "$AB31_CACHE_JSON" ] || [ "$CK_RC" -eq 7 ]; then
    AB31_NEED_CACHE=1
  fi
  echo "  need Ab31 co2_wc train (ckpt rc=$CK_RC, cache_pt=$([ -s "$AB31_CACHE_PT" ] && echo yes || echo no))"
fi

# Stage 1 skip logic: valid Goal1 CFM noise ckpt (json verdict PASS/PASS_WEAK, start_mode=noise)
G1_SKIP=0
if [ -s "$G1" ] && [ -s "$G1_JSON" ] && [ "$FORCE" -eq 0 ]; then
  read -r G1_VERDICT G1_START < <("$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print(d.get('verdict'), d.get('start_mode'))" "$G1_JSON" 2>/dev/null || echo "None None")
  if [ "$G1_START" = "noise" ] && { [ "$G1_VERDICT" = "PASS" ] || [ "$G1_VERDICT" = "PASS_WEAK" ]; }; then
    G1_SKIP=1
    ok "Goal1 CFM noise ckpt valid (verdict=$G1_VERDICT) → skip Stage 1"
  elif [ "$G1_VERDICT" = "FAIL" ]; then
    die "existing goal1_cfm_noise.json verdict=FAIL — inspect it or pass --force to retrain"
  fi
fi
[ "$G1_SKIP" -eq 1 ] || ok "Stage 1 will train Goal1 CFM noise (epochs=$G1_EPOCHS patience=$G1_PATIENCE)"

# Duplicate-job guard for our stage names
# qstat -u truncates names (f_eval_ba*), so match on prefix
find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
if [ "$FORCE" -eq 0 ]; then
  for n in f_g1_cfm f_gen_cfm f_diag f_asm_ref f_eval_final f_final_rpt; do
    j="$(find_job "$n")"
    [ -z "$j" ] || die "job '$n' already queued/running ($j) — use --force to submit again"
  done
fi

# Ab31 train/cache jobs already in flight → depend on them instead of resubmitting
AB31_JOB_EXISTING="$(find_job ab31_chunk_wc)"
AB31_CACHE_EXISTING="$(find_job ab31_arc_cache)"
if [ "$AB31_NEED_TRAIN" -eq 1 ] && [ -n "$AB31_JOB_EXISTING" ]; then
  ok "ab31_chunk_wc already in flight ($AB31_JOB_EXISTING) → chain depends on it"
  AB31_NEED_TRAIN=2   # 2 = wait-only
  AB31_NEED_CACHE=0
fi

# ---------- plan ----------
echo
echo "=== PLAN (epochs / walltime) ==="
printf '  %-22s %-22s %-14s %-10s %s\n' STAGE JOB EPOCHS WALLTIME ESTIMATE
printf '  %-22s %-22s %-14s %-10s %s\n' "1 Goal1 CFM noise"   f_g1_cfm       "$G1_EPOCHS"   "12:00:00" "≤~7h at ≤51 s/epoch (upper bound measured on 232248)"
printf '  %-22s %-22s %-14s %-10s %s\n' "2 generate (CFM)"     f_gen_cfm      "25 steps"     "08:00:00" "~5 min (231905/232249 measured)"
printf '  %-22s %-22s %-14s %-10s %s\n' "2 diagnose (CPU)"     f_diag         "-"            "01:00:00" "<1 min"
printf '  %-22s %-22s %-14s %-10s %s\n' "3 Ab31 co2_wc cache" ab31_arc_cache  "-"            "12:00:00" "only if cache missing"
printf '  %-22s %-22s %-14s %-10s %s\n' "3 Ab31 co2_wc train" ab31_chunk_wc  "$AB31_EPOCHS" "24:00:00" "only if ckpt invalid; per-epoch time unmeasured"
printf '  %-22s %-22s %-14s %-10s %s\n' "3 assemble+refine"   f_asm_ref      "refine 50 steps" "12:00:00" "~1h35m measured (234999)"
printf '  %-22s %-22s %-14s %-10s %s\n' "4 eval final/base"   f_eval_final/base "-"         "06:00:00" "unmeasured"
printf '  %-22s %-22s %-14s %-10s %s\n' "4 FINAL_REPORT"      f_final_rpt   "-"            "01:00:00" "<1 min"
echo

# ---------- submit helpers ----------
BASE_VARS="ABL30_PROP=${PROP},PIPELINE_ROOT=${PIPELINE_ROOT},ABL30_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_GOAL2=${G2},ABL30_VOCAB=${ABL30_VOCAB},ABL30_PAIRS=${ABL30_PAIRS},ABL30_PAIRS_VAL=${ABL30_PAIRS_VAL},ABL30_TEST=${ABL30_TEST},ABL30_TRAIN=${ABL30_TRAIN},ABL30_ARC_ZIP=${ARC_ZIP},ABL30_CKPT_DIR=${ABL30_CKPT_DIR}"

submit() {  # name script vars [dep]  → prints job id
  local name="$1" script="$2" vars="$3" dep="${4:-}"
  local depargs=()
  [ -n "$dep" ] && depargs=(-W "depend=afterok:${dep}")
  if [ "$DRY" -eq 1 ]; then
    echo "  [dry-run] qsub -N $name ${depargs[*]:-} -v \"$vars\" $script" >&2
    echo "DRY_$name"
    return
  fi
  qsub -N "$name" -v "$vars" "${depargs[@]}" "$script"
}

join_dep() { local out=""; for x in "$@"; do [ -n "$x" ] && out="${out:+$out:}$x"; done; echo "$out"; }

# ---------- Stage 1 ----------
echo "=== Stage 1: Goal1 CFM noise ==="
G1_ID=""
if [ "$G1_SKIP" -eq 0 ]; then
  G1_VARS="${BASE_VARS},ABL30_G1_MODE=cfm,ABL30_CFM_START=noise,ABL30_W_CE=0.15,ABL30_G1_EPOCHS=${G1_EPOCHS},ABL30_G1_PATIENCE=${G1_PATIENCE},ABL30_BATCH=128,ABL30_GOAL1_CFM=${G1},ABL30_PRED_CSV=${PRED_CFM},ABL30_CFG_SCALE=1.5,ABL30_CFM_STEPS=25"
  G1_ID="$(submit f_g1_cfm after_break/ablation_30_dual_enc_jepa/pragya/goal1_recipe.pbs "$G1_VARS")"
  echo "  goal1_cfm_noise: $G1_ID"
fi

# ---------- Stage 3 prerequisites (Ab31 ckpt) ----------
AB31_TRAIN_ID=""
if [ "$AB31_NEED_TRAIN" -eq 2 ]; then
  AB31_TRAIN_ID="$AB31_JOB_EXISTING"
elif [ "$AB31_NEED_TRAIN" -eq 1 ]; then
  AB31_VARS="ABL31_PROP=${AB31_PROP},ABL31_FD=1,ABL31_NAME=${AB31_NAME},ABL31_TAG=${AB31_TAG},ABL31_EPOCHS=${AB31_EPOCHS},ABL30_ARC_ZIP=${ARC_ZIP},PIPELINE_ROOT=${PIPELINE_ROOT},ABL31_PYTHON=${PY},ABL31_CHUNK_CKPT=${AB31_CKPT},ABL31_TRAIN_CACHE=${AB31_CACHE_PT},ABL31_VAL_CACHE=${AB31_VAL_PT}"
  CACHE_ID=""
  if [ "$AB31_NEED_CACHE" -eq 1 ]; then
    if [ -n "$AB31_CACHE_EXISTING" ]; then
      CACHE_ID="$AB31_CACHE_EXISTING"; ok "ab31_arc_cache in flight ($CACHE_ID)"
    else
      CACHE_ID="$(submit ab31_arc_cache after_break/ablation_31_chunk_cfm/pragya/build_arc_co2_wc_cache.pbs "$AB31_VARS")"
      echo "  ab31_arc_cache: $CACHE_ID"
    fi
  fi
  AB31_TRAIN_ID="$(submit ab31_chunk_wc after_break/ablation_31_chunk_cfm/pragya/train_chunk.pbs "$AB31_VARS" "$CACHE_ID")"
  echo "  ab31_chunk_wc:  $AB31_TRAIN_ID"
fi

# ---------- Stage 2 ----------
echo "=== Stage 2: generate + diagnose ==="
GEN_ID=""
if [ "$G1_SKIP" -eq 0 ] || [ ! -s "$PRED_CFM" ] || [ "$FORCE" -eq 1 ]; then
  GEN_VARS="${BASE_VARS},ABL30_G1_MODE=cfm,ABL30_CFM_START=noise,ABL30_GOAL1_CFM=${G1},ABL30_PRED_CSV=${PRED_CFM},ABL30_CFM_STEPS=25,ABL30_CFG_SCALE=1.5"
  GEN_ID="$(submit f_gen_cfm after_break/ablation_30_dual_enc_jepa/pragya/generate_staged.pbs "$GEN_VARS" "$G1_ID")"
  echo "  gen_cfm_noise: $GEN_ID"
else
  ok "pred_cfm_noise exists and Goal1 unchanged → reuse $PRED_CFM"
fi
DIAG_VARS="${BASE_VARS},ABL30_PRED_CSV=${PRED_CFM},DIAG_OUT=${ABL30_ROOT}/results/diagnose_pred_cfm_noise_${PROP}.json"
DIAG_ID="$(submit f_diag after_break/ablation_30_dual_enc_jepa/pragya/diagnose.pbs "$DIAG_VARS" "$GEN_ID")"
echo "  diagnose: $DIAG_ID"

# ---------- Stage 3 ----------
echo "=== Stage 3: assemble + Ab31 refine (co2_wc ckpt only) ==="
ASM_VARS="${BASE_VARS},ABL30_PRED_CSV=${PRED_CFM},ABL30_ASSEMBLE_OUT=${BRIDGE_FINAL},ABL30_RUN_AB31=1,ABL30_AB31_CKPT=${AB31_CKPT},ABL30_LATTICE_MODE=inherit,ABL30_DEDUP_RECIPES=1,ABL30_ASSEMBLE_MODE=auto,ABL30_AB31_STEPS=50,ABL31_PROP=${AB31_PROP},ABL31_NAME=${AB31_NAME},ABL31_TAG=${AB31_TAG}"
ASM_DEP="$(join_dep "$GEN_ID" "$AB31_TRAIN_ID")"
ASM_ID="$(submit f_asm_ref after_break/ablation_30_dual_enc_jepa/pragya/assemble_refine.pbs "$ASM_VARS" "$ASM_DEP")"
echo "  assemble_refine: $ASM_ID"

# ---------- Stage 4 ----------
echo "=== Stage 4: eval + FINAL_REPORT ==="
EVAL_BASE_VARS="${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_BASE},ABL30_PRED_CSV=${BASE_PRED}"
EVAL_FINAL_VARS="${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE_FINAL},ABL30_PRED_CSV=${PRED_CFM}"
EVAL_BASE_ID=""
if [ -s "$BRIDGE_BASE/eval_summary.json" ] && [ "$FORCE" -eq 0 ]; then
  ok "baseline eval_summary.json exists → reuse (no f_eval_base)"
elif [ -n "$(find_job f_eval_base)" ] && [ "$FORCE" -eq 0 ]; then
  EVAL_BASE_ID="$(find_job f_eval_base)"; ok "f_eval_base already in flight ($EVAL_BASE_ID) → report depends on it"
else
  EVAL_BASE_ID="$(submit f_eval_base after_break/ablation_30_dual_enc_jepa/pragya/eval_assemble.pbs "$EVAL_BASE_VARS")"
fi
EVAL_FINAL_ID="$(submit f_eval_final after_break/ablation_30_dual_enc_jepa/pragya/eval_assemble.pbs "$EVAL_FINAL_VARS" "$ASM_ID")"
RPT_VARS="${BASE_VARS},RPT_BASE_BRIDGE=${BRIDGE_BASE},RPT_FINAL_BRIDGE=${BRIDGE_FINAL},RPT_BASE_PRED=${BASE_PRED},RPT_FINAL_PRED=${PRED_CFM},RPT_OUT=${RPT_OUT}"
RPT_ID="$(submit f_final_rpt after_break/ablation_30_dual_enc_jepa/pragya/final_report.pbs "$RPT_VARS" "$(join_dep "$EVAL_FINAL_ID" "$EVAL_BASE_ID")")"
echo "  eval_base: $EVAL_BASE_ID  eval_final: $EVAL_FINAL_ID  report: $RPT_ID"

echo
echo "=== CHAIN SUBMITTED$([ "$DRY" -eq 1 ] && echo ' (DRY-RUN, nothing queued)') ==="
echo "  goal1_cfm_noise=${G1_ID:-skipped} gen=${GEN_ID:-reused} diag=$DIAG_ID ab31_train=${AB31_TRAIN_ID:-valid-ckpt}"
echo "  assemble=$ASM_ID eval_final=$EVAL_FINAL_ID eval_base=$EVAL_BASE_ID report=$RPT_ID"
echo "  outputs: $RPT_OUT/FINAL_REPORT.{json,md}"
echo "  watch:   qstat -u \$USER"
