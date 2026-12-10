#!/usr/bin/env bash
# Multi-sample de novo co2_wc run (CPU by default; --gpu optional).
# NO retraining: goal1_cfm_noise.pt, goal2.pt, ablation_31_co2_wc_mean_fd/chunk_cfm.pt, the surrogate and the
# recipe head are read-only here.
#
#   ms_gen_cpu   N z_0 per query -> goal1_cfm_noise (CFG) -> N Goal2AR decodes (greedy by default), BATCHED over
#                queries, SHARDED over --gen-jobs x --gen-procs processes, journaled (resumable). Candidates are
#                ordered best-first by the recipe-property head (--recipe-head). (--gpu: ms_gen_gpu, one process.)
#   ms_mrg_cpu   merge the shards (only when shards > 1)
#   ms_asm_cpu   deterministic PORMake BUILDABILITY PRE-CHECK over every novel candidate (no build), THEN trim to
#                --max-attempts best-first buildable recipes -> de novo PORMake builds, keep up to --max-per-query
#                built CIFs, surrogate rerank (folds 0,1,2), Ab31 + clash relief ONLY on de novo CIFs (geometric
#                relaxation; see the shuffled-y* control), template fallbacks passed through unrefined
#   ms_eval_cpu  eval_e2e_cifs.py (scoring folds 3,4) + denovo_run_summary.md next to the v2 reference
#
#   bash .../run_multisample_denovo.sh --n-queries 500 --n-samples 32 --dry-run     # pilot
#   bash .../run_multisample_denovo.sh --n-queries 0 --n-samples 32 --gen-jobs 4    # all test queries (5000)
#   bash .../run_multisample_denovo.sh --n-queries 200 --gen-only --tag g_t0_c25    # cheap generation-only probe
# Defaults: --n-samples 64 --cfg-scale 2.5 --temperature 0.0 --max-attempts 12 --max-per-query 4
#   --denovo-max-rmsd 0.50 --max-novel-cands 40 (generous cap; the 12-attempt trim happens AFTER the pre-check)
#   --gen-jobs 1 --gen-procs 4 --recipe-head $ABL30_CKPT_DIR/recipe_prop_head.pt
# Other: --gpu  --query-batch K (0=auto)  --no-precheck  --frag-cache FILE  --no-head --no-rerank --tag NAME --seed 0
# Resume: generation journals every finished query; after a walltime kill rerun the SAME command (same --tag).
set -eo pipefail

DRY=0; NQ=500; NS=64; TEMP=0.0; CFG=2.5; MPQ=4; MAXATT=12; RMSD=0.50; MAXNOV=40
RERANK=1; TAG=""; SEED=0; HEAD_ARG=""; NOHEAD=0; GENONLY=0
GPU=0; GJOBS=1; GPROCS=4; QB=0; NOPRE=0; FRAG_CACHE_ARG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --n-queries) NQ="$2"; shift ;;
    --n-samples) NS="$2"; shift ;;
    --temperature) TEMP="$2"; shift ;;
    --cfg-scale) CFG="$2"; shift ;;
    --max-per-query) MPQ="$2"; shift ;;
    --max-attempts) MAXATT="$2"; shift ;;
    --denovo-max-rmsd) RMSD="$2"; shift ;;
    --max-novel-cands) MAXNOV="$2"; shift ;;
    --recipe-head) HEAD_ARG="$2"; shift ;;
    --no-head) NOHEAD=1 ;;
    --no-rerank) RERANK=0 ;;
    --gpu) GPU=1 ;;
    --gen-jobs) GJOBS="$2"; shift ;;
    --gen-procs) GPROCS="$2"; shift ;;
    --query-batch) QB="$2"; shift ;;
    --no-precheck) NOPRE=1 ;;
    --frag-cache) FRAG_CACHE_ARG="$2"; shift ;;
    --gen-only) GENONLY=1 ;;
    --tag) TAG="$2"; shift ;;
    --seed) SEED="$2"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
  shift
done
case "$GJOBS$GPROCS$QB" in *[!0-9]*|"") echo "--gen-jobs/--gen-procs/--query-batch must be non-negative integers" >&2; exit 2;; esac
[ "$GJOBS" -ge 1 ] && [ "$GPROCS" -ge 1 ] && [ "$GPROCS" -le 8 ] || { echo "need --gen-jobs >=1 and 1<=--gen-procs<=8" >&2; exit 2; }
if [ "$GPU" -eq 1 ]; then NSHARDS=1; else NSHARDS=$((GJOBS*GPROCS)); fi
[ -n "$TAG" ] || { if [ "$NQ" -eq 0 ]; then TAG="ms2all"; else TAG="ms2q${NQ}"; fi; }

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
export PYTHONPATH="$ROOT/$A30${PYTHONPATH:+:$PYTHONPATH}"
[ -x "$PY" ] || die "JOINT_PYTHON not executable: '$PY'"
HYDRA="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"

PRED="$ABL30_ROOT/results/pred_cfm_noise_${PROP}_${TAG}.csv"
CANDS="${PRED%.csv}_candidates.csv"
GENSTATS="${PRED%.csv}_gen_stats.json"
BRIDGE="$ABL30_ROOT/results/assemble_bridge_${PROP}_${TAG}"
REF_BRIDGE="${MS_REF_BRIDGE:-$ABL30_ROOT/results/assemble_bridge_${PROP}_final_v2}"
SUR="${ABL30_SURROGATE:-$ABL30_CKPT_DIR/arc_co2_wc_surrogate.joblib}"
AB31_CKPT="$HYDRA/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt"
G1CKPT="${ABL30_GOAL1_CFM:-$ABL30_CKPT_DIR/goal1_cfm_noise.pt}"
HEAD=""
if [ "$NOHEAD" -eq 0 ]; then HEAD="${HEAD_ARG:-$ABL30_CKPT_DIR/recipe_prop_head.pt}"; fi

echo "=== preflight  gen=$([ "$GPU" -eq 1 ] && echo GPU || echo "CPU ${GJOBS}job x ${GPROCS}proc = ${NSHARDS} shards") precheck=$([ "$NOPRE" -eq 1 ] && echo off || echo on)  tag=$TAG n_queries=$NQ n_samples=$NS cfg=$CFG T=$TEMP max_attempts=$MAXATT max_per_query=$MPQ denovo_max_rmsd=$RMSD max_novel=$MAXNOV rerank=$RERANK gen_only=$GENONLY ==="
ARC_ZIP=""
for c in "${ABL30_ARC_ZIP:-}" "$HOME/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip" "$PIPELINE_ROOT/../obj1/ARCMOF_20230516.zip"; do
  if [ -n "$c" ] && [ -f "$c" ]; then ARC_ZIP="$(readlink -f "$c")"; break; fi
done
[ -n "$ARC_ZIP" ] || die "ARCMOF_20230516.zip not found (export ABL30_ARC_ZIP)"
ok "ARC zip=$ARC_ZIP"
for f in "$G1CKPT" "$ABL30_TEST" "$ABL30_TRAIN" "$AB31_CKPT"; do [ -s "$f" ] || die "missing input: $f"; done
ok "goal1 cfm noise ckpt (read-only)=$G1CKPT"
"$PY" "$A31/check_ckpt_prop.py" --ckpt "$AB31_CKPT" \
  --cache-json "$PIPELINE_ROOT/$A31/clouds/chunks_train_co2_wc_mean_fd.json" \
  --want-prop co2_wc_mean >/dev/null 2>&1 || die "Ab31 ckpt failed co2_wc validation: $AB31_CKPT"
ok "Ab31 ckpt (co2_wc, read-only)=$AB31_CKPT"
"$PY" -c "import joblib,sys; b=joblib.load(sys.argv[1]); assert b.get('kind')=='rdf_mlp_oof_ensemble' and len(b['models'])>=5; print('  ok   surrogate models:', len(b['models']), 'n_train', b.get('n_train'))" "$SUR" \
  || die "surrogate not a loadable 5-fold OOF bundle: $SUR"
"$PY" -c "import torch, sklearn, joblib, ase, scipy" || die "need torch+sklearn+joblib+ase+scipy in $PY"
if [ -n "$HEAD" ]; then
  [ -s "$HEAD" ] || die "recipe head missing: $HEAD (train it first: pragya/run_recipe_head.sh, or pass --no-head)"
  "$PY" - "$HEAD" "$G1CKPT" "$ROOT" <<'PYEOF' || die "recipe head does not match goal2.enc of $G1CKPT (retrain it)"
import sys
root = sys.argv[3]
for p in (f"{root}/after_break/ablation_30_dual_enc_jepa", f"{root}/after_break/ablation_29_arc_moformer_jepa",
          f"{root}/after_break/ablation_27_chunk_flow"):
    sys.path.insert(0, p)
from staged_models import Goal1LatentCFM
from recipe_prop_head import load_head
g = Goal1LatentCFM.load(sys.argv[2]).goal2
h = load_head(sys.argv[1], g, strict=True)
m = h.metrics.get("arc_val_unseen_in_fit") or h.metrics.get("internal_holdout_unseen_recipes") or {}
print("  ok   recipe head matches goal2.enc; unseen-recipe val:", {k: round(v, 3) for k, v in m.items() if isinstance(v, float)})
PYEOF
else
  ok "no recipe head (--no-head): candidates ordered by votes"
fi
for f in $A30/generate_combined_ar.py $A30/assemble_and_refine.py $A30/eval_e2e_cifs.py $A30/merge_refine.py \
         $A30/summarize_denovo_run.py $A30/recipe_prop_head.py $A31/clash_relief.py $A31/refine.py \
         $A30/merge_gen_shards.py $A30/pormake_denovo.py \
         $A30/pragya/ms_generate_cpu.pbs $A30/pragya/ms_generate_gpu.pbs $A30/pragya/ms_merge_cpu.pbs \
         $A30/pragya/ms_assemble_cpu.pbs $A30/pragya/ms_eval_cpu.pbs; do
  [ -f "$f" ] || die "$f not synced (run sync_staged.sh from the laptop)"
done
grep -q -- "--recipe-prop-head" $A30/generate_combined_ar.py || die "generate_combined_ar.py lacks --recipe-prop-head (sync)"
grep -q -- "--max-attempts" $A30/assemble_and_refine.py || die "assemble_and_refine.py lacks --max-attempts (sync)"
grep -q -- "--query-batch" $A30/generate_combined_ar.py || die "generate_combined_ar.py lacks --query-batch (batched/sharded generation; sync)"
grep -q -- "--no-precheck" $A30/assemble_and_refine.py || die "assemble_and_refine.py lacks the buildability pre-check (sync)"
grep -q -- "--precheck" $A30/pormake_denovo.py || die "pormake_denovo.py lacks --precheck (sync)"
ok "scripts present"
PMPY="${ABL30_PORMAKE_PY:-$HOME/envs/pormake/bin/python}"
if [ "$GENONLY" -eq 0 ]; then
  PM_ST="$("$PMPY" "$A30/pormake_denovo.py" --status 2>/dev/null | tail -n 1 || true)"
  echo "$PM_ST" | grep -q '"importable": true' || die "pormake not importable in '$PMPY' (a de novo run needs it): $PM_ST"
  ok "pormake ($PMPY): $PM_ST"
fi

find_job() { qstat -u "${USER:-}" 2>/dev/null | awk -v n="$1" '
  { nm=$4; sub(/\*$/,"",nm) }
  length(nm)>=8 && index(n,nm)==1 && ($10=="R"||$10=="Q"||$10=="H"||$10=="E") {print $1; exit}' || true; }
for n in ms_gen_cpu ms_gen_gpu ms_mrg_cpu ms_asm_cpu ms_eval_cpu; do
  j="$(find_job "$n")"; [ -z "$j" ] || die "job '$n' queued/running/held ($j) - qdel $j first (or wait)"
done
[ -e "$PRED" ] && die "$PRED already exists (use --tag NEW)"
if [ "$GENONLY" -eq 0 ]; then
  [ -e "$BRIDGE/ab31_refine/results.json" ] && die "$BRIDGE already has results (use --tag NEW)"
fi
ok "no conflicting jobs; outputs: $PRED  $([ "$GENONLY" -eq 0 ] && echo "$BRIDGE")"

BASE_VARS="ABL30_PROP=${PROP},PIPELINE_ROOT=${PIPELINE_ROOT},ABL30_PYTHON=${PY},HYDRA_JOBS=${HYDRA},ABL30_TRAIN=${ABL30_TRAIN},ABL30_TEST=${ABL30_TEST},ABL30_ARC_ZIP=${ARC_ZIP},ABL30_CKPT_DIR=${ABL30_CKPT_DIR},ABL30_SURROGATE=${SUR},ABL30_PORMAKE_PY=${PMPY}"
mkdir -p "$ROOT/$A30/logs"
submit() {  # name script vars [dep(:-joined job ids)] [logname]
  local name="$1" script="$2" vars="$3" dep="${4:-}" logn="${5:-$1}"
  local depargs=()
  [ -n "$dep" ] && depargs=(-W "depend=afterok:${dep}")
  local log="$ROOT/$A30/logs/${logn}.log"
  if [ "$DRY" -eq 1 ]; then
    echo "  [dry-run] qsub -N $name -o $log ${depargs[*]:-} -v \"$vars\" $script" >&2
    echo "DRY_${logn}"; return
  fi
  qsub -N "$name" -o "$log" -v "$vars" ${depargs[@]+"${depargs[@]}"} "$script"
}

echo "=== submit ==="
GEN_VARS="${BASE_VARS},MS_PRED=${PRED},MS_N_QUERIES=${NQ},MS_N_SAMPLES=${NS},MS_TEMPERATURE=${TEMP},MS_CFG_SCALE=${CFG},MS_MAX_NOVEL=${MAXNOV},MS_SEED=${SEED},MS_NSHARDS=${NSHARDS},MS_QUERY_BATCH=${QB}"
[ -n "$HEAD" ] && GEN_VARS+=",MS_HEAD=${HEAD}"
GEN_IDS=""
if [ "$GPU" -eq 1 ]; then
  GEN_IDS="$(submit ms_gen_gpu $A30/pragya/ms_generate_gpu.pbs "$GEN_VARS")"
else
  for ((j=0; j<GJOBS; j++)); do
    jid="$(submit ms_gen_cpu $A30/pragya/ms_generate_cpu.pbs "${GEN_VARS},MS_PROCS=${GPROCS},MS_SHARD0=$((j*GPROCS))" "" "ms_gen_cpu_j${j}")"
    GEN_IDS="${GEN_IDS:+$GEN_IDS:}${jid}"
  done
fi
DEP="$GEN_IDS"
MRG_ID=""
if [ "$NSHARDS" -gt 1 ]; then
  MRG_ID="$(submit ms_mrg_cpu $A30/pragya/ms_merge_cpu.pbs "${BASE_VARS},MS_PRED=${PRED},MS_NSHARDS=${NSHARDS}" "$GEN_IDS")"
  DEP="$MRG_ID"
fi
if [ "$GENONLY" -eq 1 ]; then
  echo "  gen=$GEN_IDS${MRG_ID:+ merge=$MRG_ID} (generation only)"
  echo "=== GENERATION-ONLY SUBMITTED$([ "$DRY" -eq 1 ] && echo ' (DRY-RUN, nothing queued)') ==="
  echo "  stats: $GENSTATS"
  exit 0
fi
FRAG_CACHE="${FRAG_CACHE_ARG:-}"
if [ -z "$FRAG_CACHE" ]; then
  for c in "$ABL30_ROOT/results/assemble_bridge_${PROP}_msq500/pormake_denovo/bb_frag_cache.pkl" \
           "$ABL30_ROOT/results/assemble_bridge_${PROP}_final_v2/pormake_denovo/bb_frag_cache.pkl"; do
    [ -s "$c" ] && { FRAG_CACHE="$c"; break; }
  done
fi
[ -n "$FRAG_CACHE" ] && ok "building-block fragment cache seed: $FRAG_CACHE" || echo "  note no fragment cache to seed (first PORMake call decomposes donors; slower)"
ASM_VARS="${BASE_VARS},MS_CANDS=${CANDS},ABL30_ASSEMBLE_OUT=${BRIDGE},ABL30_AB31_CKPT=${AB31_CKPT},MS_MAX_PER_QUERY=${MPQ},MS_MAX_ATTEMPTS=${MAXATT},MS_DENOVO_RMSD=${RMSD},MS_RERANK=${RERANK},MS_REFINE_SHARDS=4"
[ -n "$FRAG_CACHE" ] && ASM_VARS+=",MS_FRAG_CACHE=${FRAG_CACHE}"
[ "$NOPRE" -eq 1 ] && ASM_VARS+=",MS_NO_PRECHECK=1"
ASM_ID="$(submit ms_asm_cpu $A30/pragya/ms_assemble_cpu.pbs "$ASM_VARS" "$DEP")"
EV_ID="$(submit ms_eval_cpu $A30/pragya/ms_eval_cpu.pbs "${BASE_VARS},ABL30_ASSEMBLE_OUT=${BRIDGE},ABL30_EVAL_PROP=${SUR},MS_GEN_STATS=${GENSTATS},MS_REF_BRIDGE=${REF_BRIDGE}" "$ASM_ID")"
echo "  gen=$GEN_IDS${MRG_ID:+ merge=$MRG_ID} asm=$ASM_ID eval=$EV_ID"
echo
echo "=== MULTI-SAMPLE CHAIN SUBMITTED$([ "$DRY" -eq 1 ] && echo ' (DRY-RUN, nothing queued)') ==="
echo "  watch:   qstat -xu \$USER ; tail -n 3 $A30/logs/ms_gen_s*of${NSHARDS}.log   (per-shard '[gen] ... s/query, ETA')"
echo "  summary: $BRIDGE/denovo_run_summary.md"
echo "  resume:  generation is journaled; if a gen job is killed (walltime/node), rerun the SAME command (same --tag)"
echo "  note: a failed parent silently removes its afterok dependents; check 'qstat -xu' (Exit_status) not just qstat -u"
