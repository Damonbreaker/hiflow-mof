#!/usr/bin/env bash
# Ab30 staged: goal2 → goal1 → goal2_mof → combined → gen
#   bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh mofbridge
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"
mkdir -p after_break/ablation_30_dual_enc_jepa/logs
PBS=after_break/ablation_30_dual_enc_jepa/pragya

VARS="ABL30_PROP=${ABL30_PROP:-co2_wc}"
VARS+=",ABL30_TAG=${ABL30_TAG:-ablation_30_${ABL30_PROP:-co2_wc}_staged}"
VARS+=",ABL30_BATCH=${ABL30_BATCH:-128}"
VARS+=",ABL30_G2_BATCH=${ABL30_G2_BATCH:-128}"
VARS+=",ABL30_G2_EPOCHS=${ABL30_G2_EPOCHS:-20}"
VARS+=",ABL30_G2_MOF_EPOCHS=${ABL30_G2_MOF_EPOCHS:-20}"
VARS+=",ABL30_G2_MOF_LR=${ABL30_G2_MOF_LR:-3e-4}"
VARS+=",ABL30_G1_EPOCHS=${ABL30_G1_EPOCHS:-20}"
VARS+=",ABL30_FT_EPOCHS=${ABL30_FT_EPOCHS:-25}"
VARS+=",ABL30_FT_LR=${ABL30_FT_LR:-2e-4}"
VARS+=",ABL30_FT_LR_BRIDGE=${ABL30_FT_LR_BRIDGE:-1e-3}"
VARS+=",ABL30_FT_PATIENCE=${ABL30_FT_PATIENCE:-6}"
VARS+=",ABL30_W_INV=${ABL30_W_INV:-1.0}"
VARS+=",ABL30_W_KEEP=${ABL30_W_KEEP:-0.5}"
VARS+=",ABL30_W_ALIGN=${ABL30_W_ALIGN:-0.5}"
VARS+=",ABL30_BRIDGE_WARM=${ABL30_BRIDGE_WARM:-1}"
VARS+=",ABL30_GEN_MODE=${ABL30_GEN_MODE:-retrieve}"
VARS+=",ABL30_NUM_WORKERS=${ABL30_NUM_WORKERS:-4}"
VARS+=",ABL30_G2_LR=${ABL30_G2_LR:-3e-4}"
VARS+=",ABL30_G2_LR_ENC=${ABL30_G2_LR_ENC:-5e-5}"
VARS+=",ABL30_G2_DEC_LAYERS=${ABL30_G2_DEC_LAYERS:-4}"
VARS+=",ABL30_G2_PATIENCE=${ABL30_G2_PATIENCE:-5}"
VARS+=",ABL30_G2_FREEZE_ENC=${ABL30_G2_FREEZE_ENC:-0}"
VARS+=",ABL30_G1_LR=${ABL30_G1_LR:-1e-4}"
VARS+=",ABL30_G1_LR_CTX=${ABL30_G1_LR_CTX:-3e-5}"
VARS+=",ABL30_G1_WD=${ABL30_G1_WD:-0.05}"
VARS+=",ABL30_EMA_START=${ABL30_EMA_START:-0.996}"
VARS+=",ABL30_EMA_END=${ABL30_EMA_END:-1.0}"
VARS+=",ABL30_Y_NOISE=${ABL30_Y_NOISE:-0.08}"
VARS+=",ABL30_W_PROP=${ABL30_W_PROP:-0.25}"
VARS+=",ABL30_PRED_DROPOUT=${ABL30_PRED_DROPOUT:-0.1}"
VARS+=",ABL30_G1_PATIENCE=${ABL30_G1_PATIENCE:-5}"
VARS+=",ABL30_REFINE_STEPS=${ABL30_REFINE_STEPS:-20}"
VARS+=",ABL30_REFINE_LR=${ABL30_REFINE_LR:-0.05}"
VARS+=",ABL30_REFINE_TRUST=${ABL30_REFINE_TRUST:-0.25}"
[ -n "${PIPELINE_ROOT:-}" ] && VARS+=",PIPELINE_ROOT=${PIPELINE_ROOT}"
[ -n "${ABL30_PYTHON:-}" ] && VARS+=",ABL30_PYTHON=${ABL30_PYTHON}"
[ -n "${ABL30_VOCAB:-}" ] && VARS+=",ABL30_VOCAB=${ABL30_VOCAB}"
[ -n "${ABL30_GOAL1:-}" ] && VARS+=",ABL30_GOAL1=${ABL30_GOAL1}"
[ -n "${ABL30_GOAL1_RECIPE:-}" ] && VARS+=",ABL30_GOAL1_RECIPE=${ABL30_GOAL1_RECIPE}"
[ -n "${ABL30_GOAL2:-}" ] && VARS+=",ABL30_GOAL2=${ABL30_GOAL2}"
[ -n "${ABL30_GOAL2_MOF:-}" ] && VARS+=",ABL30_GOAL2_MOF=${ABL30_GOAL2_MOF}"
[ -n "${ABL30_CKPT_DIR:-}" ] && VARS+=",ABL30_CKPT_DIR=${ABL30_CKPT_DIR}"
VARS+=",ABL30_GEN_MODE=${ABL30_GEN_MODE:-ar}"
VARS+=",ABL30_G1_MODE=${ABL30_G1_MODE:-translator}"
VARS+=",ABL30_CFM_START=${ABL30_CFM_START:-neighbour}"
VARS+=",ABL30_CFM_SIGMA=${ABL30_CFM_SIGMA:-0.3}"
VARS+=",ABL30_CFG_DROP=${ABL30_CFG_DROP:-0.1}"
VARS+=",ABL30_CFM_STEPS=${ABL30_CFM_STEPS:-25}"
VARS+=",ABL30_CFG_SCALE=${ABL30_CFG_SCALE:-1.5}"
VARS+=",ABL30_W_CE=${ABL30_W_CE:-1.0}"
VARS+=",ABL30_PRED_CSV=${ABL30_PRED_CSV:-}"
VARS+=",ABL30_ASSEMBLE_OUT=${ABL30_ASSEMBLE_OUT:-}"
VARS+=",ABL30_ASSEMBLE_MODE=${ABL30_ASSEMBLE_MODE:-auto}"
VARS+=",ABL30_DEDUP_RECIPES=${ABL30_DEDUP_RECIPES:-1}"
VARS+=",ABL30_RUN_AB31=${ABL30_RUN_AB31:-1}"
VARS+=",ABL30_ASSEMBLE_MAX=${ABL30_ASSEMBLE_MAX:-0}"
VARS+=",ABL30_ARC_ZIP=${ABL30_ARC_ZIP:-}"
VARS+=",ABL30_AB31_CKPT=${ABL30_AB31_CKPT:-}"
VARS+=",ABL30_LATTICE_MODE=${ABL30_LATTICE_MODE:-inherit}"
VARS+=",ABL30_LATTICE_CKPT=${ABL30_LATTICE_CKPT:-}"
VARS+=",ABL30_AB31_STEPS=${ABL30_AB31_STEPS:-50}"
VARS+=",ABL30_EVAL_PROP=${ABL30_EVAL_PROP:-}"
[ -n "${ABL30_SURROGATE:-}" ] && VARS+=",ABL30_SURROGATE=${ABL30_SURROGATE}"
[ -n "${ABL30_EVAL_LIMIT:-}" ] && VARS+=",ABL30_EVAL_LIMIT=${ABL30_EVAL_LIMIT}"
[ -n "${ABL30_PORMAKE_PY:-}" ] && VARS+=",ABL30_PORMAKE_PY=${ABL30_PORMAKE_PY}"
VARS+=",ABL30_CLASH_RELIEF=${ABL30_CLASH_RELIEF:-1}"
[ -n "${ABL30_SUR_MAX_TRAIN:-}" ] && VARS+=",ABL30_SUR_MAX_TRAIN=${ABL30_SUR_MAX_TRAIN}"
[ -n "${ABL31_CHUNK_CKPT:-}" ] && VARS+=",ABL31_CHUNK_CKPT=${ABL31_CHUNK_CKPT}"
[ -n "${ABL31_LATTICE_CKPT:-}" ] && VARS+=",ABL31_LATTICE_CKPT=${ABL31_LATTICE_CKPT}"
[ -n "${ABL31_NAME:-}" ] && VARS+=",ABL31_NAME=${ABL31_NAME}"

submit() {
  local name="$1" file="$2"; shift 2
  qsub -N "$name" -v "$VARS" "$@" "$PBS/$file"
}

case "${1:-}" in
  goal2) submit ab30_goal2 goal2.pbs ;;
  goal2_mof|g2mof) submit ab30_g2_mof goal2_mof.pbs ;;
  goal1) submit ab30_goal1 goal1.pbs ;;
  goal1_recipe|g1rec) submit ab30_g1_rec goal1_recipe.pbs ;;
  finetune|combined) submit ab30_comb_ar finetune.pbs ;;
  gen) submit ab30_gen_ar generate_staged.pbs ;;
  assemble|assemble_refine|e2e)
    submit ab30_asm_ref assemble_refine.pbs ${ABL30_DEPEND:+-W depend=afterok:$ABL30_DEPEND}
    ;;
  eval_assemble|eval)
    submit ab30_eval_asm eval_assemble.pbs
    ;;
  # CPU: train ARC co2_wc descriptor surrogate (needed for MAE/Pearson in eval_e2e)
  arc_surrogate|surrogate)
    submit ab30_arc_sur arc_surrogate.pbs
    ;;
  # CPU: valid_cif_rate / novelty / property error of pre + refined CIFs (set ABL30_ASSEMBLE_OUT, ABL30_EVAL_PROP)
  eval_e2e)
    submit ab30_eval_e2e eval_e2e.pbs ${ABL30_DEPEND:+-W depend=afterok:$ABL30_DEPEND}
    ;;
  bridge)
    FT=$(submit ab30_comb_ar finetune.pbs); echo "combined: $FT"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$FT"); echo "gen     : $GN"
    ;;
  # Frozen goal2.enc translator → gen (no Bridge / no combined)
  translator|recipebridge)
    VARS+=",ABL30_G1_MODE=translator"
    G1=$(submit ab30_g1_tr goal1_recipe.pbs); echo "goal1_translator: $G1"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$G1"); echo "gen              : $GN"
    ;;
  # Frozen goal2.enc latent CFM (neighbour-anchored) → gen
  cfm)
    VARS+=",ABL30_G1_MODE=cfm,ABL30_CFM_START=neighbour,ABL30_W_CE=${ABL30_W_CE:-0.15}"
    G1=$(submit ab30_g1_cfm goal1_recipe.pbs); echo "goal1_cfm: $G1"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$G1"); echo "gen      : $GN"
    ;;
  # Pure property-conditioned CFM from noise prior (distinct ckpt/pred paths)
  cfm_noise)
    _CKPT_DIR="${ABL30_CKPT_DIR:-${HYDRA_JOBS:-$ROOT/hydra}/singlerun/ablation_30_${ABL30_PROP:-co2_wc}_staged}"
    VARS+=",ABL30_G1_MODE=cfm,ABL30_CFM_START=noise,ABL30_W_CE=${ABL30_W_CE:-0.15}"
    VARS+=",ABL30_GOAL1_CFM=${ABL30_GOAL1_CFM:-$_CKPT_DIR/goal1_cfm_noise.pt}"
    VARS+=",ABL30_PRED_CSV=${ABL30_PRED_CSV:-$ROOT/after_break/ablation_30_dual_enc_jepa/results/pred_cfm_noise_${ABL30_PROP:-co2_wc}.csv}"
    G1=$(submit ab30_g1_cfn goal1_recipe.pbs); echo "goal1_cfm_noise: $G1"
    GN=$(submit ab30_gen_cfn generate_staged.pbs -W depend=afterok:"$G1"); echo "gen_noise      : $GN"
    ;;
  # Translator/CFM gen already done → assemble + Ab31 self refine
  translator_e2e)
    VARS+=",ABL30_G1_MODE=translator"
    G1=$(submit ab30_g1_tr goal1_recipe.pbs); echo "goal1_translator: $G1"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$G1"); echo "gen              : $GN"
    AR=$(submit ab30_asm_ref assemble_refine.pbs -W depend=afterok:"$GN"); echo "assemble_refine  : $AR"
    ;;
  cfm_e2e)
    VARS+=",ABL30_G1_MODE=cfm,ABL30_CFM_START=neighbour,ABL30_W_CE=${ABL30_W_CE:-0.15}"
    G1=$(submit ab30_g1_cfm goal1_recipe.pbs); echo "goal1_cfm: $G1"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$G1"); echo "gen      : $GN"
    AR=$(submit ab30_asm_ref assemble_refine.pbs -W depend=afterok:"$GN"); echo "assemble : $AR"
    ;;
  cfm_noise_e2e)
    _CKPT_DIR="${ABL30_CKPT_DIR:-${HYDRA_JOBS:-$ROOT/hydra}/singlerun/ablation_30_${ABL30_PROP:-co2_wc}_staged}"
    VARS+=",ABL30_G1_MODE=cfm,ABL30_CFM_START=noise,ABL30_W_CE=${ABL30_W_CE:-0.15}"
    VARS+=",ABL30_GOAL1_CFM=${ABL30_GOAL1_CFM:-$_CKPT_DIR/goal1_cfm_noise.pt}"
    VARS+=",ABL30_PRED_CSV=${ABL30_PRED_CSV:-$ROOT/after_break/ablation_30_dual_enc_jepa/results/pred_cfm_noise_${ABL30_PROP:-co2_wc}.csv}"
    G1=$(submit ab30_g1_cfn goal1_recipe.pbs); echo "goal1_cfm_noise: $G1"
    GN=$(submit ab30_gen_cfn generate_staged.pbs -W depend=afterok:"$G1"); echo "gen_noise      : $GN"
    AR=$(submit ab30_asm_ref assemble_refine.pbs -W depend=afterok:"$GN"); echo "assemble       : $AR"
    ;;
  mofbridge)
    G2M=$(submit ab30_g2_mof goal2_mof.pbs); echo "goal2_mof: $G2M"
    FT=$(submit ab30_comb_ar finetune.pbs -W depend=afterok:"$G2M"); echo "combined : $FT"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$FT"); echo "gen      : $GN"
    ;;
  gen_retr)
    VARS+=",ABL30_GEN_MODE=retrieve"
    submit ab30_gen_ar generate_staged.pbs
    ;;
  all)
    G2=$(submit ab30_goal2 goal2.pbs); echo "goal2           : $G2"
    G1=$(submit ab30_g1_tr goal1_recipe.pbs -W depend=afterok:"$G2"); echo "goal1_translator: $G1"
    GN=$(submit ab30_gen_ar generate_staged.pbs -W depend=afterok:"$G1"); echo "gen             : $GN"
    ;;
  *) echo "usage: submit_staged.sh goal2|goal1_recipe|translator|cfm|cfm_noise|assemble|eval_assemble|translator_e2e|cfm_e2e|cfm_noise_e2e|arc_surrogate|eval_e2e|finetune|combined|gen|bridge|all" >&2; exit 1 ;;
esac
