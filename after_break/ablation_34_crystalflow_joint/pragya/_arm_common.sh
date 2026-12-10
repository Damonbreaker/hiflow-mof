#!/bin/bash
# Shared body of run_train_arm_{c,b,bc}.pbs (Ablation 34). SOURCED, not submitted. Sandbox: writes only to
# after_break/ablation_34_crystalflow_joint/ and ${HYDRA_JOBS}/singlerun/ablation_34_cf_<arm>/ ; READS (never writes) the ARC zip,
# Ab32 SHCF ckpt (optional warm start), the strict-novel bridge, the uma_scaled_60 rows, UMA weights and the OOF surrogate.
#   ARM in {C,B,BC}  -> --atom-type-mode / --flow-lattice
#   required env: ARC_ZIP  PAPER_BRIDGE_MS3ALL  UMA_CHECKPOINT  (ABL30_SURROGATE comes from env_staged.sh)
#   optional env: AB34_SIGMA_K (number | auto)  AB34_INIT_SHCF  AB34_EPOCHS  AB34_BATCH_CELLS  AB34_HARDFLOW=1  AB34_MINUTES  AB34_PYTHON
cd "${PBS_O_WORKDIR:-$PWD}"
# exact environment of the staged Ab30 pipeline (it sources pragya/common_env.sh itself)
source pragya/common_env.sh
source after_break/ablation_30_dual_enc_jepa/pragya/env_staged.sh
A34=after_break/ablation_34_crystalflow_joint
ARM="${ARM:?ARM unset}"
case "$ARM" in
  C)  MODE=fixed;          LAT=1 ;;
  B)  MODE=valence_masked; LAT=0 ;;
  BC) MODE=valence_masked; LAT=1 ;;
  *)  echo "unknown ARM=$ARM"; exit 2 ;;
esac
PY=""
for cand in "${AB34_PYTHON:-}" "${AB32_PYTHON:-}" "${JOINT_PYTHON:-}" "$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python"; do
  [ -n "$cand" ] && [ -x "$cand" ] || continue
  if "$cand" -c "import torch, ase, pandas, fairchem, scipy" 2>/dev/null; then PY="$cand"; break; fi
done
[ -n "$PY" ] || { echo "FATAL: no python with torch+ase+fairchem"; exit 1; }
export PYTHONPATH="${PIPELINE_ROOT:-$PWD}${PYTHONPATH:+:$PYTHONPATH}" MKL_THREADING_LAYER=GNU OMP_NUM_THREADS="${NCPUS:-8}"
TAG="ablation_34_cf_${ARM}"
CKPT="${HYDRA_JOBS:-$PWD/hydra}/singlerun/${TAG}/joint_cf.pt"
case "$CKPT" in *ablation_32_*|*ablation_31_*|*ablation_30_*|*seq_phys_cfm.pt*|*chunk_cfm.pt*) echo "FATAL: unsafe ckpt path $CKPT"; exit 1;; esac
OUT="$A34/results/${TAG}"
mkdir -p "$(dirname "$CKPT")" "$A34/logs" "$A34/clouds" "$OUT"
BR="${PAPER_BRIDGE_MS3ALL:?PAPER_BRIDGE_MS3ALL unset}"
UMA="${UMA_CHECKPOINT:?UMA_CHECKPOINT unset}"
UMA_ROWS="after_break/paper_artifacts/icml_baselines/uma_scaled_60"

# ---- 0. lattice strain prior (needs the uma_scaled_60 rows; falls back to 0.04) ---------------------------------------------
SK="${AB34_SIGMA_K:-0.04}"
if [ "$SK" = "auto" ]; then
  [ -s "$A34/results/lattice_strain_audit.json" ] || "$PY" "$A34/audit_lattice_strain.py" --uma-dir "$UMA_ROWS" --n-arc 0 --n-novel 0 --device cuda || true
  SK=$("$PY" - <<PY2
import json,sys
try:
    d=json.load(open("$A34/results/lattice_strain_audit.json"))
    print(d["B_uma_volume_ratio"]["recommended_sigma_k"]["suggested_default"])
except Exception:
    print(0.04)
PY2
)
fi
echo "sigma_k=$SK  arm=$ARM mode=$MODE lattice=$LAT"

# ---- 1. caches (rows carry the chunk centroid 'cent' needed for fractional coordinates) -------------------------------------
TR="${AB34_TRAIN_CACHE:-$A34/clouds/cf_train.pt}"; VA="${AB34_VAL_CACHE:-$A34/clouds/cf_val.pt}"
if [ ! -s "$TR" ]; then
  pbs_banner "build cell-grouped caches"
  "$PY" "$A34/joint_data.py" build --split train --max-chunks-per-cell 8 --max-metal-chunks-per-cell 4 --arc-zip "${ARC_ZIP:?ARC_ZIP unset}" --out "$TR" || exit $?
  "$PY" "$A34/joint_data.py" build --split val --limit 2000 --max-chunks-per-cell 8 --arc-zip "$ARC_ZIP" --out "$VA" || exit $?
fi

# ---- 2. train -------------------------------------------------------------------------------------------------------------
ARGS=(--train "$TR" --atom-type-mode "$MODE" --out "$CKPT" --device cuda --epochs "${AB34_EPOCHS:-150}" --patience "${AB34_PATIENCE:-12}"
      --batch-size "${AB34_BATCH_CELLS:-8}" --ema-decay 0.999 --warmup-epochs 3 --num-workers 2 --sigma-k "$SK")
[ -s "$VA" ] && ARGS+=(--val "$VA")
[ "$LAT" = 1 ] && ARGS+=(--flow-lattice)
[ -n "${AB34_INIT_SHCF:-}" ] && ARGS+=(--init-from-shcf "$AB34_INIT_SHCF")
[ -n "${AB34_MINUTES:-}" ] && ARGS+=(--max-minutes "$AB34_MINUTES")
pbs_banner "Ab34 train arm $ARM -> $CKPT"
"$PY" -u "$A34/train_joint_cf.py" "${ARGS[@]}" || exit $?

# ---- 3. refine the exact n=60 strictly-novel panel (+ controls) ----------------------------------------------------------
REF=(--ckpt "$CKPT" --bridge-dir "$BR" --n-total 60 --device cuda --n-steps 50)
[ "${AB34_HARDFLOW:-0}" = 1 ] && REF+=(--hardflow --d-min 0.85 --t-start 0.5)
pbs_banner "refine panel (arm $ARM)"
"$PY" -u "$A34/refine_joint_cf.py" "${REF[@]}" --out-dir "$OUT/refined" || exit $?
"$PY" -u "$A34/refine_joint_cf.py" "${REF[@]}" --out-dir "$OUT/refined_shufy" --shuffle-y || exit $?       # reward-hacking control
[ "$LAT" = 1 ] && { "$PY" -u "$A34/refine_joint_cf.py" "${REF[@]}" --out-dir "$OUT/refined_nolat" --no-lattice || exit $?; }  # coordinate-only control

# ---- 4. evaluate ----------------------------------------------------------------------------------------------------------
EX=(--extra-arm "joint_${ARM}_shufy=$OUT/refined_shufy/manifest_shard00.json")
[ "$LAT" = 1 ] && EX+=(--extra-arm "joint_${ARM}_nolat=$OUT/refined_nolat/manifest_shard00.json")
pbs_banner "evaluate arm $ARM"
"$PY" -u "$A34/eval_joint_cf.py" --manifest "$OUT/refined/manifest_shard00.json" --joint-name "joint_${ARM}" "${EX[@]}" \
  --out-dir "$OUT/eval" --checkpoint "$UMA" --device cuda --reuse-uma-dir "$UMA_ROWS" --surrogate "${ABL30_SURROGATE:?}"
echo "arm $ARM done"
