#!/bin/bash
# Reconstruct 5 fixed Perov-5 test indices with joint / CrystalFlow / CDVAE
# and score them with the canonical RecEval StructureMatcher protocol.
#
# Prefer the GPU PBS job (login nodes are CPU-only and torch import is slow):
#   qsub pragya/recon_spotcheck_perov5.pbs
#
# Interactive (GPU compute node only):
#   bash pragya/run_recon_spotcheck_perov5.sh
#   JOINT_RUN=... CF_RUN=... CDVAE_RUN=... bash pragya/run_recon_spotcheck_perov5.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source pragya/common_env.sh

export PROJECT_ROOT="$ROOT"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export_joint_uma_embed_paths perov_5

if [[ "$(hostname)" == *login* ]] || ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "WARNING: no GPU / login node detected." >&2
  echo "  Prefer:  qsub pragya/recon_spotcheck_perov5.pbs" >&2
  echo "  Torch+UMA on the login node is very slow and may look hung." >&2
fi

INDICES="${INDICES:-0,100,500,1000,2000}"
OUT="${OUT:-$ROOT/outputs/spotcheck/perov5}"
DATA_ROOT="${DATA_ROOT:-$ROOT/data/perov_5}"

JOINT_RUN="${JOINT_RUN:-}"
if [[ -z "$JOINT_RUN" ]]; then
  if [[ -d "$ROOT/hydra/singlerun/joint-perov5-100ep-ablate-comp-dng" ]]; then
    JOINT_RUN="$ROOT/hydra/singlerun/joint-perov5-100ep-ablate-comp-dng"
  elif [[ -d "$ROOT/\$PROJECT_ROOT/hydra/singlerun/joint-perov5-100ep-ablate-comp-dng" ]]; then
    JOINT_RUN="$ROOT/\$PROJECT_ROOT/hydra/singlerun/joint-perov5-100ep-ablate-comp-dng"
  elif [[ -d "$ROOT/\$PROJECT_ROOT/hydra/singlerun/joint-perov5-100ep" ]]; then
    JOINT_RUN="$ROOT/\$PROJECT_ROOT/hydra/singlerun/joint-perov5-100ep"
  else
    JOINT_RUN="$ROOT/hydra/singlerun/joint-perov5-100ep"
  fi
fi
if [[ -z "${CF_RUN:-}" ]]; then
  if [[ -d "$ROOT/hydra/singlerun/crystalflow-perov5-100ep-dng" ]]; then
    CF_RUN="$ROOT/hydra/singlerun/crystalflow-perov5-100ep-dng"
  else
    CF_RUN="$ROOT/hydra/singlerun/crystalflow-perov5-100ep"
  fi
fi
CDVAE_RUN="${CDVAE_RUN:-$ROOT/hydra/singlerun/2026-08-03/cdvae-perov5-100ep}"

[[ "$JOINT_RUN" != /* ]] && JOINT_RUN="$ROOT/$JOINT_RUN"
[[ "$CF_RUN" != /* ]] && CF_RUN="$ROOT/$CF_RUN"
[[ "$CDVAE_RUN" != /* ]] && CDVAE_RUN="$ROOT/$CDVAE_RUN"

DEVICE=cpu
command -v nvidia-smi >/dev/null 2>&1 && DEVICE=cuda

UMA_TEST="${JOINT_UMA_EMBED_TEST:-$UMA_EMBEDDINGS_ROOT/perov_5/test_uma_l012.pt}"

mkdir -p "$OUT"/{joint,crystalflow,cdvae}

echo "=== joint: $JOINT_RUN (device=$DEVICE) ==="
"$JOINT_PYTHON" -u scripts/validation/recon_spotcheck.py \
  --backend joint \
  --run-dir "$JOINT_RUN" \
  --data-root "$DATA_ROOT" \
  --indices "$INDICES" \
  --ode-steps 100 \
  --device "$DEVICE" \
  --uma-embeddings-path "$UMA_TEST" \
  --output-dir "$OUT/joint"

echo "=== crystalflow: $CF_RUN ==="
"$CRYSTALFLOW_PYTHON" -u scripts/validation/recon_spotcheck.py \
  --backend crystalflow \
  --run-dir "$CF_RUN" \
  --data-root "$DATA_ROOT" \
  --indices "$INDICES" \
  --ode-steps 100 \
  --anneal-coords \
  --anneal-slope 5 \
  --device "$DEVICE" \
  --output-dir "$OUT/crystalflow"

echo "=== cdvae: $CDVAE_RUN ==="
"$CDVAE_PYTHON" -u scripts/validation/recon_spotcheck.py \
  --backend cdvae \
  --run-dir "$CDVAE_RUN" \
  --data-root "$DATA_ROOT" \
  --indices "$INDICES" \
  --device "$DEVICE" \
  --output-dir "$OUT/cdvae"

"$JOINT_PYTHON" -u scripts/validation/summarize_recon_spotcheck.py \
  "$OUT/joint/results.json" \
  "$OUT/crystalflow/results.json" \
  "$OUT/cdvae/results.json" | tee "$OUT/summary.txt"

echo "CIFs + JSON under $OUT"
