#!/usr/bin/env bash
# Pack existing ODAC25 per-file UMA embeds → joint odac_nle150 caches.
# No UMA forward / no GPU required (CPU torch.load/save).
#
# From pipeline root on Pragya:
#   bash pragya/pack_odac_nle150_uma_embeds.sh
#
# Override if embeds live elsewhere:
#   UMA_PERFILE_ROOT=$HOME/~scratch/Jatin/Proj1/odac25_uma/data/uma_nodes_l012 \
#     bash pragya/pack_odac_nle150_uma_embeds.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# shellcheck disable=SC1091
source pragya/common_env.sh 2>/dev/null || true

JOINT_PYTHON="${JOINT_PYTHON:-${CRYSTALFLOW_PYTHON:-python}}"
if [ -x "$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python" ]; then
  JOINT_PYTHON="${JOINT_PYTHON:-$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python}"
fi
# Prefer JOINT_PYTHON from env/.env if set
if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi
PY="${JOINT_PYTHON:-python3}"

CSV_DIR="${CSV_DIR:-$ROOT/data/odac_nle150}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/uma_embeddings/odac_nle150}"

# Discover per-file embed root
if [ -n "${UMA_PERFILE_ROOT:-}" ]; then
  UMA_ROOT="$UMA_PERFILE_ROOT"
else
  for cand in \
    "$HOME/~scratch/Jatin/Proj1/odac25_uma/data/uma_nodes_l012" \
    "$HOME/~scratch/Jatin/Proj1/odac25_uma/uma_nodes_l012" \
    "$ROOT/../odac25_uma/data/uma_nodes_l012"
  do
    if [ -d "$cand/train" ] || [ -d "$cand/val" ]; then
      UMA_ROOT="$cand"
      break
    fi
  done
fi

if [ -z "${UMA_ROOT:-}" ] || [ ! -d "$UMA_ROOT" ]; then
  echo "ERROR: could not find per-file UMA root (train/val/*.pt)."
  echo "Search with:"
  echo "  find \$HOME/~scratch/Jatin -type d -name 'uma_nodes_l012' 2>/dev/null"
  echo "Then:"
  echo "  UMA_PERFILE_ROOT=/that/path bash pragya/pack_odac_nle150_uma_embeds.sh"
  exit 1
fi

for sp in train val test; do
  test -f "$CSV_DIR/${sp}.csv" || { echo "missing $CSV_DIR/${sp}.csv"; exit 1; }
done

echo "PY=$PY"
echo "CSV_DIR=$CSV_DIR"
echo "UMA_ROOT=$UMA_ROOT"
echo "OUT_DIR=$OUT_DIR"
ls "$UMA_ROOT"/train 2>/dev/null | head -3 || true
ls "$UMA_ROOT"/val 2>/dev/null | head -3 || true

"$PY" -u scripts/pack_odac_nle150_uma_from_perfile.py \
  --csv-dir "$CSV_DIR" \
  --uma-root "$UMA_ROOT" \
  --out-dir "$OUT_DIR"

ls -lh "$OUT_DIR"
echo "Done. Next: bash pragya/submit_odac_nle150_a3_uma_dec_to_3000.sh"
