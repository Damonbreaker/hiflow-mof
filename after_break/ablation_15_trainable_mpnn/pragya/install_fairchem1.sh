#!/usr/bin/env bash
# Build a separate fairchem 1.10 environment for eSCN and EquiformerV2.
# The login node has no internet, so this copies the UMA prefix on disk and
# installs wheels from checkpoints/odac_mpnn/wheels. It does not call conda
# and it does not qsub. Run it from the pipeline root.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

UMA_PREFIX="${UMA_PREFIX:-$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma}"
NEW_PREFIX="${FAIRCHEM1_PREFIX:-$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_fairchem1}"
CKPT_DIR="$ROOT/checkpoints/odac_mpnn"
WHEEL_DIR="$CKPT_DIR/wheels"

if [ ! -x "$UMA_PREFIX/bin/python" ]; then
    echo "UMA python missing: $UMA_PREFIX/bin/python"
    exit 1
fi

if [ -d "$NEW_PREFIX" ] && [ ! -x "$NEW_PREFIX/bin/python" ]; then
    echo "Removing incomplete prefix $NEW_PREFIX"
    rm -rf "$NEW_PREFIX"
fi
if [ ! -x "$NEW_PREFIX/bin/python" ]; then
    echo "Copying $UMA_PREFIX"
    echo "into    $NEW_PREFIX"
    cp -a "$UMA_PREFIX" "$NEW_PREFIX"
fi
if [ ! -f "$WHEEL_DIR/fairchem_core-1.10.0-py3-none-any.whl" ]; then
    echo "Missing offline wheels in $WHEEL_DIR"
    exit 1
fi

PY="$NEW_PREFIX/bin/python"
echo "torch: $("$PY" -c 'import torch; print(torch.__version__)')"
"$PY" -m pip install --no-index --find-links "$WHEEL_DIR" --no-deps \
    fairchem-core==1.10.0 e3nn==0.5.8 opt_einsum opt_einsum_fx

"$PY" - <<'PY'
import e3nn
import fairchem.core.models.escn.escn
import fairchem.core.models.equiformer_v2.equiformer_v2
from fairchem.core.common.registry import registry
print("e3nn", e3nn.__version__)
print("escn", registry.get_model_class("escn"))
print("equiformer", registry.get_model_class("equiformer_v2_backbone"))
PY

ENV_FILE="$ROOT/.env"
touch "$ENV_FILE"
append_export() {
    local key="$1"
    local value="$2"
    if grep -q "^export ${key}=" "$ENV_FILE"; then
        echo "$key already set in .env"
    else
        printf 'export %s="%s"\n' "$key" "$value" >> "$ENV_FILE"
        echo "added $key to .env"
    fi
}
append_export FAIRCHEM1_PYTHON "$PY"
append_export ESCN_CHECKPOINT "$CKPT_DIR/eSCN-S2EF-ODAC.pt"
append_export EQUIFORMER_V2_CHECKPOINT "$CKPT_DIR/EquiformerV2-31M-S2EF-ODAC.pt"

for file in "$CKPT_DIR/eSCN-S2EF-ODAC.pt" "$CKPT_DIR/EquiformerV2-31M-S2EF-ODAC.pt"; do
    if [ ! -f "$file" ]; then
        echo "Checkpoint not on this machine yet: $file"
        echo "Copy both files into $CKPT_DIR before submitting."
        exit 0
    fi
done

echo "Fairchem 1 environment is ready: $PY"
echo "Submit with: bash after_break/ablation_15_trainable_mpnn/pragya/submit.sh escn"
echo "and:         bash after_break/ablation_15_trainable_mpnn/pragya/submit.sh equiformer_v2"
