#!/bin/bash
# Create a local Python environment inside this folder (no parent repo needed).
set -euo pipefail

PACK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PACK_ROOT"

VENV_DIR="${VENV_DIR:-$PACK_ROOT/.venv}"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating venv at $VENV_DIR"
    python3 -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install -U pip wheel

echo ""
echo "Install PyTorch + PyG for your CUDA, then:"
echo "  pip install -r requirements.txt"
echo "  pip install fairchem-core   # or your validated FairChem package"
echo ""
echo "Activate later with:"
echo "  source $VENV_DIR/bin/activate"
