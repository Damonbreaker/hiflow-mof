#!/bin/bash
# Put e3nn 0.4.4 on a side path for MACE only.
# Do not pip-install this pin into miniconda_cdvae_uma. UMA jobs use e3nn 0.5.
set -euo pipefail
cd "${PBS_O_WORKDIR:-$PWD}"
source pragya/common_env.sh
source after_break/ablation_15_trainable_mpnn/pragya/env.sh

WHEEL_DIR="$PIPELINE_ROOT/checkpoints/odac_mpnn/wheels"
TARGET="$PIPELINE_ROOT/checkpoints/odac_mpnn/mace_py"
WHEEL="$WHEEL_DIR/e3nn-0.4.4-py3-none-any.whl"
test -f "$WHEEL" || { echo "Missing $WHEEL"; exit 1; }
mkdir -p "$TARGET"
"$JOINT_PYTHON" -m pip install --no-index --no-deps --target "$TARGET" "$WHEEL"
PYTHONPATH="$TARGET${PYTHONPATH:+:$PYTHONPATH}" "$JOINT_PYTHON" -c 'import e3nn; print(e3nn.__version__); print(e3nn.__file__)'
