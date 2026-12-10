#!/bin/bash
# Run the full pipeline from this pack only (no parent repo).
set -euo pipefail

PACK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PACK_ROOT"

if [ ! -f "$PACK_ROOT/bootstrap.py" ]; then
    echo "ERROR: missing bootstrap.py — copy the full perov_uma_forward/ folder"
    exit 1
fi

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

# Only this folder on PYTHONPATH; block user-site & stale PROJECT_ROOT.
export PYTHONPATH="$PACK_ROOT"
unset PROJECT_ROOT
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1

if [ -x "$PACK_ROOT/.venv/bin/python" ]; then
    PY="$PACK_ROOT/.venv/bin/python"
elif [ -n "${PYTHON_BIN:-}" ] && [ -x "$PYTHON_BIN" ]; then
    PY="$PYTHON_BIN"
else
    echo "ERROR: no Python found. Run ./setup_env.sh and install requirements.txt"
    echo "  Or set PYTHON_BIN=/path/to/python"
    exit 1
fi

STEP="${1:-all}"
shift || true

case "$STEP" in
    1|dataset)
        exec "$PY" "$PACK_ROOT/scripts/01_test_cryst_dataset.py" "$@"
        ;;
    2|uma-smoke)
        exec "$PY" "$PACK_ROOT/scripts/02_uma_forward.py" --device cuda --batch-size 4 "$@"
        ;;
    3|embed)
        exec "$PY" "$PACK_ROOT/scripts/03_save_uma_embeddings.py" --device cuda --batch-size 8 --overwrite "$@"
        ;;
    all)
        "$PY" "$PACK_ROOT/scripts/01_test_cryst_dataset.py"
        "$PY" "$PACK_ROOT/scripts/02_uma_forward.py" --device cuda --batch-size 4
        "$PY" "$PACK_ROOT/scripts/03_save_uma_embeddings.py" --device cuda --batch-size 8 --overwrite
        ;;
    check)
        exec "$PY" "$PACK_ROOT/scripts/check_env.py" "$@"
        ;;
    *)
        echo "Usage: ./run.sh {check|1|2|3|all} [extra args...]"
        exit 1
        ;;
esac
