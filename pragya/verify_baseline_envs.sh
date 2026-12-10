#!/usr/bin/env bash
# Find and smoke-test Python envs for joint vs CDVAE baseline on PRAGYA.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CDVAE_ROOT="$ROOT/baselines/cdvae"

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

echo "CDVAE_ROOT=$CDVAE_ROOT"
if [ ! -f "$CDVAE_ROOT/cdvae/pl_modules/gnn.py" ]; then
    echo "ERROR: baselines/cdvae not synced (missing cdvae/pl_modules/gnn.py)"
    echo "Sync baselines/cdvae/ from your workstation."
    exit 1
fi

discover_pythons() {
    local py
    for py in \
        "${CDVAE_PYTHON:-}" \
        "${JOINT_PYTHON:-}" \
        "$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae/bin/python" \
        "$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python" \
        "$ROOT/miniconda_cdvae/bin/python" \
        "$ROOT/miniconda_cdvae_uma/bin/python" \
        "$ROOT/perov_uma_forward/.venv/bin/python"; do
        [ -n "$py" ] && [ -x "$py" ] && printf '%s\n' "$py"
    done
    if [ -d "$HOME/~scratch/Jatin/Proj1" ]; then
        find "$HOME/~scratch/Jatin/Proj1" -path '*/bin/python' -type f 2>/dev/null \
            | head -40
    fi
}

run_cdvae_check() {
    local py="$1"
    PYTHONPATH="$CDVAE_ROOT" "$py" "$ROOT/pragya/check_cdvae_baseline.py"
}

seen=""
pick_cdvae=""
pick_uma=""
pick_cdvae_py=""

while IFS= read -r py; do
    [ -n "$py" ] || continue
    case "$seen" in *"|$py|"*) continue ;; esac
    seen="${seen}|$py|"

    echo "=== $py ==="
    "$py" - <<'PY'
import sys
print("python:", sys.version.replace("\n", " "))
try:
    import fairchem  # noqa: F401
    print("fairchem: OK")
except Exception as exc:
    print("fairchem: absent or FAIL", exc)
PY

    if run_cdvae_check "$py"; then
        if [ -z "$pick_cdvae_py" ]; then pick_cdvae_py="$py"; fi
        if ! "$py" -c "import fairchem" 2>/dev/null; then
            if [ -z "$pick_cdvae" ]; then pick_cdvae="$py"; fi
        fi
    else
        echo "CDVAE baseline check FAILED (see errors above)"
    fi

    if "$py" -c "import fairchem" 2>/dev/null; then
        if [ -z "$pick_uma" ]; then pick_uma="$py"; fi
    fi
    echo
done < <(discover_pythons | sort -u)

echo "Dedicated CDVAE env (no fairchem): ${pick_cdvae:-NOT FOUND}"
echo "Shared env for CDVAE baseline:     ${pick_cdvae_py:-NOT FOUND}"
echo "Recommended JOINT_PYTHON:          ${pick_uma:-NOT FOUND}"

if [ -n "$pick_cdvae" ]; then
    echo
    echo "Add to .env (separate canonical CDVAE env):"
    echo "export CDVAE_PYTHON=\"$pick_cdvae\""
elif [ -n "$pick_cdvae_py" ]; then
    echo
    echo "Add to .env (shared UMA env — only option on this host):"
    echo "export JOINT_PYTHON=\"$pick_cdvae_py\""
    echo "export CDVAE_PYTHON=\"$pick_cdvae_py\""
fi

if [ -z "$pick_cdvae_py" ]; then
    echo
    echo "If deps failed, run: bash pragya/install_offline_missing.sh"
    exit 1
fi
