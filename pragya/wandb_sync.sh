#!/usr/bin/env bash
# Sync offline WandB runs to wandb.ai from a Pragya *login* node with proxy.
# Use while / after PBS jobs that train with WANDB_MODE=offline.
#
# Setup (once):
#   tmux new -s proxy; iitd-proxy on   # leave running
#   eval "$(iitd-proxy env)"; wandb login
#
# Near-live (another shell):
#   watch -n 120 'bash pragya/wandb_sync.sh'
#
# Or once:
#   bash pragya/wandb_sync.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  source .env
  set +a
fi

if [[ "${WANDB_DIR:-}" == *'$PROJECT_ROOT'* ]]; then
  WANDB_DIR="${WANDB_DIR//\$PROJECT_ROOT/${PROJECT_ROOT:-$ROOT}}"
fi
export WANDB_DIR="${WANDB_DIR:-$ROOT/wandb}"
export WABDB_DIR="$WANDB_DIR"

if [ -f "${HOME}/bin/pbs_proxy_env.sh" ]; then
  # shellcheck disable=SC1091
  source "${HOME}/bin/pbs_proxy_env.sh"
elif [ -f "$ROOT/pragya/pbs_proxy_env.sh" ]; then
  # shellcheck disable=SC1091
  source "$ROOT/pragya/pbs_proxy_env.sh"
fi

if [ -x "${HOME}/bin/iitd-proxy" ]; then
  if ! "${HOME}/bin/iitd-proxy" check >/dev/null 2>&1; then
    echo "ERROR: no internet on $(hostname). Run: iitd-proxy on  (tmux), then eval \"\$(iitd-proxy env)\""
    exit 1
  fi
elif ! curl -fsS --connect-timeout 5 --max-time 10 https://api.wandb.ai/healthz >/dev/null 2>&1; then
  echo "ERROR: cannot reach api.wandb.ai from $(hostname). Activate IITD proxy first."
  exit 1
fi

WANDB_BIN="${WANDB_BIN:-}"
if [ -z "$WANDB_BIN" ]; then
  if command -v wandb >/dev/null 2>&1; then
    WANDB_BIN="$(command -v wandb)"
  elif [ -n "${JOINT_PYTHON:-}" ] && [ -x "${JOINT_PYTHON}" ]; then
    WANDB_BIN="$JOINT_PYTHON -m wandb"
  else
    echo "ERROR: wandb CLI not found; set JOINT_PYTHON or put wandb on PATH"
    exit 1
  fi
fi

mkdir -p "$WANDB_DIR"
echo "Syncing offline runs under WANDB_DIR=$WANDB_DIR"
# Prefer --sync-all when available; fall back to glob.
if $WANDB_BIN sync --help 2>&1 | grep -q -- '--sync-all'; then
  $WANDB_BIN sync --sync-all "$WANDB_DIR"
else
  shopt -s nullglob
  runs=("$WANDB_DIR"/offline-run-*)
  if [ ${#runs[@]} -eq 0 ]; then
    echo "No offline-run-* under $WANDB_DIR (also check hydra/singlerun/*/wandb/)"
    # CrystalFlow/joint often write under the hydra run dir.
    hydra_runs=("$ROOT"/hydra/singlerun/*/wandb/offline-run-*)
    if [ ${#hydra_runs[@]} -gt 0 ]; then
      for r in "${hydra_runs[@]}"; do
        echo "Syncing $r"
        $WANDB_BIN sync "$r"
      done
    fi
  else
    for r in "${runs[@]}"; do
      echo "Syncing $r"
      $WANDB_BIN sync "$r"
    done
  fi
fi
echo "Done. Open https://wandb.ai and project uma-crystal-generation"
