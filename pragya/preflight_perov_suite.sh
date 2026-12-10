#!/usr/bin/env bash
# Verify Perov comparison suite is ready before qsub.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
FAIL=0

say_ok() { echo "OK  $1"; }
say_fail() { echo "FAIL $1"; FAIL=1; }

echo "=== preflight perov comparison suite ==="
echo "ROOT=$ROOT"

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

if [ "${WANDB_MODE:-offline}" = "online" ]; then
    say_fail "WANDB_MODE=online (use offline on PBS: sed -i 's/WANDB_MODE=online/WANDB_MODE=offline/' .env)"
else
    say_ok "WANDB_MODE=${WANDB_MODE:-offline}"
fi

if grep -q "WandbLogger online failed" "$ROOT/diffcsp/run.py"; then
    say_ok "joint diffcsp/run.py has WandB fallback"
else
    say_fail "sync diffcsp/run.py (WandB offline fallback missing)"
fi

CF_YAML="$ROOT/baselines/crystalflow/conf/data/perov_5.yaml"
CF_DATA="$ROOT/baselines/crystalflow/data/perov_5/train.csv"
CF_PY="${CRYSTALFLOW_PYTHON:-$HOME/.conda/envs/crystalflow/bin/python}"
PROP_COUNT=$(grep -c 'properties: ${data.properties}' "$CF_YAML" 2>/dev/null || true)
if [ "$PROP_COUNT" -ge 3 ]; then
    say_ok "crystalflow perov_5.yaml passes properties to datasets ($PROP_COUNT splits)"
else
    say_fail "sync baselines/crystalflow/conf/data/perov_5.yaml (need properties on train/val/test)"
fi
if [ -f "$CF_DATA" ]; then
    say_ok "crystalflow data/perov_5/train.csv present (GitHub layout)"
else
    say_fail "missing $CF_DATA — run bash pragya/sync_crystalflow_baseline_data.sh"
fi
if [ -x "$CF_PY" ]; then
    say_ok "CRYSTALFLOW_PYTHON executable ($CF_PY)"
else
    say_fail "CRYSTALFLOW_PYTHON not executable: $CF_PY (use conda env crystalflow, not UMA joint)"
fi

if grep -q "activation_resolver" "$ROOT/baselines/cdvae/cdvae/pl_modules/gnn.py"; then
    say_ok "cdvae gnn.py PyG swish compat patch present"
else
    say_fail "sync baselines/cdvae/cdvae/pl_modules/gnn.py"
fi

if grep -q "TQDMProgressBar" "$ROOT/baselines/cdvae/cdvae/run.py"; then
    say_ok "cdvae run.py Lightning 2.x Trainer compat (TQDMProgressBar)"
else
    say_fail "sync baselines/cdvae/cdvae/run.py (Lightning 2.x Trainer fix)"
fi

if grep -q 'pl_trainer.accelerator = "cpu"' "$ROOT/baselines/crystalflow/diffcsp/run.py"; then
    say_ok "crystalflow run.py fast_dev_run uses CPU (login-node smoke)"
else
    say_fail "sync baselines/crystalflow/diffcsp/run.py (fast_dev_run CPU fix)"
fi

if [ -x "${JOINT_PYTHON:-}" ]; then
    if PYTHONPATH="$ROOT/baselines/cdvae" "$JOINT_PYTHON" "$ROOT/pragya/check_cdvae_baseline.py"; then
        say_ok "CDVAE import chain"
    else
        say_fail "CDVAE import chain (run check_cdvae_baseline.py)"
    fi
else
    say_fail "JOINT_PYTHON not executable: ${JOINT_PYTHON:-unset}"
fi

for split in train val test; do
    embed="$UMA_EMBEDDINGS_ROOT/perov_5/${split}_uma_l012.pt"
    if [ -f "$embed" ]; then
        say_ok "UMA embed $split"
    else
        say_fail "missing $embed"
    fi
done

echo
if [ "$FAIL" -ne 0 ]; then
    echo "Preflight FAILED — fix above before qsub."
    exit 1
fi
echo "Preflight PASSED — safe to qsub Perov jobs."
