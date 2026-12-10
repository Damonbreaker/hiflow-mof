#!/bin/bash
# Shared runtime setup for Pragya joint and baseline PBS jobs.

set -euo pipefail

PIPELINE_ROOT="${PIPELINE_ROOT:-${PBS_O_WORKDIR:-$PWD}}"
cd "$PIPELINE_ROOT"

if [ -f .env ]; then
    set -a
    source .env
    set +a
    PIPELINE_ROOT="${PIPELINE_ROOT:-${PROJECT_ROOT:-$PBS_O_WORKDIR}}"
    cd "$PIPELINE_ROOT"
fi

export PIPELINE_ROOT
export PYTHONUNBUFFERED=1

# .env may set HYDRA_JOBS='$PROJECT_ROOT/hydra' without shell expansion.
if [[ "${HYDRA_JOBS:-}" == *'$PROJECT_ROOT'* ]]; then
    HYDRA_JOBS="${HYDRA_JOBS//\$PROJECT_ROOT/$PIPELINE_ROOT}"
fi
if [[ "${WANDB_DIR:-}" == *'$PROJECT_ROOT'* ]]; then
    WANDB_DIR="${WANDB_DIR//\$PROJECT_ROOT/$PIPELINE_ROOT}"
fi
export HYDRA_JOBS="${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}"
export WANDB_DIR="${WANDB_DIR:-$PIPELINE_ROOT/wandb}"
# Canonical CDVAE has this historical misspelling in its Hydra config.
export WABDB_DIR="$WANDB_DIR"
export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
# Default offline. Online needs outbound HTTPS from *this* host (usually a
# compute node). On IITD Pragya, login-node proxy auth often does not cover
# compute nodes — prefer offline train + `pragya/wandb_sync.sh` on a login node.
if [ "$WANDB_MODE" = "online" ] && [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WANDB_MODE=online but WANDB_API_KEY empty; forcing offline."
    export WANDB_MODE=offline
fi
if [ "$WANDB_MODE" = "online" ]; then
    if [ -f "${HOME}/bin/pbs_proxy_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${HOME}/bin/pbs_proxy_env.sh"
        echo "Loaded IITD proxy env from ~/bin/pbs_proxy_env.sh"
    elif [ -f "${PIPELINE_ROOT}/pragya/pbs_proxy_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${PIPELINE_ROOT}/pragya/pbs_proxy_env.sh"
        echo "Loaded IITD proxy env from pragya/pbs_proxy_env.sh"
    else
        echo "NOTE: no pbs_proxy_env.sh found; online WandB may fail without proxy."
    fi
    _wandb_net_ok=0
    if command -v curl >/dev/null 2>&1; then
        if curl -fsS --connect-timeout 5 --max-time 10 \
            https://api.wandb.ai/healthz >/dev/null 2>&1; then
            _wandb_net_ok=1
        fi
    elif [ -x "${HOME}/bin/iitd-proxy" ]; then
        if "${HOME}/bin/iitd-proxy" check >/dev/null 2>&1; then
            _wandb_net_ok=1
        fi
    fi
    if [ "$_wandb_net_ok" -ne 1 ]; then
        echo "WARN: no reachable WandB/internet on $(hostname); forcing WANDB_MODE=offline."
        echo "      Keep training offline; on a login node with proxy run: bash pragya/wandb_sync.sh"
        export WANDB_MODE=offline
    else
        echo "Online WandB check OK on $(hostname)"
    fi
    unset _wandb_net_ok
fi

pbs_banner() {
    echo "=== $(date '+%Y-%m-%d %H:%M:%S') $* ==="
}
export FAIRCHEM_CACHE_DIR="${FAIRCHEM_CACHE_DIR:-$HOME/~scratch/huggingface/fairchem_cache}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

DEFAULT_JOINT_PY="$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python"
DEFAULT_CDVAE_PY="$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae/bin/python"
# Official ixsluo CrystalFlow README env (conda create -n crystalflow python=3.11.9)
DEFAULT_CRYSTALFLOW_PY="$HOME/.conda/envs/crystalflow/bin/python"
export JOINT_PYTHON="${JOINT_PYTHON:-$DEFAULT_JOINT_PY}"
if [ -n "${CDVAE_PYTHON:-}" ] && [ -x "$CDVAE_PYTHON" ]; then
    : # keep explicit .env value
elif [ -x "$DEFAULT_CDVAE_PY" ]; then
    export CDVAE_PYTHON="$DEFAULT_CDVAE_PY"
elif [ -x "$JOINT_PYTHON" ]; then
    echo "NOTE: miniconda_cdvae not found; CDVAE baseline uses JOINT_PYTHON (shared UMA env)."
    export CDVAE_PYTHON="$JOINT_PYTHON"
    export CDVAE_SHARED_UMA_ENV=1
else
    export CDVAE_PYTHON="${CDVAE_PYTHON:-$DEFAULT_CDVAE_PY}"
fi
# Prefer dedicated crystalflow conda env; never silently fall back to UMA joint env.
if [ -n "${CRYSTALFLOW_PYTHON:-}" ] && [ -x "$CRYSTALFLOW_PYTHON" ]; then
    : # keep explicit .env / PBS override
elif [ -x "$DEFAULT_CRYSTALFLOW_PY" ]; then
    export CRYSTALFLOW_PYTHON="$DEFAULT_CRYSTALFLOW_PY"
else
    export CRYSTALFLOW_PYTHON="${CRYSTALFLOW_PYTHON:-$DEFAULT_CRYSTALFLOW_PY}"
    echo "NOTE: dedicated crystalflow env not found at $DEFAULT_CRYSTALFLOW_PY"
    echo "      Activate/create it, or set CRYSTALFLOW_PYTHON in .env"
fi

if [ -z "${UMA_EMBEDDINGS_ROOT:-}" ]; then
    if [ -d "$PIPELINE_ROOT/perov_uma_forward/outputs/uma_embeddings" ]; then
        UMA_EMBEDDINGS_ROOT="$PIPELINE_ROOT/perov_uma_forward/outputs/uma_embeddings"
    else
        UMA_EMBEDDINGS_ROOT="$PIPELINE_ROOT/outputs/uma_embeddings"
    fi
fi
export UMA_EMBEDDINGS_ROOT

mkdir -p "$HYDRA_JOBS" "$WANDB_DIR" "$PIPELINE_ROOT/pragya/logs"

# Hydra treats unquoted '/' in override values as nesting; quote filesystem paths.
hydra_path_override() {
    local key="$1"
    local value="$2"
    printf '%s='\''%s'\''' "$key" "$value"
}

write_baseline_env() {
    # Usage: write_baseline_env <baseline_root> [--self-contained]
    # --self-contained: also point HYDRA_JOBS/WANDB_DIR under the baseline (CrystalFlow paper layout).
    local root="$1"
    local mode="${2:-}"
    if [ "$mode" = "--self-contained" ]; then
        mkdir -p "$root/hydra" "$root/log"
        # Match ixsluo README + upstream .env.template (WABDB_DIR typo + WANDB_DIR).
        cat > "$root/.env" <<EOF
PROJECT_ROOT=$root
HYDRA_JOBS=$root/hydra
WABDB_DIR=$root/log
WANDB_DIR=$root/log
EOF
        export PROJECT_ROOT="$root"
        export HYDRA_JOBS="$root/hydra"
        export WANDB_DIR="$root/log"
        export WABDB_DIR="$root/log"
    else
        printf 'PROJECT_ROOT=%s\n' "$root" > "$root/.env"
        export PROJECT_ROOT="$root"
    fi
}

export_joint_uma_embed_paths() {
    local dataset_stem="$1"
    export JOINT_UMA_EMBED_TRAIN="$UMA_EMBEDDINGS_ROOT/$dataset_stem/train_uma_l012.pt"
    export JOINT_UMA_EMBED_VAL="$UMA_EMBEDDINGS_ROOT/$dataset_stem/val_uma_l012.pt"
    export JOINT_UMA_EMBED_TEST="$UMA_EMBEDDINGS_ROOT/$dataset_stem/test_uma_l012.pt"
}

echo "PIPELINE_ROOT=$PIPELINE_ROOT"
echo "UMA_EMBEDDINGS_ROOT=$UMA_EMBEDDINGS_ROOT"
echo "JOINT_PYTHON=$JOINT_PYTHON"
echo "CDVAE_PYTHON=$CDVAE_PYTHON"
echo "CRYSTALFLOW_PYTHON=$CRYSTALFLOW_PYTHON"
echo "HYDRA_JOBS=$HYDRA_JOBS"
echo "WANDB_MODE=$WANDB_MODE"
echo "WANDB_API_KEY_present=$([ -n "${WANDB_API_KEY:-}" ] && echo true || echo false)"
hostname
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi || echo "nvidia-smi found no GPU on this node (OK for CPU-only jobs)"
else
    echo "nvidia-smi not available on this host (OK on login nodes)"
fi
