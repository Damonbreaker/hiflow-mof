#!/usr/bin/env bash
# Step 1 of the JEPA premise test: several seeds of the energy task, checkpoints saved.
#   CACHE=<dir with rep_*.pt> bash after_break/ablation_24_representations/run_seeds.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
D=after_break/ablation_24_representations
CACHE="${CACHE:?set CACHE}"
PY="${PY:-python}"
mkdir -p "$D/runs_seeds" "$D/logs"
queue() {  # queue <gpu> <rep>
    for seed in ${SEEDS:-0 1 2}; do
        CUDA_VISIBLE_DEVICES="$1" "$PY" -u -W ignore "$D/train_repr.py" --cache-dir "$CACHE" --rep "$2" --task energy \
            --epochs 30 --patience 8 --seed "$seed" --tag "_s$seed" --save-model --out-dir "$D/runs_seeds" \
            > "$D/logs/${2}_energy_s$seed.log" 2>&1
    done
}
queue "${GPU_A:-0}" hier &
queue "${GPU_B:-1}" atom &
wait
echo seeds done
