#!/usr/bin/env bash
# Run every representation on both tasks. Two queues so two GPUs work in parallel.
#   CACHE=<dir with rep_*.pt> bash after_break/ablation_24_representations/run_all.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
D=after_break/ablation_24_representations
CACHE="${CACHE:?set CACHE}"
PY="${PY:-python}"
EP="${EPOCHS:-30}"
mkdir -p "$D/runs" "$D/logs"
queue() {  # queue <gpu> <task> <reps...>
    local gpu="$1" task="$2"; shift 2
    for rep in "$@"; do
        CUDA_VISIBLE_DEVICES="$gpu" "$PY" -u -W ignore "$D/train_repr.py" --cache-dir "$CACHE" --rep "$rep" --task "$task" \
            --epochs "$EP" --patience 8 --out-dir "$D/runs" > "$D/logs/${rep}_${task}.log" 2>&1
    done
}
queue "${GPU_A:-0}" energy bag_atom bag_block net block atom hier &
queue "${GPU_B:-1}" dn scalar bag_atom bag_block net block atom hier &
wait
echo all done
