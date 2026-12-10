#!/usr/bin/env bash
# Sweep for jepa_uma.py (frozen UMA features + adapter, energy-gap neighbours); 4 workers, 2 per GPU.
#   CACHE=<dir with rep_*.pt and uma_*.pt> PY=<python> bash after_break/ablation_24_representations/run_jepa_uma_sweep.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
D=after_break/ablation_24_representations
CACHE="${CACHE:?set CACHE}"
PY="${PY:-python}"
OUT="$D/runs_jepa_uma"
mkdir -p "$OUT" "$D/logs_jepa_uma"
EG="0,2,5,10,20"
BASE="--encoder uma --gap 5 --mask 0.25 --noise 0 --ema 0.999 --beta 1 --rank-max 5 --eval-gaps $EG"
JOBS=(
  "base|$BASE"
  "gap0|$BASE --gap 0"
  "gap1|$BASE --gap 1"
  "gap2|$BASE --gap 2"
  "gap10|$BASE --gap 10"
  "gap20|$BASE --gap 20"
  "mask0|$BASE --mask 0"
  "mask50|$BASE --mask 0.5"
  "mask100|$BASE --mask 1.0"
  "noise10|$BASE --noise 0.1"
  "noise50|$BASE --noise 0.5"
  "ema99|$BASE --ema 0.99"
  "beta01|$BASE --beta 0.1"
  "beta10|$BASE --beta 10"
  "h256|$BASE --hidden 256"
  "rank50|$BASE --rank-max 50"
  "mpnn_gap5|--encoder mpnn --rep atom --gap 5 --mask 0.25 --noise 0 --ema 0.999 --beta 1 --rank-max 5 --eval-gaps $EG --epochs 20"
  "mpnn_gap0|--encoder mpnn --rep atom --gap 0 --mask 0.25 --noise 0 --ema 0.999 --beta 1 --rank-max 5 --eval-gaps $EG --epochs 20"
)
worker() {  # worker <gpu> <slot of 4>
    local i=0
    for job in "${JOBS[@]}"; do
        tag="${job%%|*}"
        if [ $((i % 4)) -eq "$2" ] && [ ! -f "$OUT/$tag.json" ]; then
            CUDA_VISIBLE_DEVICES="$1" "$PY" -u -W ignore "$D/jepa_uma.py" --cache-dir "$CACHE" --tag "$tag" \
                --out-dir "$OUT" ${EPOCHS:+--epochs $EPOCHS} ${job#*|} > "$D/logs_jepa_uma/$tag.log" 2>&1
        fi
        i=$((i + 1))
    done
}
worker 0 0 &
worker 1 1 &
worker 0 2 &
worker 1 3 &
wait
echo jepa-uma sweep done
