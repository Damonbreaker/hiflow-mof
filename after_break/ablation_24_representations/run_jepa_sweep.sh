#!/usr/bin/env bash
# One-factor-at-a-time sweep around a base JEPA config, jobs shared by two GPU workers.
#   CACHE=<dir with rep_*.pt> PY=<python> bash after_break/ablation_24_representations/run_jepa_sweep.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
D=after_break/ablation_24_representations
CACHE="${CACHE:?set CACHE}"
PY="${PY:-python}"
OUT="$D/runs_jepa"
mkdir -p "$OUT" "$D/logs_jepa"
A0="$D/runs_seeds/atom_energy_s0.pt"
H0="$D/runs_seeds/hier_energy_s0.pt"
BASE="--rep atom --init-ckpt $A0 --mask 0.5 --noise 0.1 --ema 0.99 --beta 1 --rank-max 5"
JOBS=(
  "base|$BASE"
  "mask0|$BASE --mask 0"
  "mask25|$BASE --mask 0.25"
  "mask75|$BASE --mask 0.75"
  "mask100|$BASE --mask 1.0 --noise 0"
  "noise0|$BASE --noise 0"
  "noise50|$BASE --noise 0.5"
  "ema90|$BASE --ema 0.9"
  "ema999|$BASE --ema 0.999"
  "beta01|$BASE --beta 0.1"
  "beta10|$BASE --beta 10"
  "rank50|$BASE --rank-max 50"
  "scratch|--rep atom --mask 0.5 --noise 0.1 --ema 0.99 --beta 1 --rank-max 5"
  "hier|--rep hier --init-ckpt $H0 --mask 0.5 --noise 0.1 --ema 0.99 --beta 1 --rank-max 5"
  "block|--rep block --mask 0.5 --noise 0.1 --ema 0.99 --beta 1 --rank-max 5"
)
worker() {  # worker <gpu> <parity>
    local i=0
    for job in "${JOBS[@]}"; do
        if [ $((i % 2)) -eq "$2" ] && [ ! -f "$OUT/${job%%|*}.json" ]; then
            tag="${job%%|*}"
            CUDA_VISIBLE_DEVICES="$1" "$PY" -u -W ignore "$D/jepa_train.py" --cache-dir "$CACHE" --tag "$tag" \
                --out-dir "$OUT" --epochs "${EPOCHS:-20}" ${job#*|} > "$D/logs_jepa/$tag.log" 2>&1
        fi
        i=$((i + 1))
    done
}
worker 0 0 &
worker 1 1 &
wait
echo jepa sweep done
