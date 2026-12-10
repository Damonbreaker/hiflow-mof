#!/usr/bin/env bash
# Round 2: fixed 30 epochs, no early stopping, ema 0.999, mask ratio is the only factor.
#   CACHE=<dir> PY=<python> bash after_break/ablation_24_representations/run_jepa_round2.sh
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
D=after_break/ablation_24_representations; CACHE="${CACHE:?}"; PY="${PY:-python}"
mkdir -p "$D/runs_jepa2" "$D/logs_jepa"
BASE="--rep atom --init-ckpt $D/runs_seeds/atom_energy_s0.pt --noise 0 --ema 0.999 --beta 1 --rank-max 5 --epochs 30 --patience 1000"
q() { g=$1; shift; for m in "$@"; do
  CUDA_VISIBLE_DEVICES=$g "$PY" -u -W ignore "$D/jepa_train.py" --cache-dir "$CACHE" --tag "r2_mask$m" --out-dir "$D/runs_jepa2" $BASE --mask "$m" > "$D/logs_jepa/r2_mask$m.log" 2>&1
done; }
q 0 0 0.5 &
q 1 0.25 1.0 &
wait; echo round2 done
