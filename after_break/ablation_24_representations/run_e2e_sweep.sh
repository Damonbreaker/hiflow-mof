#!/usr/bin/env bash
# One-factor-at-a-time sweep of the end-to-end JEPA (jepa_e2e.py) around the default config.
#   CACHE=<dir with rep_*.pt> PY=<python> bash after_break/ablation_24_representations/run_e2e_sweep.sh
# Jobs run 4 at a time, alternating the two GPUs. Results: runs_e2e/<name>.json, logs_e2e/<name>.log
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
D=after_break/ablation_24_representations
CACHE="${CACHE:?set CACHE}"
PY="${PY:-python}"
INIT="$D/runs_seeds/atom_energy_s0.pt"
mkdir -p "$D/runs_e2e" "$D/logs_e2e"
cfg() {  # name args...
    echo "$*"
}
{
cfg blind        --blind
cfg mask0        --mask 0
cfg mask25       --mask 0.25
cfg mask75       --mask 0.75
cfg mask90       --mask 0.9
cfg noise05      --mask 0 --noise 0.5
cfg noise10      --mask 0 --noise 1.0
cfg mask50noise05 --mask 0.5 --noise 0.5
cfg lame0        --lam-e 0
cfg lame01       --lam-e 0.1
cfg lame10       --lam-e 10
cfg lama0        --lam-a 0
cfg anchor_teacher --anchor teacher
cfg anchor_none  --anchor none --lam-a 0
cfg ema09        --ema 0.9
cfg ema0999      --ema 0.999
cfg shared       --ema -1
cfg offset0      --offset-frac 0
cfg offset1      --offset-frac 1
cfg pred0        --pred-layers 0
cfg pred4        --pred-layers 4
cfg ep40         --epochs 40
cfg lr2e4        --lr 2e-4
cfg lr1e3        --lr 1e-3
cfg init_blind   --blind --init $INIT
cfg init_mask75  --mask 0.75 --init $INIT
cfg init_noise05 --mask 0 --noise 0.5 --init $INIT
} | {
i=0
while read -r name rest; do
    [ -f "$D/runs_e2e/$name.json" ] && continue
    echo "$((i % 2)) $name $rest"
    i=$((i + 1))
done
} | xargs -P 4 -L 1 bash -c '
gpu=$0; name=$1; shift
CUDA_VISIBLE_DEVICES=$gpu '"$PY"' -u -W ignore '"$D"'/jepa_e2e.py --cache-dir '"$CACHE"' --out '"$D"'/runs_e2e/$name.json "$@" > '"$D"'/logs_e2e/$name.log 2>&1
echo "done $name"
'
echo sweep done
