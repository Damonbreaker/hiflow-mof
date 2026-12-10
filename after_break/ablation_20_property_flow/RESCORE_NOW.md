# Rescore Ab20 gens (num_nodes fix)

## Sync from laptop

```bash
PC=/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE='chz258281@pragya.iitd.ac.in'
PIPE_R='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

cd "$PC"
rsync -avz \
  after_break/ablation_20_property_flow/score_generated.py \
  after_break/ablation_20_property_flow/summarize_beats.py \
  after_break/ablation_20_property_flow/pragya/score.pbs \
  after_break/ablation_20_property_flow/pragya/submit.sh \
  after_break/ablation_20_property_flow/pragya/env.sh \
  after_break/ablation_20_property_flow/pragya/energy_start.pbs \
  after_break/ablation_20_property_flow/pragya/property_start.pbs \
  "$REMOTE:$PIPE_R/after_break/ablation_20_property_flow/"
# note: score.pbs/submit/env go under pragya/ — use directory sync:
rsync -avz after_break/ablation_20_property_flow/pragya/ \
  "$REMOTE:$PIPE_R/after_break/ablation_20_property_flow/pragya/"
rsync -avz after_break/ablation_20_property_flow/score_generated.py \
  after_break/ablation_20_property_flow/summarize_beats.py \
  "$REMOTE:$PIPE_R/after_break/ablation_20_property_flow/"
```

## On PRAGYA

```bash
cd ~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline
source /etc/profile.d/pbs.sh

qdel 221968 2>/dev/null
grep -n num_nodes after_break/ablation_20_property_flow/score_generated.py
# must show: num_nodes=n

export ABL20_FD=1 ABL20_N_TOL=10 FORCE=1
export ABL20_LABELS=$PWD/after_break/ablation_20_property_flow/labels/mof_labels_ext.csv

# Skip gen (eval_gen.pt exists) → score + BEATS
ABL20_PROP=h2o_up_mean bash after_break/ablation_20_property_flow/pragya/submit.sh energy_start
ABL20_PROP=h2o_up_mean bash after_break/ablation_20_property_flow/pragya/submit.sh property_start
ABL20_PROP=co2_h2o_log_ratio bash after_break/ablation_20_property_flow/pragya/submit.sh energy_start
ABL20_PROP=co2_h2o_log_ratio bash after_break/ablation_20_property_flow/pragya/submit.sh property_start

qstat -u $USER | grep ab20
```

When done:
```bash
for f in after_break/ablation_20_property_flow/BEATS_*.json; do
  echo "==== $f"; python3 -c "import json;d=json.load(open('$f'));print('met',d.get('objective_met'));print(d.get('best'))"
done
ls hydra/singlerun/ablation_20_*/stage3_flow/gen_g*/scores.json | wc -l
# expect 16
```
