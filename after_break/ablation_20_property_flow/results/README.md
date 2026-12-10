# Ablation 20 — property retrieval & “beats neighbour”

Success rule for RetFlow on uptake: on **unseen parents**,
`frac_flow_beats_retrieval_sur` (and ideally `_label`) **> 0.5**.

## Local go/no-go (already run)

| setting | property | test/unseen median \|Δy\| | frac \|Δy\|≤0.1 | near-copy proxy | suggest flow? |
|---|---|---:|---:|---:|---|
| property-nearest | H₂O | 0.010 | **0.975** | 0.046 | no (y saturated) |
| property-nearest | CO₂ | 0.005 | **0.930** | 0.066 | no (y saturated) |
| **energy-nearest start** | **H₂O** | **0.147** | **0.404** | 0.225 | **yes** |
| energy-nearest start | CO₂ | 0.067 | 0.623 | 0.205 | yes (less headroom) |

Files: `*_retrieval_fd.json`, `*_energy_start_fd.json`. Surrogates: `../surrogates/*_comp.json`.

**Takeaway:** property-nearest neighbours already hit uptake for ~93–98% of queries, so flow cannot “beat neighbour on y” under that retrieval rule. The experiment that can is **DFT-energy nearest start + condition flow on uptake y** (H₂O first).

## PRAGYA (H₂O, family-disjoint, energy-start gen)

```bash
# 1) train property-conditioned RetFlow (prep → stage2 → critic → stage3)
ABL20_PROP=h2o_up_mean ABL20_FD=1 bash after_break/ablation_20_property_flow/pragya/submit.sh all

# 2) after train.pt exists, build a DFT-energy retrieval cloud from the *source* ODAC cache
#    (formation_energy_per_atom * N), not the property-remapped cloud:
PYTHONPATH=. $JOINT_PYTHON -u after_break/scripts/build_property_cloud.py \
  --train-cache $ODAC_SRC/train.pt \
  --labeled-csv data/odac_nle150_prop_h2o_up_mean_fd/train.csv \
  --output after_break/ablation_20_property_flow/clouds/dft_energy_cloud_h2o_fd.pt

# 3) generate with energy starts (queries already carry retrieval_energy)
ABL20_PROP=h2o_up_mean ABL20_FD=1 \
ABL20_RETRIEVAL_CLOUD=$PWD/after_break/ablation_20_property_flow/clouds/dft_energy_cloud_h2o_fd.pt \
GEN_SUFFIX=_energy_start \
  bash after_break/ablation_20_property_flow/pragya/submit.sh gen

# 4) score → results table with frac beat neighbour
ABL20_PROP=h2o_up_mean ABL20_FD=1 \
ABL20_RETRIEVAL_CLOUD=$PWD/after_break/ablation_20_property_flow/clouds/dft_energy_cloud_h2o_fd.pt \
  bash after_break/ablation_20_property_flow/pragya/submit.sh score
```

Then CO₂ the same with `ABL20_PROP=co2_up_mean`.
