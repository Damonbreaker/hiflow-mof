# Ablation 6: property cloud, then the existing Stage 2 and a new Stage 3 start

Stage 2 is the finished ablation-1 flat run (`stage2_props`). This study does not train it again.

The cloud is the ODAC training set keyed by total energy (`formation_energy_per_atom * natoms`). A query energy returns the 5 nearest training crystals.

Stage 3 is a new flow. For each crystal being learned, the start is one of the 5 other training crystals with the same atom count and the closest total energy. Coordinates are copied from that crystal. Composition features and lattice lengths/angles are 60% that crystal and 40% the Stage 2 prediction of the crystal being learned. The flow target is still the crystal being learned. Same atom count is required so the flow can pair atoms. `cloud_neighbor_used` in the log should stay near 1, and `cloud_energy_gap` is the mean absolute energy difference of the chosen neighbor.

Generation takes a test-set total energy, returns 5 training crystals of any atom count, runs Stage 2 on each crystal's UMA embedding, and uses that crystal's atom count and coordinates. The same 60/40 blend is applied, then the Stage 3 ODE runs. Default is 8 queries (40 crystals). `GEN_QUERIES=200` writes 1000 crystals. Submit generation only after Stage 3 has saved an `epoch=*.ckpt`.

```bash
LOCAL=/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
ROOT='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'
REMOTE=chz258281@pragya.iitd.ac.in

scp "$LOCAL/after_break/seq_flow.py" "$REMOTE:$ROOT/after_break/seq_flow.py"
scp "$LOCAL/after_break/property_cloud.py" "$REMOTE:$ROOT/after_break/property_cloud.py"
scp "$LOCAL/after_break/conf/model/ab6_stage3_property_cloud.yaml" \
    "$REMOTE:$ROOT/after_break/conf/model/ab6_stage3_property_cloud.yaml"
scp "$LOCAL/after_break/scripts/build_property_cloud.py" \
    "$LOCAL/after_break/scripts/generate_property_cloud.py" \
    "$REMOTE:$ROOT/after_break/scripts/"
scp -r "$LOCAL/after_break/ablation_6_property_cloud" \
    "$REMOTE:$ROOT/after_break/"
```

On PRAGYA, from the pipeline root (`cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"`):

```bash
bash after_break/ablation_6_property_cloud/pragya/submit.sh stage3
```

After that job prints `Ablation-6 Stage 3 done`:

```bash
bash after_break/ablation_6_property_cloud/pragya/submit.sh gen
```
