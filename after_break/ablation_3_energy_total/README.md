# Ablation 3: Stage 1 atom count from `[z, energy_total]`

Four separate runs. Lattice and composition heads still read `z` only. Stage 2 and Stage 3 are not part of this ablation.

| Variant | Pool | N head | Config |
|---------|------|--------|--------|
| `mean` | mean | flat bitwise | `ab1_stage1_n_etot` |
| `attn` | attention | flat bitwise | `ab1_stage1_n_attn_etot` |
| `hmean` | mean | 3 bins of 50, then bitwise residual | `ab1_stage1_n_hier_etot` |
| `hattn` | attention | 3 bins of 50, then bitwise residual | `ab1_stage1_n_hier_attn_etot` |

`energy_total` is standardized with the training-split mean −710.137 eV and standard deviation 222.733 eV, then concatenated to `z` (385 inputs).

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE=chz258281@pragya.iitd.ac.in
ROOT='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

scp after_break/seq_prior.py "$REMOTE:$ROOT/after_break/seq_prior.py"
scp after_break/conf/model/ab1_stage1_n_etot.yaml \
    after_break/conf/model/ab1_stage1_n_attn_etot.yaml \
    after_break/conf/model/ab1_stage1_n_hier_etot.yaml \
    after_break/conf/model/ab1_stage1_n_hier_attn_etot.yaml \
    "$REMOTE:$ROOT/after_break/conf/model/"
scp -r after_break/ablation_3_energy_total "$REMOTE:$ROOT/after_break/"
```

On PRAGYA, from the pipeline root:

```bash
bash after_break/ablation_3_energy_total/pragya/submit.sh all
```
