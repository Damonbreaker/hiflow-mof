# Ablation 5: pooled UMA straight into the bitwise head

Four Stage 1 runs. Cached node embeddings are mean-pooled or attention-pooled, and that 384-vector is the bitwise head input. There is no μ, no log σ², no sampled z, and no KL term. Total energy is not concatenated.

The head is the earlier 384-wide bitwise network, with rescaled bit weights and `cost_natom` 10. Hierarchical runs add the 3-band classifier with `cost_n_category` 5, then bitwise on the residual. Bits are unsigned.

| Variant | Pool | Head | Config |
|---------|------|------|--------|
| `mean` | mean | flat bitwise | `ab5_stage1_n_mean` |
| `attn` | attention | flat bitwise | `ab5_stage1_n_attn` |
| `hmean` | mean | 3 bins of 50, then bitwise residual | `ab5_stage1_n_hier_mean` |
| `hattn` | attention | 3 bins of 50, then bitwise residual | `ab5_stage1_n_hier_attn` |

`beta` in the log should be 0. These checkpoints are not a Stage 2 prior.

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE=chz258281@pragya.iitd.ac.in
ROOT='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

scp after_break/seq_prior.py "$REMOTE:$ROOT/after_break/seq_prior.py"
scp after_break/conf/model/ab5_stage1_n_mean.yaml \
    after_break/conf/model/ab5_stage1_n_attn.yaml \
    after_break/conf/model/ab5_stage1_n_hier_mean.yaml \
    after_break/conf/model/ab5_stage1_n_hier_attn.yaml \
    "$REMOTE:$ROOT/after_break/conf/model/"
scp -r after_break/ablation_5_no_kl "$REMOTE:$ROOT/after_break/"
```

On PRAGYA, from the pipeline root:

```bash
bash after_break/ablation_5_no_kl/pragya/submit.sh all
```
