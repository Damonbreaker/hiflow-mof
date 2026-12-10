# Ablation 2: attention pool in Stage 1 only

Stage 1 (flat and hierarchical) replaces the mean of cached UMA nodes with a trainable attention pool. The vector is still `[batch, 384]`. The atom-count loss is unchanged. At initialization the pool matches the mean, so any later gain is from training.

Stage 2 and Stage 3 of this branch stay on mean pooling. Their configs do not build the attention module. Ablation-1 jobs already running are separate run directories.

Compare Stage 1 validation `n_accuracy` (flat) and `n_cat_accuracy` (hierarchical) with ablation 1 before starting Stage 2.

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE=chz258281@pragya.iitd.ac.in
ROOT='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

scp after_break/seq_prior.py "$REMOTE:$ROOT/after_break/seq_prior.py"
scp after_break/conf/model/ab1_stage1_n_attn.yaml \
    after_break/conf/model/ab1_stage1_n_hier_attn.yaml \
    "$REMOTE:$ROOT/after_break/conf/model/"
scp -r after_break/ablation_2_attn_pool "$REMOTE:$ROOT/after_break/"
```

On PRAGYA, from the pipeline root. This does not submit Stage 2 or Stage 3.

```bash
bash after_break/ablation_2_attn_pool/pragya/submit.sh both
```
