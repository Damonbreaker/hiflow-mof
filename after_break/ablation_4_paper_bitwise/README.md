# Ablation 4: paper bitwise Stage 1

Four Stage 1 runs. The atom-count head is the Maat & Bloem tabular MLP: `Linear(385, 128) → ReLU → Linear(128, n_bits)`. The input is the pooled UMA vector concatenated with standardized `energy_total`. There is no VAE sample and no KL term.

Bits are the nonnegative code from the paper, `x_1 2^0 + ... + x_k 2^{k-1}`. There is no sign bit. Flat uses 8 bits of `N - 1` (covers 1–150). Hierarchical uses a second MLP of the same shape with 3 band logits, plus 6 unsigned bits of the residual in 0–49.

The training loss is the paper sum `Σ 2^i BCE_i` (not rescaled). `n_nll` is the same sum with every bit weighted equally. The logged exact count is the rounded bitwise mean. Hierarchical runs also add cross-entropy on the band, with coefficient 1.

| Variant | Pool | Head | Config |
|---------|------|------|--------|
| `mean` | mean | flat, 8 unsigned bits | `ab4_stage1_n_paper_etot` |
| `attn` | attention | flat, 8 unsigned bits | `ab4_stage1_n_paper_attn_etot` |
| `hmean` | mean | 3 bands + 6-bit residual | `ab4_stage1_n_paper_hier_etot` |
| `hattn` | attention | 3 bands + 6-bit residual | `ab4_stage1_n_paper_hier_attn_etot` |

These checkpoints are not a Stage 2 prior. `kld_loss` and `beta` in the log should stay 0.

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE=chz258281@pragya.iitd.ac.in
ROOT='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

scp after_break/seq_prior.py "$REMOTE:$ROOT/after_break/seq_prior.py"
scp cdvae/pl_modules/n_predict/integer_n_heads.py \
    "$REMOTE:$ROOT/cdvae/pl_modules/n_predict/integer_n_heads.py"
scp after_break/conf/model/ab4_stage1_n_paper_etot.yaml \
    after_break/conf/model/ab4_stage1_n_paper_attn_etot.yaml \
    after_break/conf/model/ab4_stage1_n_paper_hier_etot.yaml \
    after_break/conf/model/ab4_stage1_n_paper_hier_attn_etot.yaml \
    "$REMOTE:$ROOT/after_break/conf/model/"
scp -r after_break/ablation_4_paper_bitwise "$REMOTE:$ROOT/after_break/"
```

On PRAGYA, from the pipeline root:

```bash
bash after_break/ablation_4_paper_bitwise/pragya/submit.sh all
```
