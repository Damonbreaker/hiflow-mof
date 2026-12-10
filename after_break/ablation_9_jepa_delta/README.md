# Ablation 9 — neighbor code to true code

Stage 2 only. One shared model, four runs.

The closest training crystal by total energy is the context. Both crystals go through the same mean-pool VAE. A residual network reads the neighbor code and the query energy and is trained toward the true crystal's posterior mean. Lattice, composition, and \(\Delta N \in [-30, 30]\) are predicted from that corrected code. The same lattice and composition losses are also applied to the true code so the KL term cannot wipe it out. \(\beta = 0.01\) and the latent-match cost is 1 in every run.

| Run | Job | Composition | Lattice | \(\Delta N\) | \(\Delta N\) head |
|---|---|---:|---:|---:|---|
| `cdvae_categorical` | `ab9_cdvae_cat` | 1 | 10 | 1 | 61-way softmax |
| `cdvae_bitwise` | `ab9_cdvae_bit` | 1 | 10 | 1 | bitwise on \(\Delta N+30\) |
| `prev_categorical` | `ab9_prev_cat` | 1 | 0.3 | 1 | 61-way softmax |
| `prev_bitwise` | `ab9_prev_bit` | 1 | 0.3 | 1 | bitwise on \(\Delta N+30\) |

Prepare once, then Stage 2. The four Stage 2 jobs can run together. They do not resume each other.

```bash
bash after_break/ablation_9_jepa_delta/pragya/submit.sh prepare
bash after_break/ablation_9_jepa_delta/pragya/submit.sh stage2 all
```

Done banners: `Ablation-9 prepare done`, then `Ablation-9 Stage 2 <variant> done`.
