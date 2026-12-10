# Ablation 7 joint (Stage 2 + Stage 3)

CDVAE-style single training job: flow loss plus ablation-7 Stage 2
composition / lattice / KL on the same batch. The prior is warm-started from
`ablation_7_energy_cond` Stage 2 and stays trainable (`prior_lr`, N head frozen
if Stage 2 had `freeze_n_head`). Neighbor property-cloud start and energy
Gaussians match ablation 7 Stage 3.

Does **not** overwrite Stage 2 or Stage 3 directories. Run dir:

`hydra/singlerun/ablation_7_joint/joint_flow`

```bash
bash after_break/ablation_7_joint/pragya/submit.sh
```
