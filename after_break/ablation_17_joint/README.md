# Ablation 17 joint (NequIP/radial prior + flow)

CDVAE-style single loss:

```text
L = L_flow (+ REPA) + prior_loss_weight * L_stage2
```

Warm-start the prior from **ablation_17_nequip** Stage 2 (`encoder_kind=nequip`).  
Does **not** overwrite Stage 2 or other joint dirs.

| Block | Trainable? |
|-------|------------|
| Radial / NequIP-style encoder | yes (`prior_encoder_lr`) |
| Attn pool + composition / lattice / compressor | yes (`prior_lr`) |
| N head | frozen unless `ABL17J_TRAIN_N_HEAD=true` |
| Flow decoder (+ last UMA blocks) | yes |

Run dir: `hydra/singlerun/ablation_17_joint/nequip_joint`

```bash
# requires Stage-2 ckpt under hydra/singlerun/ablation_17_nequip/stage2/
bash after_break/ablation_17_joint/pragya/submit.sh
qstat -u "$USER" | grep ab17j
tail -f after_break/ablation_17_joint/logs/joint_nequip.log
```
