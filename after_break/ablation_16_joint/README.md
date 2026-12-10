# Ablation 16 joint (LoRA-UMA prior + flow)

CDVAE-style single loss:

```text
L = L_flow (+ REPA) + prior_loss_weight * L_stage2
```

Warm-start the prior from **ablation_16_lora_uma** Stage 2 (`encoder_kind=lora_uma`).  
Does **not** overwrite Stage 2 or `ablation_7_joint` / `ablation_15_joint`.

| Block | Trainable? |
|-------|------------|
| UMA backbone | frozen (LoRA adapters only) |
| LoRA adapters + attn pool + heads | yes (`prior_encoder_lr` / `prior_lr`) |
| N head | frozen unless `ABL16J_TRAIN_N_HEAD=true` |
| Flow decoder (+ last UMA blocks) | yes |

Run dir: `hydra/singlerun/ablation_16_joint/lora_joint`

```bash
# requires Stage-2 ckpt under hydra/singlerun/ablation_16_lora_uma/stage2/
bash after_break/ablation_16_joint/pragya/submit.sh
qstat -u "$USER" | grep ab16j
tail -f after_break/ablation_16_joint/logs/joint_lora.log
```
