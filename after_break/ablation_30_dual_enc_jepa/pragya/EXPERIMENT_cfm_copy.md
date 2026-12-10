# Why neighbour-CFM copies ~71% of recipes (`linker_ok≈0.0008`)

## Diagnosis
`goal1_cfm.pt` was trained/sampled with **`start_mode=neighbour`**:

```text
z_0 = z_n + sigma * ε ,  sigma = ABL30_CFM_SIGMA = 0.3 (default)
cond = [y*, y_n, Δy]
```

Property-kNN neighbours have tiny `|y*-y_n|`, so the learned CFM path stays near `z_n` → Goal2 AR decodes the neighbour recipe verbatim  
→ `copy_neighbour_rate≈0.7134`. True linker sets almost never match when the copied neighbour is wrong for the query → `linker_ok_rate≈0.0008`.

Not primarily caused by:
- ODE step count (`n_steps=25`)
- CFG scale alone (`w` / `cfg_scale=1.5`)
- train `y_noise` / JEPA `w_prop` (CFM forward ignores `w_prop`)
- Goal2 decode temperature — `predict_from_z` is **greedy** (`temperature=0`), which only amplifies collapse once `z≈z_n`

## Minimal fix (preferred)
Retrain + gen with **`start_mode=noise`** (already wired):

```text
z_0 ~ N(z_mean, z_std)   # matched to frozen goal2.enc
cond = embed(y*) only
```

Local smoke: `copy_neighbour_rate → 0`.

## Exact PBS (do **not** submit until reviewed)

```bash
# from PIPELINE_ROOT on Pragya (after sync of after_break/ablation_30_dual_enc_jepa)
# Prefer: train goal1_cfm_noise.pt → gen → (optional) assemble

# dry-run / inspect:
bash -x after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh cfm_noise

# when ready (train+gen only; no assemble yet):
# bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh cfm_noise

# or train+gen+assemble e2e:
# bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh cfm_noise_e2e
```

Equivalent explicit `qsub`:

```bash
VARS="ABL30_PROP=co2_wc,ABL30_G1_MODE=cfm,ABL30_CFM_START=noise,ABL30_W_CE=0.15"
VARS+=",ABL30_GOAL1_CFM=${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}/singlerun/ablation_30_co2_wc_staged/goal1_cfm_noise.pt"
VARS+=",ABL30_PRED_CSV=$PIPELINE_ROOT/after_break/ablation_30_dual_enc_jepa/results/pred_cfm_noise_co2_wc.csv"
# plus usual ABL30_BATCH / epochs / PIPELINE_ROOT / ABL30_PYTHON as needed

G1=$(qsub -N ab30_g1_cfn -v "$VARS" \
  after_break/ablation_30_dual_enc_jepa/pragya/goal1_recipe.pbs)
GN=$(qsub -N ab30_gen_cfn -v "$VARS" -W depend=afterok:"$G1" \
  after_break/ablation_30_dual_enc_jepa/pragya/generate_staged.pbs)
echo "goal1_cfm_noise: $G1"; echo "gen_noise: $GN"
```

## Secondary knobs (only if keeping neighbour start)
| Knob | Current | Try | Effect |
|--|--|--|--|
| `ABL30_CFM_SIGMA` | 0.3 | 0.7–1.0 | larger jump off `z_n` (retrain) |
| `ABL30_CFG_SCALE` | 1.5 | 2.0–3.0 | stronger `y*` vs neighbour |
| Goal2 decode `temperature` | 0 (greedy) | 0.7–1.0 | linker diversity (needs gen wiring) |

```bash
# neighbour + higher sigma (secondary experiment; still may copy)
ABL30_CFM_SIGMA=0.8 ABL30_CFG_SCALE=2.5 \
  bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh cfm
```
