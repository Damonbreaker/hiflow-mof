# ODAC N≤150 — A3 soft / blend50 UMA-decoder (same as MPTS)

Same two ablations as MPTS-52, only `data=odac_nle150_joint`.

**Training cap (cost):** `max_epochs=100`, early-stop patience **25** (live UMA decoder is ~50 ep / 48h). Same hydra expnames as the old 3000ep attempt so `last.ckpt` resumes.

| Ablation | Model yaml (unchanged) | PBS |
|----------|------------------------|-----|
| Soft + UMA dec | `joint_uma_global_flow_mean_soft_uma_dec_dng` | `train_odac_nle150_joint_mean_soft_uma_dec_3000ep.pbs` |
| Blend50 + UMA dec | `joint_uma_global_flow_mean_blend50_uma_dec_dng` | `train_odac_nle150_joint_mean_blend50_uma_dec_3000ep.pbs` |

## Prerequisites

1. CSVs under `data/odac_nle150/{train,val,test}.csv`
2. UMA caches under `outputs/uma_embeddings/odac_nle150/{train,val,test}_uma_l012.pt`  
   keyed by `material_id` matching the CSVs (`node_embeddings` + `material_ids`)

```bash
cd $HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline   # your real path

SRC=.../odac_nle150 bash pragya/install_odac_nle150_joint_data.sh
bash pragya/submit_odac_nle150_a3_uma_dec_to_3000.sh
```

Ckpts:

```text
hydra/singlerun/odac_nle150-joint-mean-soft-uma-dec-3000ep/
hydra/singlerun/odac_nle150-joint-mean-blend50-uma-dec-3000ep/
```
