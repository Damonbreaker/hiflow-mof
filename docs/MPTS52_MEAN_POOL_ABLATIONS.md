# MPTS-52 mean-pool ablation suite (v2)

| ID | Intent |
|----|--------|
| **A1** | CDVAE + UMA mean @384 + paper CE N + GemNet. `graph_method=none` (UMA/GemNet otf; avoids Voronoi crashes). Continue to **3000** ep with **early-stop patience 50** on `val_loss` (`pragya/train_mpts52_cdvae_uma_mean_ce_3000ep.pbs`). |
| **A2** | A1 + bitwise N. Same **3000** ep / ES50 continuation (`…_bitwise_3000ep.pbs`). |
| **A3-soft** | Joint mean + bitwise + CrystalFlow; soft type bridge (detached). Same **3000** / ES50 (`…_soft_3000ep.pbs`). |
| **A3-blend50** | Same with 50/50 soft/random type source. Same **3000** / ES50 (`…_blend50_3000ep.pbs`). |
| **A3-soft-UMA-dec** | A3-soft costs/bridge, but flow decoder = frozen live UMA-S-1p2 (odac, l0+l1+l2) on corrupted states → fuse z/time → 3 velocity heads (`joint_uma_global_flow_mean_soft_uma_dec_dng`; `…_soft_uma_dec_3000ep.pbs`). |
| **A3-blend-UMA-dec** | Same decoder swap on A3-blend50 (`…_blend50_uma_dec_dng`; `…_blend50_uma_dec_3000ep.pbs`). |

```bash
# UMA-decoder ablations (after sync to PRAGYA):
bash pragya/submit_mpts52_a3_uma_dec_to_3000.sh
```

### A3 NaN fix (v2)
Prior MPTS A3 died at epoch 2 (KLD ~70–90 with paper `β=0.01` / flow `1/1/1`).
v2 uses the **known-stable Perov soft-type joint costs**:
`β=0.1`, `cost_natom=0.5`, `cost_lattice=1`, flow `coord=10`, `lattice=0.5`,
`lattice_polar_sigma=0.1`, plus **detached** composition + lattice live sources.
Fresh expnames `*-v2` and `JOINT_FORCE_NEW_RUN=1` avoid resuming NaN checkpoints.

```bash
# On PRAGYA after syncing this tree:
bash pragya/submit_mpts52_mean_ablations.sh
```
