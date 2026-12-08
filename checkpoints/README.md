# Checkpoints

Weights are **not** stored in git. Download the **exact Flagship paper weights** from the GitHub Release:

```bash
bash scripts/download_checkpoints.sh
# → checkpoints/{lrf,ard,shcf}.pt, recipe_vocab.json, recipe_prop_head.pt,
#    arc_co2_wc_surrogate.joblib, SHA256SUMS.flagship
```

Release: https://github.com/Damonbreaker/hiflow-mof/releases/tag/v0.1.0

These are the Flagship operating-point weights used in the paper (**99.92%** recipe validity, **524** strictly full-ARC-novel recipes, UMA median **F₀ = 11.3 eV/Å** for SHCF (Ours)).

| File | Size (approx.) | Role |
|---|---|---|
| `lrf.pt` | 105 MB | Latent Recipe Flow (Goal1 CFM, Flagship) |
| `ard.pt` | 55 MB | Autoregressive Recipe Decoder (Goal2 AR) |
| `shcf.pt` | 2.2 MB | Sequential Halo Chunk Flow (Ours) |
| `arc_co2_wc_surrogate.joblib` | 8.4 MB | Fold-disjoint OOF CO₂-WC surrogate (select `{0,1,2}` / eval `{3,4}`) |
| `recipe_vocab.json` | small | Recipe tokenizer vocabulary |
| `recipe_prop_head.pt` | small | Optional auxiliary recipe property head |
| `SHA256SUMS.flagship` | — | Integrity checksums |

## Verify

```bash
cd checkpoints && sha256sum -c SHA256SUMS.flagship
```

## Re-package from PRAGYA / IITD HPC

If you have the cluster `hydra/singlerun` tree:

```bash
export HYDRA_JOBS=/path/to/hydra
bash scripts/package_flagship_from_hydra.sh          # copies → checkpoints/
bash scripts/package_flagship_from_hydra.sh --upload # push into Release v0.1.0
```

Expected sources:

- `…/ablation_30_co2_wc_staged/goal1_cfm_noise.pt` → `lrf.pt`
- `…/ablation_30_co2_wc_staged/goal2*.pt` → `ard.pt`
- `…/ablation_32_*/seq_phys_cfm.pt` → `shcf.pt`
- `…/ablation_30_co2_wc_staged/arc_co2_wc_surrogate.joblib` → `arc_co2_wc_surrogate.joblib`
