# Checkpoints

Weights are **not** stored in git. Download them from the GitHub Release:

```bash
bash scripts/download_checkpoints.sh
# → checkpoints/{lrf,ard}.pt, recipe_vocab.json, moformer_ssl.pth
```

Release page: https://github.com/Damonbreaker/hiflow-mof/releases/tag/v0.1.0

| File | Stage | Required for |
|---|---|---|
| `lrf.pt` | Latent Recipe Flow (CFM) | Flagship sampling |
| `ard.pt` | Autoregressive Recipe Decoder | bundled inside LRF for CFM; kept for training / API |
| `recipe_vocab.json` | tokenizer vocab | training / decode sanity |
| `moformer_ssl.pth` | MOFormer SSL init | optional encoder init |
| `shcf.pt` | Sequential Halo Chunk Flow (Ours) | geometry repair (**upload Flagship from HPC**) |
| `recipe_prop_head.pt` | auxiliary recipe property head | optional candidate ranking |

## Verify

```bash
cd checkpoints && sha256sum -c SHA256SUMS
```

## Paper Flagship (PRAGYA / IITD HPC)

If you have the cluster `hydra/singlerun` tree:

```bash
export HYDRA_JOBS=/path/to/hydra
bash scripts/package_flagship_from_hydra.sh          # copies → checkpoints/
bash scripts/package_flagship_from_hydra.sh --upload # push into Release v0.1.0
```

Expected sources:

- `…/ablation_30_co2_wc_staged/goal1_cfm_noise.pt` → `lrf.pt`
- `…/ablation_30_co2_wc_staged/goal2*.pt` → `ard.pt`
- `…/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt` → `shcf.pt`
