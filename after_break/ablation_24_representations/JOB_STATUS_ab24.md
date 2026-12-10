# Ablation 24 PRAGYA status (pulled 2026-11-23)

## Why SFTP looked empty
Two dirs under `after_break/`:
1. **Empty stub** (15-char name, created 2026-11-23 by failed rsync) — what SFTP/`ls ablation_24_nxt` often opens
2. **Real tree** (27-char `ablation_24_representations`, Nov 21) — contains `runs_jepa_geom/` with all results

Use `find … -name 'gemnet_oc*.json'` or openat on the 27-char dir.

## Jobs 193296+ — all succeeded
Logs end with `Ablation-24 [tag] done` and wrote JSON. GemNet ~30 epochs × ~1260 s/ep ≈ 11 h.

### gap ≥ 2 eV, structure-novel (headline)
| run | R² JEPA | R² eprior | N MAE J/P | jepa−eprior zMSE [CI] |
|---|---:|---:|---|---|
| gemnet_oc_base | +0.326 | +0.399 | 6.76 / 4.40 | **+0.078 [+0.017,+0.143]** |
| gemnet_oc_mask0 | +0.415 | +0.450 | 4.84 / 4.40 | +0.039 [−0.013,+0.106] |
| gemnet_oc_rank50 | +0.321 | +0.429 | 6.51 / 4.41 | **+0.118 [+0.057,+0.177]** |
| painn_base_s2 | +0.391 | +0.450 | 5.44 / 4.41 | **+0.055 [+0.011,+0.100]** |
| painn_rank50_s2 | (see summary) | | | prior still wins at gap≥2 |

**Conclusion:** full PRAGYA GemNet-OC JEPA still does **not** beat the energy kNN prior on novel pairs at gap≥2 (positive `jepa−eprior`).

Pulled into local `after_break/ablation_24/runs_jepa_geom/` + refreshed `summary_jepa_geom.txt`.
