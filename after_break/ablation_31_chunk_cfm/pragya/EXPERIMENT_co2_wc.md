# Experiment: Ab31 chunk CFM on ARC `co2_wc`

## Why
`ablation_31_co2_up_mean_fd` was trained on **ODAC** chunks with property **`co2_up_mean`**.
Ab30 assemble→refine uses ARC structures and **`y = co2_wc`** (working capacity).  
Ckpt `y_mean/y_std` and the property scale do **not** match `ab31_queries.csv`.

| | ODAC (`co2_up_mean`) | ARC (`co2_wc`) |
|--|--|--|
| train y mean (local) | ~0.78 | ~0.87 |
| train y std | ~0.30 | ~0.83 |
| structures | ODAC N≤150 CSV | ARCMOF zip + Ab29 labels |

## Tag
`ABL31_NAME=co2_wc_mean_fd` → hydra `ablation_31_co2_wc_mean_fd/`

## Pipeline
1. `build_arc_co2_wc_cache.pbs` — Ab29 ARC labels + ARCMOF zip → CIF CSV → chunk `.pt` with meta `y_mean/y_std` from ARC `y`
2. `train_chunk.pbs` with those caches → `hydra/.../ablation_31_co2_wc_mean_fd/chunk_cfm.pt`
3. Later: assemble refine with `--ab31-ckpt` / `ABL30_AB31_CKPT` pointing at that ckpt

## Exact PBS (do **not** submit until reviewed)

Mirror of how `co2_up_mean_fd` was trained (`train_chunk.pbs` + `ABL31_PROP`/`_fd` naming), but with ARC caches:

```bash
# from PIPELINE_ROOT on Pragya (after sync of after_break/ablation_31_chunk_cfm)

# --- option A: one-shot cache → train ---
export ABL30_ARC_ZIP="${ABL30_ARC_ZIP:-$HOME/~scratch/Jatin/phd/obj1/ARCMOF_20230516.zip}"
# dry-run: print what would be queued
bash -x after_break/ablation_31_chunk_cfm/pragya/submit.sh co2_wc
# when ready:
# bash after_break/ablation_31_chunk_cfm/pragya/submit.sh co2_wc

# --- option B: explicit two-step qsub (same env) ---
VARS="ABL31_PROP=co2_wc_mean,ABL31_FD=1,ABL31_NAME=co2_wc_mean_fd,ABL31_TAG=ablation_31_co2_wc_mean_fd"
VARS+=",ABL30_ARC_ZIP=${ABL30_ARC_ZIP}"
# optional: PIPELINE_ROOT=...,ABL31_PYTHON=...
C=$(qsub -N ab31_arc_cache -v "$VARS" \
  after_break/ablation_31_chunk_cfm/pragya/build_arc_co2_wc_cache.pbs)
echo "arc_cache: $C"

VARS_T="$VARS"
VARS_T+=",ABL31_TRAIN_CACHE=${PIPELINE_ROOT}/after_break/ablation_31_chunk_cfm/clouds/chunks_train_co2_wc_mean_fd.pt"
VARS_T+=",ABL31_VAL_CACHE=${PIPELINE_ROOT}/after_break/ablation_31_chunk_cfm/clouds/chunks_val_co2_wc_mean_fd.pt"
VARS_T+=",ABL31_CHUNK_CKPT=${HYDRA_JOBS:-$PIPELINE_ROOT/hydra}/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt"
T=$(qsub -N ab31_chunk_wc -v "$VARS_T" -W depend=afterok:"$C" \
  after_break/ablation_31_chunk_cfm/pragya/train_chunk.pbs)
echo "train_chunk: $T"
```

After train, expect `cat .../chunks_train_co2_wc_mean_fd.json` → `y_mean`/`y_std` near ARC train split (~0.87 / ~0.83), matching `ab31_queries.csv` scale.
