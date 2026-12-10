# Ablation 27 — LEMO MOFid + Chunked CrystalFlow

**Goal:** full LEMO-style loop on ODAC without waiting on an external agent:

```text
y* (CO2 uptake)
    →  InverseMofidNet: predict MOFid stand-in
         mofid = "{metal_key};;{linker_set};;{topology}"   # Ab26 recipe = MOFid proxy
    →  retrieve neighbour M_j by recipe match
    →  decompose M_j into SBU chunks
    →  ChunkFlow local CFM per chunk → stitch → CIF
```

True MOFid failed on ODAC (Ab19); the Ab21/23 SBU recipe is the practical
MOFid. Inverse head = LEMO **generator** slot; optional forward head =
LEMO **surrogate** (mofid→y).

## Layout

| File | Role |
|------|------|
| `mofid_model.py` | inverse y→mofid + forward mofid→y |
| `build_mofid_table.py` | CO2 CSV + SBU recipe → training rows |
| `train_mofid_predictor.py` | train inverse (+ forward) |
| `predict_mofid.py` | batch y* → predicted mofid |
| `chunks.py` / `local_*.py` / `dataset.py` | SBU chunk CrystalFlow |
| `refine.py` | `--retrieve-by mofid` wires predictor → retrieve → refine |
| `score_refined.py` | geometry score |
| `pragya/` | PBS + `submit.sh` (`all_mofid`) |

## Local smoke

```bash
cd /path/to/uma_aligned_pipeline
python after_break/ablation_27_chunk_flow/tests/smoke_ablation27.py
python after_break/ablation_27_chunk_flow/tests/smoke_mofid.py
```

## End-to-end (laptop) — LEMO MOFid + chunks (CO2)

```bash
PROP=co2_up_mean
DATA=data/odac_nle150_prop_${PROP}_fd
LAB=after_break/ablation_20_property_flow/labels/mof_labels_ext.csv
OUT=after_break/ablation_27_chunk_flow

# A) MOFid tables + inverse predictor
python $OUT/build_mofid_table.py --csv $DATA/train.csv --out $OUT/labels/mofid_train_${PROP}_fd.csv \
  --prop-col prop_y --labels $LAB --label-prop $PROP
python $OUT/build_mofid_table.py --csv $DATA/val.csv --out $OUT/labels/mofid_val_${PROP}_fd.csv \
  --prop-col prop_y --labels $LAB --label-prop $PROP
python $OUT/train_mofid_predictor.py \
  --train $OUT/labels/mofid_train_${PROP}_fd.csv \
  --val   $OUT/labels/mofid_val_${PROP}_fd.csv \
  --out   $OUT/clouds/mofid_inv_${PROP}_fd.pt
python $OUT/predict_mofid.py --ckpt $OUT/clouds/mofid_inv_${PROP}_fd.pt \
  --queries $DATA/queries_test.csv --labels $LAB --prop $PROP \
  --out $OUT/labels/queries_pred_mofid_${PROP}_fd.csv

# B) chunk flow
python $OUT/build_chunk_cache.py --csv $DATA/train.csv --labels $LAB --prop $PROP \
  --out $OUT/clouds/chunks_train_${PROP}_fd.pt
python $OUT/train_chunk_flow.py --train $OUT/clouds/chunks_train_${PROP}_fd.pt \
  --out $OUT/clouds/chunk_flow_${PROP}_fd.pt --epochs 200 --freeze-frac 0.2

# C) refine with predicted MOFid retrieval
python $OUT/refine.py \
  --ckpt $OUT/clouds/chunk_flow_${PROP}_fd.pt \
  --mofid-ckpt $OUT/clouds/mofid_inv_${PROP}_fd.pt \
  --pool-recipe $OUT/labels/mofid_train_${PROP}_fd.csv \
  --queries $DATA/queries_test.csv --pool $DATA/train.csv \
  --labels $LAB --prop $PROP --retrieve-by mofid \
  --out $OUT/results/refine_${PROP}_fd_mofid --limit 50
python $OUT/score_refined.py --results $OUT/results/refine_${PROP}_fd_mofid
```

## PRAGYA

```bash
cd $PIPELINE_ROOT

# Full LEMO × chunk pipeline (CO2 default)
ABL27_PROP=co2_up_mean ABL27_FD=1 \
  bash after_break/ablation_27_chunk_flow/pragya/submit.sh all_mofid

# Staged:
bash .../submit.sh mofid_prep
bash .../submit.sh mofid_train
bash .../submit.sh cache && bash .../submit.sh train
ABL27_RETRIEVE_BY=mofid ABL27_LIMIT=100 bash .../submit.sh refine
bash .../submit.sh score
```

Needs `data/odac_nle150_prop_co2_up_mean_fd/` (already built for Ab20) + labels CSV.

## Success gate

In `results/.../scores.json`:

* `frac_ok` high (refined structures clash-free, bonded)
* `mean_chunk_rms` > 0 (flow actually moved local atoms)
* Later: wire Ab20 critic / GCMC — `frac` refined beats neighbour on \(y\)

## Design notes

* **Fixed \(n_s\) per trajectory** — same as CrystalFlow; only the domain is an SBU.
* **Interfaces:** `--freeze-frac` keeps outer atoms fixed so stitches stay bonded;
  overlap windows / UMA seam-fix are follow-ups, not blockers for v1.
* **Metals:** ODAC often yields 1-atom metal SBUs; `n_min=1` keeps them (linkers
  still use the same filter).
* **Conditioning:** standardized property \(y^*\) + SBU kind (metal/linker).
* **vs Ab26:** Ab26 = recipe retrieve + **full-cell** RetFlow. Ab27 = any retrieve +
  **chunk** CrystalFlow. They compose: recipe cloud → Ab27 refine.
