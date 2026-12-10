# Ablation 29 — ARC-MOF × MOFormer × JEPA → MOFid

Inverse design up to **predicted MOFid** (LEMO generator slot), with:

| Piece | Choice |
|---|---|
| Dataset | **ARC-MOF** (~280k) + post-combustion VSA **CO₂ working capacity** |
| Context / teacher encoder | **MOFormer** Transformer (pretrained SSL weights vendored) |
| JEPA | k=5 property neighbours → \(P(z_n,y^*)\to\hat z\approx z^*\) (EMA teacher) |
| Decode | Linear heads → `metal;;linker;;topo` |

```text
y* (CO2 mmol/g working capacity, post-comb VSA)
    │
    ├─ property-kNN → k=5 neighbour ARC MOFs
    │     recipe → MOFormer MOFid string  (m12.o10&&bcu.cat0)
    ▼
 context encoder = MOFormer → z_n
 teacher = EMA(MOFormer) on true MOFid → z*
 predictor P(z_n, y*) → ẑ
 decode ẑ → metal / linker / topology → LEMO MOFid
```

CIF assembly + Ab27 chunk refine is **downstream** (next step after exact/near MOFid works).

## Data (already on laptop under `data_arc` → `/media/user/New/Jatin/phd/obj1`)

Required on Pragya (copy once; cluster is offline):

- `ARCMOF_20230516.zip` (structures; optional for this stage — recipe comes from filenames)
- `overall_process.csv`
- `all_topology_lists.csv` (recommended)
- `geometric_properties.csv` (recommended for FPS subset via `--geo-order`)

Vendored under repo (sync with pipeline):

- `third_party/MOFormer/` (model + tokenizer + `ckpt/pretraining/model_transformer_14.pth`)

## Local smoke

```bash
# use env with torch
export PY=/media/user/New/Jatin/miniconda3/envs/ml/bin/python
$PY after_break/ablation_29_arc_moformer_jepa/tests/smoke_ablation29.py
```

## Full run (laptop or login node)

```bash
A29=after_break/ablation_29_arc_moformer_jepa
ARC=/media/user/New/Jatin/phd/obj1   # or $ABL29_ARC_ROOT on Pragya
PY=${PY:-python}

# 1) ARC MOFid table (50k geo-ordered subset is a good start)
$PY $A29/build_arc_mofid_table.py \
  --arc-root $ARC \
  --out $A29/labels/mofid_arc_co2_wc.csv \
  --max-rows 50000 --geo-order

# 2) JEPA pairs (k=5)
$PY $A29/build_jepa_pairs.py \
  --mofid-csv $A29/labels/mofid_arc_co2_wc_train.csv \
  --out $A29/labels/jepa_pairs_train_co2_wc.csv --k 5
$PY $A29/build_jepa_pairs.py \
  --mofid-csv $A29/labels/mofid_arc_co2_wc_val.csv \
  --out $A29/labels/jepa_pairs_val_co2_wc.csv --k 5

# 3) Train
$PY $A29/train_jepa.py \
  --pairs $A29/labels/jepa_pairs_train_co2_wc.csv \
  --val-pairs $A29/labels/jepa_pairs_val_co2_wc.csv \
  --out $A29/clouds/moformer_jepa_co2_wc.pt \
  --pretrained third_party/MOFormer/ckpt/pretraining/model_transformer_14.pth \
  --epochs 40 --batch-size 32 --device cuda

# 4) Generate MOFid on test queries
$PY $A29/generate_mofid.py \
  --ckpt $A29/clouds/moformer_jepa_co2_wc.pt \
  --queries $A29/labels/mofid_arc_co2_wc_test.csv \
  --pool-mofid $A29/labels/mofid_arc_co2_wc_train.csv \
  --k 5 --out $A29/results/pred_mofid_co2_wc.csv --device cuda
```

Metric to watch: **`exact_recipe`** in the pred CSV (metal+linker+topo all match).

## Pragya (offline) — sync then submit

### A) On laptop — sync

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline

export PRAGYA_HOST=chz258281@pragya.iitd.ac.in   # change if your login differs
export PRAGYA_ROOT=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
export ARC_LOCAL=/media/user/New/Jatin/phd/obj1

bash after_break/ablation_29_arc_moformer_jepa/pragya/sync_to_pragya.sh
# optional later CIF stage: SYNC_ARC_ZIP=1 bash .../sync_to_pragya.sh
```

Copies: Ab29 code, Ab27 `mofid_model.py`, MOFormer+pretrained, ARC CSVs → `data/arc_mof/`, and local `labels/*co2_wc*` if present.

### B) On Pragya login node — submit

PBS jobs use the same headers as Ab27/28: `-P ai4sus.spons` `-q standard_ext`.

```bash
cd /home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
source /etc/profile.d/pbs.sh 2>/dev/null || true

export PIPELINE_ROOT=$PWD
export ABL29_ARC_ROOT=$PIPELINE_ROOT/data/arc_mof
export ABL29_MAX_ROWS=50000
export ABL29_EPOCHS=40
export ABL29_BATCH=128          # GPU-efficient default (AMP + pretokenize)
export ABL29_MAX_LEN=48

# If labels+pairs already on cluster:
FORCE=1 bash after_break/ablation_29_arc_moformer_jepa/pragya/submit.sh train_gen
```

Staged: `prep` | `train` | `gen`.  
Logs: `after_break/ablation_29_arc_moformer_jepa/logs/{prep,train,generate}.log`  
Ckpt: `$HYDRA_JOBS/singlerun/ablation_29_co2_wc/moformer_jepa.pt` (+ `clouds/`)  
Pred: `results/pred_mofid_co2_wc.csv`

**Re-sync updated scripts from laptop** (after this fix):

```bash
# laptop
rsync -avz after_break/ablation_29_arc_moformer_jepa/pragya/ \
  after_break/ablation_29_arc_moformer_jepa/train_jepa.py \
  after_break/ablation_29_arc_moformer_jepa/jepa_moformer.py \
  $PRAGYA_HOST:$PRAGYA_ROOT/after_break/ablation_29_arc_moformer_jepa/
# put train_jepa/jepa into correct dirs:
rsync -avz after_break/ablation_29_arc_moformer_jepa/pragya/ \
  $PRAGYA_HOST:$PRAGYA_ROOT/after_break/ablation_29_arc_moformer_jepa/pragya/
rsync -avz after_break/ablation_29_arc_moformer_jepa/train_jepa.py \
  after_break/ablation_29_arc_moformer_jepa/jepa_moformer.py \
  $PRAGYA_HOST:$PRAGYA_ROOT/after_break/ablation_29_arc_moformer_jepa/
```

## Notes

- ARC **filename** recipe (`m12`, `o10`, `bcu`) is the LEMO categorical MOFid stand-in; MOFormer sees `m12.o10&&bcu.cat0`.
- Real SMILES MOFid is not required for this stage; PORMAKE/CIF comes after decode succeeds.
- Property default = **`mmol/g_working_capacity`** under **`post-combustion-vsa`** (CO₂). Override with `ABL29_PROP_COL` / `--prop-col`.
