# Ablation 31 — Chunk CFM (CrystalFlow minus lattice) + cell lattice modes

Exact CrystalFlow-style **conditional flow matching** on SBU chunks, but:

1. **No lattice head in the chunk model** — only local relative Cartesians (+ optional atom types).
2. **Start from neighbour**, not pure noise (train: noisy self; refine: real neighbour coords).
3. **Lattice at cell level only**, two modes:
   - **`inherit`** (v1 recommended): keep neighbour cell; CFM only polishes local coords/types.
   - **`predict`**: `CellLatticeHead` maps \(y^*\) + neighbour lattice → new cell; then chunk CFM in that fixed cell.

Do not invent a lattice from one SBU. CrystalFlow’s lattice head is for full crystals — we strip it from the chunk net.

## Layout

| File | Role |
|------|------|
| `chunk_net.py` / `chunk_flow.py` | CFM coords + types; **no lattice** |
| `lattice_head.py` | Cell-level MLP (inherit vs residual/absolute predict) |
| `train_chunk.py` | Train chunk CFM (`--train-start neighbour\|noise`) |
| `build_lattice_table.py` / `train_lattice.py` | Property-neighbour lattice pairs → head |
| `refine.py` | Retrieve → lattice mode → chunk CFM → stitch |

Chunk caches: reuse Ablation 27 (`clouds/chunks_train_*.pt`).

## Local commands

```bash
OUT=after_break/ablation_31_chunk_cfm
A27=after_break/ablation_27_chunk_flow
DATA=data/odac_nle150_prop_co2_up_mean_fd   # or your Ab20 root
LAB=after_break/ablation_20_property_flow/labels/mof_labels_ext.csv
PROP=co2_up_mean

# 1) chunk CFM (needs Ab27 cache)
python $OUT/train_chunk.py \
  --train $A27/clouds/chunks_train_${PROP}_fd.pt \
  --val   $A27/clouds/chunks_val_${PROP}_fd.pt \
  --out $OUT/clouds/chunk_cfm.pt \
  --train-start neighbour --predict-types --epochs 200

# 2) cell lattice head (optional; for --lattice-mode predict)
python $OUT/build_lattice_table.py \
  --csv $DATA/train.csv --labels $LAB --prop $PROP \
  --out $OUT/labels/lattice_pairs_train.pt
python $OUT/train_lattice.py \
  --train $OUT/labels/lattice_pairs_train.pt \
  --out $OUT/clouds/lattice_head.pt --residual

# 3a) refine inherit (v1)
python $OUT/refine.py \
  --ckpt $OUT/clouds/chunk_cfm.pt \
  --queries $DATA/queries_test.csv --pool $DATA/train.csv \
  --labels $LAB --prop $PROP \
  --lattice-mode inherit --start-mode neighbour \
  --out $OUT/results/refine_inherit

# 3b) refine predict
python $OUT/refine.py \
  --ckpt $OUT/clouds/chunk_cfm.pt \
  --lattice-ckpt $OUT/clouds/lattice_head.pt \
  --queries $DATA/queries_test.csv --pool $DATA/train.csv \
  --labels $LAB --prop $PROP \
  --lattice-mode predict --start-mode neighbour \
  --out $OUT/results/refine_predict
```

Smoke:

```bash
python $OUT/tests/smoke_ablation31.py
```

## Pragya — sync (laptop) then submit

```bash
# on laptop
export PRAGYA_HOST=chz258281@pragya.iitd.ac.in
export PRAGYA_ROOT=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
bash after_break/ablation_31_chunk_cfm/pragya/sync_to_pragya.sh
# optional: SYNC_DATA=1 bash .../sync_to_pragya.sh
```

```bash
# on Pragya login node
cd $PRAGYA_ROOT
export PIPELINE_ROOT=$PRAGYA_ROOT
export ABL31_PROP=co2_up_mean
export ABL31_BATCH=256 ABL31_AMP=1 ABL31_NUM_WORKERS=4
export ABL31_COND_DIM=1              # property-cond (CrystalFlow-style)
export ABL31_TRAIN_START=neighbour

# if caches missing: bash after_break/ablation_27_chunk_flow/pragya/submit.sh build_cache
bash after_break/ablation_31_chunk_cfm/pragya/submit.sh both
```

Stepwise: `build_lattice` | `train_chunk` | `train_lattice` | `refine` | `refine_both`.

Fast defaults: AMP on, batch 256, 4 workers, `cond_dim=1`. Unconditional twin: `ABL31_COND_DIM=0`.
PBS uses `-P ai4sus.spons`.
