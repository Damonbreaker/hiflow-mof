# Ablation 28 — Polymer-JEPA × LEMO MOFid × Chunk CrystalFlow

Maps the [polymer JEPA paper](https://pubs.rsc.org/dd/article/5/2/819/889150/Joint-embedding-predictive-architecture-for-self)
onto MOF inverse design with LEMO’s MOFid space and Ab27 local refine.

```text
y* (CO2 uptake)
    │
    ├─ property-kNN → k=5 neighbour MOFs → MOFid strings
    │
    ▼
 context encoder E_ctx (Transformer on MOFid)   ← Polymer-JEPA context
    one neighbour at a time → z_n
    │
 teacher E_tgt = EMA(E_ctx) on true MOFid       ← Polymer-JEPA target (train)
    → z*
    │
 predictor P(z_n, y*) → ẑ ≈ z*                  ← JEPA L2 in embedding space
    │
 decode ẑ → predicted MOFid (metal;;linker;;topo)
    │
 PORMAKE slot: assemble CIF from predicted recipe
    (v1 = nearest train template by recipe; swap real PORMAKE later)
    │
 Ab27: SBU chunks → ChunkFlow refine → stitched CIF
```

| Polymer-JEPA | Ablation 28 |
|---|---|
| Context subgraph | Neighbour **MOFid** |
| Target subgraph / full graph | True MOF **MOFid** (EMA teacher) |
| Predictor + PE | MLP on \(z_n\) + \(y^*\) embedding |
| Finetune property head | Decode heads → MOFid; then assemble+chunk flow |
| Motifs / monomers | Metal / linker / topology tokens (LEMO) |

Ab24 atom-JEPA failed; Ab25 BB-JEPA was design-only. **This** uses LEMO’s
string space as the JEPA view (what you asked for).

## Prerequisites

1. Ab27 MOFid tables for CO2 (`build_mofid_table.py`)  
2. Optional: Ab27 chunk-flow checkpoint for the refine stage  

## Local / PRAGYA

```bash
# After Ab27 mofid tables exist:
PROP=co2_up_mean
A27=after_break/ablation_27_chunk_flow
A28=after_break/ablation_28_mofid_jepa

python $A28/build_jepa_pairs.py \
  --mofid-csv $A27/labels/mofid_train_${PROP}_fd.csv \
  --out $A28/labels/jepa_pairs_train_${PROP}_fd.csv --k 5

python $A28/train_jepa.py \
  --pairs $A28/labels/jepa_pairs_train_${PROP}_fd.csv \
  --out $A28/clouds/mofid_jepa_${PROP}_fd.pt

python $A28/generate_mofid.py \
  --ckpt $A28/clouds/mofid_jepa_${PROP}_fd.pt \
  --queries data/odac_nle150_prop_${PROP}_fd/queries_test.csv \
  --pool-mofid $A27/labels/mofid_train_${PROP}_fd.csv \
  --labels after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \
  --k 5 --out $A28/results/pred_mofid_${PROP}_fd.csv

# Chunk refine (needs Ab27 chunk ckpt)
python $A28/run_chunk_refine.py \
  --pred $A28/results/pred_mofid_${PROP}_fd.csv \
  --pool data/odac_nle150_prop_${PROP}_fd/train.csv \
  --chunk-ckpt $A27/clouds/chunk_flow_${PROP}_fd.pt \
  --out $A28/results/refine_jepa_${PROP}_fd
```

```bash
ABL28_PROP=co2_up_mean ABL28_FD=1 \
  bash after_break/ablation_28_mofid_jepa/pragya/submit.sh all
```

## Smoke

```bash
python after_break/ablation_28_mofid_jepa/tests/smoke_ablation28.py
```
