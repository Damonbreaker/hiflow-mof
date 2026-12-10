# Ablation 26 — LEMO × RetFlow (recipe-matched property flow)

**Goal:** keep RetFlow’s neighbour→flow inverse-design loop, but apply LEMO’s
lesson: **retrieve by reticular recipe** (topology / metal / linker), and
**condition on adsorption property \(y\)** — not total energy.

```text
y*  →  recipe R* (from query MOF / future LEMO)
    →  retrieve M_j by recipe match (not energy)
    →  RetFlow(M_j | y*) polish
    →  beat neighbour on y?
```

## What changed vs Ablation 7 / 20

| Piece | Ab7 | Ab20 | **Ab26** |
|---|---|---|---|
| Condition | DFT energy | GCMC uptake / eads | **same as Ab20** |
| Neighbour | energy-kNN | energy or property-kNN | **recipe-kNN (topo/metal/linker)** |
| Representation | atoms | atoms | atoms + **SBU recipe index** |
| LEMO data | — | — | ARC-MOF process labels for surrogate track |

Core code: `property_cloud.nearest_recipe*`, `seq_flow.retrieval_mode=recipe`,
`generate_property_cloud.py --retrieve-by recipe`.

## Prerequisites on PRAGYA

1. Pipeline root with `after_break/`, Joint python, UMA, Stage-1 prior  
   (`$HYDRA_JOBS/singlerun/ablation_1_study/stage1_n`).
2. ODAC `N≤150` CSVs (`ABL20_SRC_ROOT`, usually `data/odac_nle150`).
3. Labels: `after_break/ablation_20_property_flow/labels/mof_labels_ext.csv`
   (already built locally — rsync to cluster).
4. Optional Ab20 critic for scoring (or train one under Ab20).

## Sync from laptop

```bash
cd /path/to/uma_aligned_pipeline
rsync -avz --exclude '__pycache__' --exclude 'logs' --exclude 'data/arc_mof' \
  after_break/ablation_26_recipe_retflow \
  after_break/ablation_20_property_flow/labels \
  after_break/property_cloud.py after_break/seq_flow.py \
  after_break/scripts/generate_property_cloud.py \
  after_break/conf/model/ab26_stage3_recipe.yaml \
  after_break/conf/model/ab20_stage2_prop.yaml \
  after_break/conf/model/ab20_stage3_prop.yaml \
  after_break/conf/data/odac_nle150_prop.yaml \
  USER@pragya:/path/to/uma_aligned_pipeline/after_break/../   # adjust
# or rsync the whole after_break/ tree
```

## PRAGYA: train + eval (copy-paste)

```bash
cd $PIPELINE_ROOT   # uma_aligned_pipeline on PRAGYA

# Default: H2O uptake, family-disjoint, recipe retrieval
ABL26_PROP=h2o_up_mean ABL20_FD=1 ABL20_N_TOL=10 \
  bash after_break/ablation_26_recipe_retflow/pragya/submit.sh all

# Or stage-by-stage:
ABL26_PROP=h2o_up_mean ABL20_FD=1 bash .../submit.sh prep
ABL26_PROP=h2o_up_mean ABL20_FD=1 bash .../submit.sh stage2
ABL26_PROP=h2o_up_mean ABL20_FD=1 bash .../submit.sh stage3
ABL26_PROP=h2o_up_mean ABL20_FD=1 bash .../submit.sh gen
ABL26_PROP=h2o_up_mean ABL20_FD=1 bash .../submit.sh score

# Stronger LEMO-like property (CO2 / H2O log ratio) once H2O works:
ABL26_PROP=co2_h2o_log_ratio ABL20_FD=1 ABL20_LABELS=after_break/ablation_20_property_flow/labels/mof_labels_ext.csv \
  bash after_break/ablation_26_recipe_retflow/pragya/submit.sh all
```

### Ablation: require same topology only

```bash
ABL26_REQUIRE_SAME_TOPO=1 ABL26_PROP=h2o_up_mean ABL20_FD=1 \
  bash after_break/ablation_26_recipe_retflow/pragya/submit.sh gen
```

### Ablation: energy retrieve control (same trained recipe model)

```bash
ABL26_RETRIEVE_BY=energy GEN_SUFFIX=_energy_ctrl ABL26_PROP=h2o_up_mean ABL20_FD=1 \
  bash after_break/ablation_26_recipe_retflow/pragya/submit.sh gen
```

### Diagnose retrieval quality (after prep + cloud exist)

```bash
ABL26_PROP=h2o_up_mean ABL20_FD=1 \
  bash after_break/ablation_26_recipe_retflow/pragya/submit.sh diagnose
# -> labels/diagnose_*.json  (top1 same-topo/metal/linker: energy vs recipe)
```

## ARC-MOF labels (LEMO property track, optional)

```bash
# on a machine with internet (or PRAGYA login node)
bash after_break/ablation_26_recipe_retflow/download_arc_mof_labels.sh

python after_break/ablation_26_recipe_retflow/prepare_arc_property_table.py \
  --arc-dir after_break/ablation_26_recipe_retflow/data/arc_mof \
  --out after_break/ablation_26_recipe_retflow/labels/arc_postcomb_vsa.csv

python after_break/ablation_26_recipe_retflow/train_arc_surrogate.py \
  --arc-dir after_break/ablation_26_recipe_retflow/data/arc_mof \
  --labels after_break/ablation_26_recipe_retflow/labels/arc_postcomb_vsa.csv \
  --target log_co2_n2_selectivity \
  --out after_break/ablation_26_recipe_retflow/labels/arc_surrogate_selectivity.pt
```

Full ARC-MOF CIF → RetFlow needs a separate UMA featurization campaign; this
ablation **trains RetFlow on ODAC** (where UMA/ODAC caches already work) with
LEMO’s **retrieval + property** design. ARC tables train the **surrogate/oracle**.

## Success gate

In `BEATS_RECIPE_*.json` / `scores_recipe.json`:

* `frac_flow_beats_retrieval_sur` on **unseen parents** clearly **> 0.5**
* `diagnose_*.json`: recipe top1 same-topo ≫ energy top1 same-topo

## Layout

```text
ablation_26_recipe_retflow/
  build_recipe_table.py      # CIF/cache → topology, metal, linker
  build_recipe_cloud.py      # property cloud + recipe fields
  attach_query_recipes.py
  diagnose_recipe_retrieval.py
  download_arc_mof_labels.sh
  prepare_arc_property_table.py
  train_arc_surrogate.py
  pragya/{env,submit,prep,stage2,stage3,gen,score}.*
```
