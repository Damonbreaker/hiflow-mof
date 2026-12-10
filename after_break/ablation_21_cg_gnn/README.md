# Ablation 21: coarse-grained (SBU super-node) crystal graph encoder

Question: can a graph over **building blocks** (metal clusters, linkers) give a
representation in which energy-matched neighbours are distinguishable from the true
structure, and which predicts host properties (CO2 / H2O adsorption) better than
composition or mean-pooled UMA features? Only if yes does it replace the Ablation 19/20
retrieval descriptor in front of the (unchanged) Ablation 7 flow.

This is a representation test, not a generator. Nothing here touches Ablation 7.

## What is implemented

| file | role |
| --- | --- |
| `sbu.py` | SBU decomposition without MOFid (covalent-radius periodic bond graph). Kinds: 0 metal cluster (metals + carbon-free oxo/hydroxo/aqua groups bonded to them), 1 linker (non-metal component with carbon), 2 guest. Unwraps atoms through intra-SBU bonds, wrapped centroids, exact centroid-to-centroid vectors of bonded SBU pairs. |
| `build_cg_cache.py` | One cache per split (`cg_{train,val,test}.pt`). |
| `cg_model.py` | Tier 1: DeepSets over atoms in an SBU (element embedding, radial position, gyration radii, size, kind) -> SBU vector. Tier 2: periodic message passing on SBU centroids, 20 A cutoff (<= 24 neighbours) plus flagged bonded edges, attention + per-kind pooling. Backbones `painn` (scalar + vector, PaiNN) and `scalar` (SchNet-style control). Pure PyTorch. |
| `train_cg_encoder.py` | Supervised contrastive (positives: frames of the same MOF; batches = seed MOFs + MOFs of similar total energy) + masked property heads (`eads_co2/h2o_{min,mean}`, `log1p` GCMC uptakes, energy per atom). Then the diagnostics below. |
| `tests/smoke_ablation21.py` | Decomposition on real MOFs, rotation and permutation invariance of both backbones, gradient reach. |

Not implemented (honest scope): GemNet/DimeNet++ angle (triplet/quadruplet) blocks, MACE/NequIP
higher-order tensor products. The vector channels of PaiNN carry the orientation
information; `--axis-init` seeds channel 0 with the SBU principal axis (random sign
augmentation, so invariance is only approximate for that option).

## Diagnostics (`cg_report.json`)

For each val/test query frame, the pool is the 48 train frames whose total energy is closest
to the query (the Ablation 7/19 retrieval pool), for three representations: `cg`,
`composition`, `uma_meanpool`:

* `pool_spread`: mean pairwise cosine distance inside the pool; `true_spread`: query-to-pool;
  both raw and with the train mean removed (`centred`). Spread near zero means the pool
  cannot be told apart.
* `pool_nn_same_parent` vs `pool_same_parent_chance`: does the nearest pool member share the
  query's parent family (when one is in the pool)?
* `hit1/hit5_seen_parent`: nearest train frames by the representation, queries whose parent
  exists in train.
* `property_ridge`: ridge on MOF-mean embeddings -> labels (train -> val/test, lambda by
  parent-grouped CV), with the unseen-parent subset, and `composition+cg` to show what CG
  adds beyond composition.

Gate: proceed to a targeted-flow generation only if `cg` beats `uma_meanpool` on the centred
spread ratio and on same-parent hits, **and** `composition+cg` beats `composition` on at
least the adsorbate-energy labels on unseen parents.

## Cluster

```bash
# sync (from the local pipeline root)
rsync -avP --exclude '__pycache__' --exclude logs --exclude cache --exclude runs \
    after_break/ablation_21_cg_gnn/ <host>:<remote root>/after_break/ablation_21_cg_gnn/
rsync -avP after_break/ablation_20_property_flow/labels/mof_labels.csv \
    <host>:<remote root>/after_break/ablation_20_property_flow/labels/
# on PRAGYA, from the pipeline root
bash after_break/ablation_21_cg_gnn/pragya/submit.sh all      # cache -> painn, scalar
ABL21_AXIS=1 bash after_break/ablation_21_cg_gnn/pragya/submit.sh train   # axis-init arm
```

Local check: `python after_break/ablation_21_cg_gnn/tests/smoke_ablation21.py`.
