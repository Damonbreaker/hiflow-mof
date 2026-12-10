# Ab34 lattice-strain / per-MOF audit (read-only)

## A. Training-data contract

```json
{
 "periodic_graph": {
  "r_cut_A (ChunkFlowNet.edges)": 4.5,
  "r_halo_A (halo.R_HALO)": 3.5,
  "max_halo": 96,
  "n_max_active": 40,
  "construction": "ASE periodic neighbour list over EVERY lattice image within r_halo of an active atom (valid for cells shorter than 2 r_halo); halo atoms are fixed context (is_halo=1), chunk coordinates are relative to the chunk centroid"
 },
 "sigma_x_paper_recipe": {
  "sigma_local_max_A": 0.12,
  "draw": "sigma ~ U(0, sigma_local_max) per chunk; x0 = x1 + zero-mean N(0, sigma^2) on ACTIVE atoms (SeqPhysFlow.make_x0)",
  "shift_sigma": 0.0,
  "max_rot_deg": 0.0,
  "p_clean_internal": 0.0,
  "lattice": "FIXED: the cell is never perturbed in Ab32 (no lattice variable exists)"
 },
 "cache_probe": {
  "cache": "/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/ablation_34_crystalflow_joint/clouds/cf_smoke_train.pt",
  "n_chunks": 47,
  "n_cells": 10,
  "y_label": "co2_wc (Ab29 label CSV mofid_arc_co2_wc_{split}.csv)",
  "fraction_chunks_with_finite_y": 1.0,
  "y_mean": 0.9225231,
  "y_std": 0.6442942566137696,
  "chunk_row_keys": [
   "atom_indices",
   "cent",
   "cls",
   "hx",
   "hz",
   "kind",
   "material_id",
   "pvec",
   "pz",
   "sbu_index",
   "x",
   "y",
   "z"
  ],
  "cells_have_exact_cell_matrix": true,
  "rows_have_centroid(cent)": true,
  "y_is_attached_to_each_training_CIF": true
 }
}
```

## B. Lattice strain prior (PORMake -> UMA-relaxed)

**unavailable**: no shard_*.jsonl under /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline/after_break/paper_artifacts/icml_baselines/uma_scaled_60 (they live on PRAGYA; only uma_scaled_60_summary.json (no volume_ratio) is in this checkout)

Default `sigma_k = 0.04` is therefore UNCALIBRATED here (rerun with --uma-dir on PRAGYA).

### full 6-D drift (relaxed - input)

n=2 sigma_k(rms over comps)=0.00019295519545134158 per-comp=[0.00025414338170375023, 0.00023873783648624837, 0.00030811543016399554, 4.1866715865322155e-05, 7.080781436905616e-05, 1.019533706286643e-05]

## C. Exchangeable sites per MOF

### arc_train_sample (n=500)

| quantity | median | p25-p75 | p05-p95 | max |
|---|---|---|---|---|
| atoms_per_mof | 97 | 76-164 | 53.9-452 | 700 |
| M2_sites_per_mof | 2 | 2-4.5 | 0-12 | 24 |
| M3_sites_per_mof | 0 | 0-0 | 0-4 | 4 |
| exchangeable_metal_sites_per_mof | 2 | 2-4.5 | 2-12 | 24 |
| terminal_H_on_C_per_mof | 26.5 | 16.8-48 | 8-136 | 256 |
| terminal_F_per_mof | 0 | 0-0 | 0-6 | 144 |
| terminal_Cl_per_mof | 0 | 0-0 | 0-1 | 32 |
| terminal_Br_per_mof | 0 | 0-0 | 0-0 | 32 |
| terminal_monovalent_on_C_per_mof | 28 | 18-48 | 10-144 | 256 |
| mutable_sites_per_mof | 30 | 20-54 | 12-156 | 268 |
| frac_atoms_mutable_per_mof | 0.309 | 0.258-0.349 | 0.172-0.417 | 0.481 |

MOFs with M2 / M3 / both: 0.77 / 0.23 / 0.00; with any halogen on C: 0.174

### strict_novel_pormake_sample (n=300)

| quantity | median | p25-p75 | p05-p95 | max |
|---|---|---|---|---|
| atoms_per_mof | 296 | 160-546 | 85.9-1.07e+03 | 1.87e+03 |
| M2_sites_per_mof | 8 | 1.5-16 | 0-36 | 72 |
| M3_sites_per_mof | 0 | 0-0.5 | 0-8 | 32 |
| exchangeable_metal_sites_per_mof | 8 | 4-16 | 2-36 | 72 |
| terminal_H_on_C_per_mof | 80 | 44-144 | 23.9-288 | 528 |
| terminal_F_per_mof | 0 | 0-0 | 0-0 | 0 |
| terminal_Cl_per_mof | 0 | 0-0 | 0-0 | 0 |
| terminal_Br_per_mof | 0 | 0-0 | 0-0 | 0 |
| terminal_monovalent_on_C_per_mof | 80 | 44-144 | 23.9-288 | 528 |
| mutable_sites_per_mof | 90 | 48-160 | 26-321 | 576 |
| frac_atoms_mutable_per_mof | 0.308 | 0.278-0.339 | 0.212-0.382 | 0.462 |

MOFs with M2 / M3 / both: 0.75 / 0.25 / 0.00; with any halogen on C: 0.000

protected files unchanged: `True`