# FINAL REPORT — ARC co2_wc e2e

Baseline = Goal1 translator (`pred_translator_co2_wc.csv`). Final = Goal1 CFM start_mode=noise (`pred_cfm_noise_co2_wc.csv`) → assemble → Ab31 `co2_wc_mean_fd` refine.

## Recipe metrics

| metric | baseline | final |
|---|---|---|
| n_queries | 5000 | 5000 |
| unique_preds | 2401 | 2298 |
| unique_pred_rate | 0.4802 | 0.4596 |
| exact_recipe_rate | 0.0002 | 0.0008 |
| metal_ok_rate | 0.422 | 0.42 |
| linker_ok_rate | 0.0008 | 0.0014 |
| topo_ok_rate | 0.3966 | 0.4096 |
| copy_neighbour_rate | 0.7134 | 0.0012 |

## Assembly / refine / geometry

| metric | baseline | final |
|---|---|---|
| assembly.n_queries | 5000 | 5000 |
| assembly.n_assembled_ok | 5000 | 5000 |
| assembly.n_unique_assembled_ok | 2401 | 2298 |
| assembly.assembly_success_rate | 1.0 | 1.0 |
| refine.results_json_present | True | True |
| refine.n_ok | 5000 | 5000 |
| refine.n_fail | 0 | 0 |
| refine.ckpt | /home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_31_co2_up_mean_fd/chunk_cfm.pt | /home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt |
| geometry.n_refined_scored | 5000 | 5000 |
| geometry.frac_ok | 0.8638 | 0.8802 |
| geometry.mean_ref_min_dist | 0.8457409383362752 | 0.8555228344384741 |
| geometry.mean_chunk_rms | 0.39576292899011806 | 0.34917273359014755 |

## Verdict

- **delta_copy_neighbour_rate**: -0.7122
- **delta_linker_ok_rate**: 0.0006
- **delta_unique_pred_rate**: -0.020600000000000007
- **copy_reduced**: True
- **linker_improved**: True
- **note**: Property (y) scores are not computed here: eval_assemble_bridge.py only reports the y* distribution.
