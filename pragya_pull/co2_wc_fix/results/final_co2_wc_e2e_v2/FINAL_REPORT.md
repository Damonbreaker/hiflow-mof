# FINAL REPORT — ARC co2_wc e2e

Baseline = Goal1 translator (`pred_translator_co2_wc.csv`). Final = Goal1 CFM start_mode=noise (`pred_cfm_noise_co2_wc.csv`) → assemble → Ab31 `co2_wc_mean_fd` refine.

## A. Recipe-level inverse design (Ab30: y* → metal;;linkers;;topo)

| metric | baseline | final | majority-class | random-from-train-marginal |
|---|---|---|---|---|
| n_queries | 5000 | 5000 |  |  |
| unique_preds | 2401 | 2298 |  |  |
| unique_pred_rate | 0.4802 | 0.4596 |  |  |
| exact_recipe_rate | 0.0002 | 0.0008 | 0.0012 | 0.0004 |
| metal_ok_rate | 0.4220 | 0.4200 | 0.4582 | 0.3297 |
| linker_ok_rate | 0.0008 | 0.0014 | 0.0046 | 0.0011 |
| topo_ok_rate | 0.3966 | 0.4096 | 0.2982 | 0.2209 |
| copy_neighbour_rate | 0.7134 | 0.0012 |  |  |
| novel_recipe_rate | 0.0882 | 0.0734 |  |  |

Majority class = always predict the train mode (metal: `m3`, linker: `o23|o25`, topo: `pcu`, recipe: `m3;;o6|o25;;nbo`).

## B. 3D structures: assembly + Ab31 template-seeded refinement

Seen recipes reuse the exact ARC train CIF; novel recipes are built de novo by PORMake from decomposed ARC building blocks (nearest-recipe template only if that fails). Ab31 refines whichever 3D seed was produced, so it is a *template-seeded* refinement, not de novo 3D generation.

| metric | baseline | final |
|---|---|---|
| assembly.n_queries | 5000 | 5000 |
| assembly.n_assembled_ok | 5000 | 4998 |
| assembly.assembly_success_rate | 1.0000 | 0.9996 |
| assembly.novel_recipe_rate | — | 0.0734 |
| assembly.template_exact_rate | — | 0.9266 |
| assembly.pormake_denovo_count | — | 169 |
| assembly.pormake_denovo_rate | — | 0.0338 |
| assembly.novel_recipe_denovo_rate | — | 0.4605 |
| assembly.template_fallback_rate | — | 0.0392 |
| assembly.template_copy_rate | 1.0000 | 0.9658 |
| assembly.pormake_importable | — | True |
| assembly.pormake_blocker | — | — |
| refine.results_json_present | True | True |
| refine.n_ok | 5000 | 4998 |
| refine.n_fail | 0 | 0 |
| refine.ckpt | /home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_31_co2_up_mean_fd/chunk_cfm.pt | /home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt |
| refine.clash_relief | — | True |
| refine.n_relief_applied | — | 1382 |
| geometry.n_refined_scored | 5000 | 4998 |
| geometry.frac_ok | 0.8638 | 1.0000 |
| geometry.mean_ref_min_dist | 0.8457 | 0.9261 |
| geometry.mean_chunk_rms | 0.3958 | 0.3499 |
| geometry.pre_valid_cif_rate | 1.0000 | 0.9996 |
| geometry.ref_valid_cif_rate_raw | 0.8638 | 0.8788 |
| geometry.ref_valid_cif_rate_after_relief | — | 0.9996 |
| geometry.ref_valid_cif_rate | 0.8638 | 0.9996 |
| geometry.ref_mean_min_dist_raw | 0.8457 | 0.8545 |
| geometry.ref_mean_min_dist | 0.8457 | 0.9261 |

**Caveat (baseline refine checkpoint):** the baseline bridge's Ab31 refine used `/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_31_co2_up_mean_fd/chunk_cfm.pt`, the final bridge used `/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_31_co2_wc_mean_fd/chunk_cfm.pt`. Refine-stage columns (refine.*, geometry.*, refined-CIF property rows) are therefore not like-for-like between baseline and final; Section A (recipe level) is unaffected.

De novo failure reasons (unique recipes, final): `{"no_metal_frag": 47, "rmsd": 46, "code_unused": 33, "linker_no_consensus": 29, "linker_ambiguous": 9, "topo_missing": 7, "cn_mismatch_node": 4, "cn_mismatch_metal": 3, "clash": 1}`

## C. Property vs y* (final bridge; OOF surrogate)

Surrogate: `rdf_mlp_oof_ensemble` — OOF MAE 0.1441, OOF r 0.9623, val MAE 0.1258. Template CIFs are scored by the fold model that never saw them.

| scorer / baseline | n | MAE | RMSE | Pearson r |
|---|---|---|---|---|
| template label (exact ARC y of template CIF) | 4829 | 0.3409 | 0.5368 | 0.8033 |
| pre CIF, strict OOF surrogate | 4998 | 0.3473 | 0.5448 | 0.7908 |
| refined CIF, fold-matched surrogate (leak-free) | 4998 | 0.4086 | 0.5855 | 0.7342 |
| refined CIF, 5-fold ensemble | 4998 | 0.3659 | 0.5424 | 0.7682 |
| baseline: predict train mean | — | 0.6391 | 0.8364 | — |
| baseline: random train CIF (exact label) | 5000 | 0.8462 | 1.1794 | -0.0045 |
| baseline: random train CIF (OOF surrogate) | 5000 | 0.8341 | 1.1619 | -0.0109 |

Refine effect (fold-matched, n=4998): mean Δ|err| = 0.0613 (negative = toward y*), improved 0.403, worsened 0.597, tied 0.000.

OOF leakage check: 4829 template rows scored by their held-out fold, 0 outside the surrogate train set, n_leaky = 0, max |Δ| vs stored OOF = 0.000000.

## Verdict

- **delta_copy_neighbour_rate**: -0.7122
- **delta_linker_ok_rate**: 0.0006
- **delta_unique_pred_rate**: -0.020600000000000007
- **copy_reduced**: True
- **linker_improved**: True
- **recipe_beats_majority**: {'metal': False, 'linker': False, 'topo': True}
- **3d_surrogate_mae_beats_train_mean**: True
- **3d_surrogate_mae_beats_random_cif**: True
- **refine_moves_toward_y_star**: False
