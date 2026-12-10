# De novo run summary: `assemble_bridge_co2_wc_ms3all_n64`

**Stages.** *Ab30* (`Goal1LatentCFM` + `recipe_prop_head` + `Goal2AR`) is the property-conditioned inverse-design stage: it turns the target y* into ranked novel recipes. *Ab31* is **de novo geometric relaxation** of the PORMake-built structures (+ clash relief), **not y\* steering**: the shuffled-y\* control (`relaxation_not_steering`) shows its error change is independent of the y\* it is given.

**Shuffled-y\* control (n=4331 de novo structures): verdict `relaxation_not_steering`.** Ab31 changes the surrogate error |ŷ−y\*| by -0.0600 [-0.0689, -0.0512] with the true y\* and by -0.0600 with shuffled y\*; paired shuffled−true = 0.0000 [-0.0005, 0.0005] (a CI containing 0 means true y\* is not measurably better). Slope of the Ab31 move toward the conditioning target: 0.088 (true) vs 0.009 (shuffled). Scores are OOF-surrogate predictions (same model family as the reranker), not DFT/GCMC.

Generation: n_samples=64, cfg_scale=2.5, T=0.0, prefer_novel=True, recipe head=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline/hydra/singlerun/ablation_30_co2_wc_staged/recipe_prop_head.pt; queries with >=1 valid recipe 1.0000, >=1 novel recipe 0.9648 (strict, linker-order-insensitive: 0.9440), selected novel 0.9648
  unique cands/query 59.9560, novel cands/query 4.0078, valid-sample fraction 0.9992, mean |z| 22.2262 (noise-prior ref 22.4007)
  generation: device=cpu, shards=16, seed=0
  head |y_hat - y*| of top-1 novel 0.1160 vs mean over novel 0.3513

## Headline metrics (separate denominators)

| metric | value | definition |
|---|---|---|
| Query-level de novo rate | 4331/5000 = 86.6% | queries whose SELECTED structure is a PORMake de novo build (several queries can share one recipe) |
| Query-level template-copy rate | 11.7% | queries answered with a verbatim ARC train CIF (exact recipe or nearest-recipe fallback) |
| Distinct de novo recipes | raw 1200, canonical 1167 | distinct recipes behind the de novo rows (<= rows; canonical = linker order ignored) |
| Pre-check pass (recipe-level) | 2278/5034 = 45.3% | distinct novel candidate recipes PORMake can deterministically build (before any build) |
| Recipe-level build success | 2161/2207 = 97.9% | distinct recipes attempted by the real builder that built (failures: {"clash": 29, "rmsd": 17}); NOT the query-level fraction |
| Query-level: >=1 built given >=1 buildable | 99.84% | per-query fraction (a different denominator from recipe-level build success) |
| Validity, Ab31 rows, PRE clash relief | 85.2% | min_dist >= floor and bonded fraction > 0.5 on the raw Ab31 output |
| Validity, Ab31 rows, POST clash relief | 100.0% | 100% is BY CONSTRUCTION (relief pushes atoms to the 0.6 A floor); not a chemical / stability check |
| Overall valid-CIF rate (all queries) | 98.3% | 4915 of 5000 queries have a CIF; the rest got no structure |
| Baseline: predict train mean | MAE 0.639 | exact value from the run (3 decimals); lower is better |
| Baseline: random train CIF (label) | MAE 0.823 | exact value from the run (3 decimals); lower is better |
| Baseline: random train CIF (surrogate OOF) | MAE 0.826 | exact value from the run (3 decimals); lower is better |
| De novo rows: surrogate MAE pre / post Ab31 | 0.540 / 0.480 (n=4331) | OOF-surrogate error vs y* (not DFT/GCMC); pre->post is relaxation/regression-to-mean unless the shuffled-y* control says otherwise |
| Novel vs 40k train (exact) | 1167/1167 = 100.0% of distinct recipes (100.0% of de novo rows) | recipe-level novelty; see full_arc_novelty.md |
| Novel vs full ARC (exact) | 881/1167 = 75.5% of distinct recipes (52.6% of de novo rows) | recipe-level novelty; see full_arc_novelty.md |
| Novel vs full ARC (strict, linker order ignored) | 524/1167 = 44.9% of distinct recipes (38.8% of de novo rows) | recipe-level novelty; see full_arc_novelty.md |
| Recipe-stage control (eval folds) | A MAE 0.540; A0 MAE 0.637; B MAE 0.641; C_query MAE 0.644; C_global MAE 0.751; D MAE 0.541 | A=selected, A0=head only, B=no head, C=random, D=random+rerank; see recipe_stage_control.md |

## Full metric dump

| metric | this run | reference |
|---|---|---|
| n_queries | 5000 |  |
| frac_queries_ge1_novel_candidate | 0.9648 |  |
| frac_queries_ge1_denovo_built | 0.8832 |  |
| pormake_denovo_rate | 0.8662 |  |
| novel_recipe_rate_selected | 0.9648 |  |
| template_fallback_rate | 0.0816 |  |
| template_copy_rate | 0.1168 |  |
| mean_denovo_built_per_query | 2.0202 |  |
| mean_novel_candidates_per_query | 4.0078 |  |
| mean_denovo_attempted_per_query | 2.0464 |  |
| frac_QUERIES_with_denovo_built_given_novel (query-level) | 0.9154 |  |
| frac_queries_ge1_buildable_novel (after pre-check) | 0.8846 |  |
| mean_buildable_novel_candidates_per_query | 2.1422 |  |
| frac_QUERIES_with_denovo_built_given_buildable (query-level, NOT recipe-level) | 0.9984 |  |
| precheck: recipes checked / passed | 5034 / 2278 |  |
| precheck: rejected by reason | {"linker_no_consensus": 705, "code_unused": 672, "rmsd": 482, "no_metal_frag": 378, "linker_ambiguous": 272, "cn_mismatch_node": 154, "cn_mismatch_metal": 77, "topo_missing": 16} |  |
| max_attempts / max_per_query / denovo_max_rmsd | 12 / 4 / 0.5 |  |
| denovo_failures (all rounds) | {"n_attempted": 2207, "n_failed": 46, "fail_reasons": {"clash": 29, "rmsd": 17}, "rmsd_fail_count": 17, "rmsd_fail_le_0.50": 0, "rmsd_fail_le_0.70": 17, "max_rmsd_used": 0.5} |  |
| rerank_mean_abs_err_first_built(rerank models) | 0.5999 |  |
| rerank_mean_abs_err_selected(rerank models) | 0.5015 |  |
| valid_cif_rate_pre | 0.9830 |  |
| valid_cif_rate_ref_raw_all | 0.8548 |  |
| valid_cif_rate_ref_after_relief_all | 0.9830 |  |
| n_refined_by_ab31 | 4331 |  |
| valid_cif_rate_ab31_rows_raw | 0.8520 |  |
| valid_cif_rate_ab31_rows_after_relief | 1.0000 |  |
| refined_cif_source | clash_relieved |  |
| refined_cif_source_counts | {"raw": 2964, "clash_relieved": 1367, "template_unrefined": 584, "none": 85} |  |
| pre_mae_all | 0.4965 |  |
| pre_pearson_all | 0.5537 |  |
| train_mean_baseline_mae | 0.6391 |  |
| refine_effect_refined_rows_only | {"n_paired": 4331, "mean_delta_mae": -0.060008975035723576, "median_delta": -0.047150849531173655, "frac_improved": 0.5839298083583468, "frac_worsened": 0.4160701916416532, "frac_tied": 0.0, "note": "delta = |ref - y*| - |pre - y*| per query; negative mean_delta_mae = refinement moves toward y*", "scorer": "fold-matched, rows with refined_cif_source in {clash_relieved, raw}"} |  |
| relief_effect | {"n_paired": 1367, "mean_delta_mae": 0.006351324311246641, "median_delta": -0.005178123712539673, "frac_improved": 0.5325530358449159, "frac_worsened": 0.46744696415508413, "frac_tied": 0.0, "note": "delta = |y_hat(relieved) - y*| - |y_hat(raw Ab31 output) - y*| on rows where relief changed the CIF; ~0 means relief does not drive the reported property numbers", "mean_abs_dy_hat": 0.06445013706101582} |  |
| surrogate_eval_models | [3, 4] |  |
| denovo_rows_pre_mae | 0.5403 |  |
| denovo_rows_ref_mae | 0.4803 |  |
| denovo_rows_n | 4331 |  |
| denovo_rows_pre_pearson | 0.5172 |  |

Notes: with --rerank-surrogate the de novo structure is chosen with fold models --rerank-models and the property error above is scored with the other folds (--eval-models), so it is not the selecting model's own error; both are the same OOF-surrogate family, not DFT/GCMC. Ab31 (geometric relaxation) ran only on de novo rows; template_unrefined rows are the assembled template. Candidates are screened by a deterministic PORMake buildability pre-check BEFORE the --max-attempts trim, so attempts go to buildable recipes; 'novel candidates' counts recipes before the screen, 'buildable' after it. Property accuracy comes from the Ab30 recipe stage (head ordering + surrogate rerank, which is selection-biased by construction), not from Ab31.
