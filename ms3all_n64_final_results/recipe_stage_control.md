# Recipe-stage control: `assemble_bridge_co2_wc_ms3all_n64`

Eval folds [3, 4] (held out from reranking folds [0, 1, 2]); pre-Ab31 PORMake CIFs; vs y*. 4331/4331 de novo queries used; mean pool 2.38 built candidates; 3039 queries (70.2%) have >=2.
A recompute check vs e2e_eval pre_y_hat: max |diff| = 4.77e-07 over 4331 rows (ok).

### All de novo queries (n=4331 queries)

| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |
|---|---|---|---|
| A | 0.540 [0.521, 0.560] | 0.870 [0.839, 0.901] | 0.517 [0.491, 0.541] |
| A0 | 0.637 [0.616, 0.659] | 0.982 [0.951, 1.014] | 0.375 [0.350, 0.398] |
| B | 0.641 [0.619, 0.662] | 0.985 [0.955, 1.016] | 0.358 [0.333, 0.383] |
| C_query | 0.644 [0.623, 0.665] | 0.987 [0.957, 1.016] | 0.360 [0.338, 0.382] |
| C_global | 0.751 [0.729, 0.773] | 1.121 [1.091, 1.152] | 0.007 [-0.007, 0.020] |
| D | 0.541 [0.522, 0.561] | 0.869 [0.838, 0.900] | 0.520 [0.495, 0.544] |

| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |
|---|---|---|---|---|
| A_minus_C_global | -0.211 [-0.223, -0.199] | -0.251 [-0.268, -0.234] | +0.510 [+0.481, +0.538] | A better (lower MAE; CI excludes 0) |
| A0_minus_C_global | -0.114 [-0.123, -0.104] | -0.139 [-0.151, -0.126] | +0.367 [+0.338, +0.394] | A0 better (lower MAE; CI excludes 0) |
| A_minus_C_query | -0.103 [-0.111, -0.097] | -0.117 [-0.128, -0.106] | +0.158 [+0.140, +0.174] | A better (lower MAE; CI excludes 0) |
| A0_minus_C_query | -0.007 [-0.013, -0.000] | -0.005 [-0.014, +0.004] | +0.015 [-0.004, +0.033] | negligible: CI excludes 0 but |dMAE|=0.007 < 0.01 (practically no difference) |
| A0_minus_B | -0.003 [-0.011, +0.004] | -0.003 [-0.015, +0.008] | +0.017 [-0.006, +0.039] | no detectable difference (CI includes 0) |
| A_minus_B | -0.100 [-0.109, -0.092] | -0.116 [-0.130, -0.102] | +0.160 [+0.136, +0.183] | A better (lower MAE; CI excludes 0) |
| A_minus_D | -0.000 [-0.002, +0.001] | +0.001 [-0.002, +0.004] | -0.002 [-0.007, +0.001] | no detectable difference (CI includes 0) |
| A_minus_A0 | -0.097 [-0.106, -0.089] | -0.112 [-0.125, -0.100] | +0.143 [+0.121, +0.165] | A better (lower MAE; CI excludes 0) |
| D_minus_C_query | -0.103 [-0.110, -0.096] | -0.118 [-0.128, -0.107] | +0.160 [+0.143, +0.176] | D better (lower MAE; CI excludes 0) |

### Queries with >=2 buildable candidates (head ordering can matter) (n=3039 queries)

| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |
|---|---|---|---|
| A | 0.543 [0.519, 0.567] | 0.879 [0.841, 0.917] | 0.542 [0.516, 0.569] |
| A0 | 0.681 [0.653, 0.709] | 1.034 [0.995, 1.073] | 0.365 [0.341, 0.392] |
| B | 0.686 [0.658, 0.713] | 1.039 [1.000, 1.077] | 0.342 [0.314, 0.372] |
| C_query | 0.691 [0.663, 0.717] | 1.041 [1.003, 1.077] | 0.346 [0.324, 0.368] |
| C_global | 0.799 [0.769, 0.826] | 1.171 [1.133, 1.207] | 0.017 [0.002, 0.033] |
| D | 0.544 [0.520, 0.568] | 0.878 [0.839, 0.916] | 0.545 [0.519, 0.573] |

| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |
|---|---|---|---|---|
| A_minus_C_global | -0.255 [-0.270, -0.241] | -0.292 [-0.312, -0.272] | +0.525 [+0.496, +0.557] | A better (lower MAE; CI excludes 0) |
| A0_minus_C_global | -0.117 [-0.128, -0.106] | -0.137 [-0.151, -0.123] | +0.348 [+0.320, +0.379] | A0 better (lower MAE; CI excludes 0) |
| A_minus_C_query | -0.147 [-0.157, -0.138] | -0.161 [-0.176, -0.147] | +0.196 [+0.177, +0.216] | A better (lower MAE; CI excludes 0) |
| A0_minus_C_query | -0.009 [-0.018, -0.001] | -0.006 [-0.018, +0.005] | +0.020 [-0.003, +0.043] | negligible: CI excludes 0 but |dMAE|=0.009 < 0.01 (practically no difference) |
| A0_minus_B | -0.005 [-0.016, +0.007] | -0.005 [-0.020, +0.010] | +0.023 [-0.008, +0.052] | no detectable difference (CI includes 0) |
| A_minus_B | -0.143 [-0.155, -0.130] | -0.159 [-0.178, -0.141] | +0.200 [+0.169, +0.229] | A better (lower MAE; CI excludes 0) |
| A_minus_D | -0.001 [-0.003, +0.002] | +0.001 [-0.002, +0.006] | -0.003 [-0.010, +0.002] | no detectable difference (CI includes 0) |
| A_minus_A0 | -0.138 [-0.150, -0.127] | -0.155 [-0.172, -0.138] | +0.177 [+0.149, +0.203] | A better (lower MAE; CI excludes 0) |
| D_minus_C_query | -0.147 [-0.156, -0.138] | -0.162 [-0.177, -0.148] | +0.200 [+0.180, +0.218] | D better (lower MAE; CI excludes 0) |

## Verdict (paired bootstrap, 95% CI on MAE difference)

```json
{
  "recipe_stage_vs_global_random_buildable_novel": {
    "A_selected": "A better (lower MAE; CI excludes 0)",
    "A0_head_only": "A0 better (lower MAE; CI excludes 0)"
  },
  "head_ordering_within_query_all": {
    "A0_vs_C_query": "negligible: CI excludes 0 but |dMAE|=0.007 < 0.01 (practically no difference)",
    "A0_vs_B": "no detectable difference (CI includes 0)"
  },
  "head_ordering_within_query_pool_ge2": {
    "A0_vs_C_query": "negligible: CI excludes 0 but |dMAE|=0.009 < 0.01 (practically no difference)",
    "A0_vs_B": "no detectable difference (CI includes 0)",
    "A_vs_D": "no detectable difference (CI includes 0)"
  },
  "head_beyond_rerank_all": "no detectable difference (CI includes 0)"
}
```

Arms: **A** = selected de novo build (head-ordered + surrogate rerank), e2e_eval pre_y_hat; **A0** = head-ordered, no rerank: best cand_rank among built pool; **B** = no head ordering: most sample votes first, seeded random tie-break; **C_query** = random built candidate from the query's pool (mean of 5 seeds); **C_global** = random built novel recipe from the global pool, ignoring the query (mean of 5 seeds); **D** = random k built candidates (k = run's n_denovo_built), best by rerank folds (mean of 5 seeds)

Caveats: scores are out-of-fold SURROGATE predictions (RDF/pore MLP trained on ARC crystals), not DFT/GCMC, and not validated on PORMake structures; pool = recipes PORMake actually built in the run (best-first): the tail of the generated candidates is thinner than in the generator's own pool; A is selected with the rerank folds against y*; the evaluation folds are disjoint, but both belong to the same surrogate family (shared blind spots); with one buildable candidate per query all arms coincide: only the pool>=2 subset can show head ordering.
