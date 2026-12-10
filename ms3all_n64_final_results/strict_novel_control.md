# Strictly novel subset: `assemble_bridge_co2_wc_ms3all_n64`

**1682 de novo rows / 524 distinct canonical recipes** not found anywhere in ARC (of 4331 de novo rows). Surrogate folds [3,4], pre-Ab31 PORMake CIFs, vs y*. Train-mean baseline value = 0.871 mmol/g.
Cross-checks: A vs e2e_eval `pre_y_hat` max |diff| = 8.9e-16; y* max |diff| = 0.0e+00.


## Strictly novel rows (n=1682 rows)

| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |
|---|---|---|---|
| A | 0.658 [0.623, 0.695] | 0.996 [0.945, 1.047] | 0.525 [0.488, 0.562] |
| C_query | 0.835 [0.798, 0.873] | 1.185 [1.136, 1.232] | 0.341 [0.310, 0.375] |
| C_global | 0.996 [0.956, 1.038] | 1.362 [1.315, 1.411] | 0.004 [-0.017, 0.026] |
| train_mean | 0.753 [0.722, 0.783] | 0.996 [0.952, 1.039] | n/a (constant prediction) |

| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |
|---|---|---|---|---|
| A_minus_C_global | -0.338 [-0.365, -0.312] | -0.366 [-0.400, -0.336] | +0.521 [+0.480, +0.561] | A better (lower MAE; CI excludes 0) |
| A_minus_C_query | -0.177 [-0.193, -0.161] | -0.189 [-0.210, -0.167] | +0.184 [+0.158, +0.208] | A better (lower MAE; CI excludes 0) |
| A_minus_train_mean | -0.095 [-0.121, -0.067] | -0.000 [-0.033, +0.030] | n/a | A better (lower MAE; CI excludes 0) |
| C_query_minus_train_mean | +0.082 [+0.059, +0.107] | +0.188 [+0.167, +0.209] | n/a | train_mean better (lower MAE; CI excludes 0) |
| C_global_minus_train_mean | +0.243 [+0.222, +0.267] | +0.366 [+0.352, +0.380] | n/a | train_mean better (lower MAE; CI excludes 0) |

## Context: rows whose recipe already exists in ARC (n=2649 rows)

| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |
|---|---|---|---|
| A | 0.465 [0.442, 0.491] | 0.779 [0.739, 0.821] | 0.479 [0.447, 0.515] |
| C_query | 0.522 [0.498, 0.548] | 0.837 [0.799, 0.879] | 0.318 [0.298, 0.342] |
| C_global | 0.595 [0.571, 0.621] | 0.936 [0.897, 0.977] | 0.012 [-0.004, 0.029] |
| train_mean | 0.579 [0.562, 0.597] | 0.736 [0.707, 0.768] | n/a (constant prediction) |

| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |
|---|---|---|---|---|
| A_minus_C_global | -0.130 [-0.137, -0.122] | -0.157 [-0.168, -0.146] | +0.467 [+0.432, +0.506] | A better (lower MAE; CI excludes 0) |
| A_minus_C_query | -0.057 [-0.061, -0.053] | -0.058 [-0.065, -0.052] | +0.162 [+0.133, +0.190] | A better (lower MAE; CI excludes 0) |
| A_minus_train_mean | -0.113 [-0.130, -0.096] | +0.043 [+0.028, +0.058] | n/a | A better (lower MAE; CI excludes 0) |
| C_query_minus_train_mean | -0.056 [-0.074, -0.039] | +0.101 [+0.086, +0.116] | n/a | C_query better (lower MAE; CI excludes 0) |
| C_global_minus_train_mean | +0.017 [-0.002, +0.035] | +0.200 [+0.184, +0.215] | n/a | no detectable difference (CI includes 0) |

## Context: all de novo rows (n=4331 rows)

| arm | MAE [95% CI] | RMSE [95% CI] | Pearson r [95% CI] |
|---|---|---|---|
| A | 0.540 [0.521, 0.560] | 0.870 [0.838, 0.900] | 0.517 [0.493, 0.541] |
| C_query | 0.644 [0.622, 0.664] | 0.987 [0.955, 1.016] | 0.360 [0.338, 0.382] |
| C_global | 0.751 [0.727, 0.773] | 1.121 [1.089, 1.151] | 0.007 [-0.006, 0.021] |
| train_mean | 0.646 [0.630, 0.662] | 0.847 [0.821, 0.871] | n/a (constant prediction) |

| paired (a - b) | dMAE [95% CI] | dRMSE [95% CI] | dr [95% CI] | verdict (MAE) |
|---|---|---|---|---|
| A_minus_C_global | -0.211 [-0.223, -0.199] | -0.251 [-0.268, -0.234] | +0.510 [+0.484, +0.536] | A better (lower MAE; CI excludes 0) |
| A_minus_C_query | -0.103 [-0.110, -0.097] | -0.117 [-0.128, -0.106] | +0.158 [+0.141, +0.174] | A better (lower MAE; CI excludes 0) |
| A_minus_train_mean | -0.106 [-0.122, -0.091] | +0.023 [+0.006, +0.039] | n/a | A better (lower MAE; CI excludes 0) |
| C_query_minus_train_mean | -0.003 [-0.017, +0.012] | +0.140 [+0.127, +0.152] | n/a | no detectable difference (CI includes 0) |
| C_global_minus_train_mean | +0.105 [+0.089, +0.118] | +0.274 [+0.263, +0.284] | n/a | train_mean better (lower MAE; CI excludes 0) |

Caveats: OOF-surrogate predictions on PORMake CIFs (not DFT/GCMC, not validated on PORMake structures); A is selected with surrogate folds [0,1,2]; evaluation folds [3,4] are disjoint but the same model family; pool = recipes PORMake built (nearly all buildable candidates); recipe_prop_head ordering is not isolated here; novelty is relative to ARC-MOF only (DB0 naming parsed; other families unparsed).
