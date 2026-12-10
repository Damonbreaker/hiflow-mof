# Sprint 1 Truth Report: HiFlow-MOF Reproducibility Audit

- **Branch:** `sprint1-audit-and-fixes`, based on `pre-audit-baseline` at commit `c5f477d`, tag `v0.1-preprint-baseline`.
- **Scope:** read-only inspection. No checkpoint, result JSON or CSV was modified.
- **Workspace root:** `/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline`. All paths below are relative to it unless absolute.
- **Line numbers:** `main.tex` lines refer to `after_break/paper/icml2027/main.tex` as committed in `c5f477d`.
- **Helper scripts:** new audit-only scripts are in `audit/scripts/`. They read artifacts and write only to `/tmp`.

---

## Executive summary

The headline numbers mostly trace back to real artifacts. However, several claims in the paper are contradicted by the code or the checkpoints, are fabricated, or are statistically fragile. Ranked by severity:

| # | Severity | Finding | Evidence |
|---|---|---|---|
| 1 | **Critical** | SHCF is described as an "uncentered" CFM with "heavy-atom repulsion". The flagship `shcf.pt` was trained with `center_cfm=True` and `rep_heavy_only=False` (repulsion on all pairs including H). | `main.tex:238,244,613` vs. the `shcf.pt` cfg (Q6) |
| 2 | **Critical** | Encoder E is described as "Frozen PaiNN geometric encoder, ≈1.46M params". In reality it is a token Transformer `RecipeEncoder` with **6,546,432** parameters. The released `ard.pt` is a classification-head model, not the autoregressive decoder used by LRF. | `main.tex:606`; `staged_models.py:227-270`; `package_flagship_from_hydra.sh:31-36,61` (Q3) |
| 3 | **Critical** | The Figure 3 funnel bar **"2,230 assembled"** is not an observed count. It equals 2,278 × 0.979 and is hard-coded. The observed counts are 2,207 attempted and **2,161 built**. | `make_icml_figures.py:44`; `regen_publication_figures.py:142` (Q4) |
| 4 | High | Table 9 (S=20) reports strict MAE 0.532 / r 0.560 using only **28 of 74** strict-novel draws: those whose recipe already happened to be in the build cache with an OOF label. This is survivorship-biased (r 95% CI [0.24, 0.77]). Table 2's Single-Draw MAE 0.697 / r 0.181 is computed on 169 de novo rows. These are different estimands, not a contradiction. | `probe_goal2ar_mem_ablation.py:308-366`; `ablation_nfe_sweep_stage1.json` (Q2) |
| 5 | High | "537 unique strict-novel recipes" is `pred_mofid.nunique()` on raw, order-sensitive strings. The canonical count is **524**. The caption's "cache filter" explanation is wrong. | `run_icml_baselines.py:962`; `main.tex:354` (Q4) |
| 6 | High | The "SHCF (Ours)" arm was the ablation `no_strain_prior`. It was **picked as best on the same n=19 slice** it is reported on. That slice is the first 20 of a seed-0 shuffle of recipe-deduplicated cells, minus 1 UMA failure. It is **not selected by strain**. | `uma_compare_stages.py:90,181`; `merge_ab32_ablation_table.py:13`; `gather_paper_artifacts.py:423` (Q6) |
| 7 | High | Table 5 (n=60) compares **unpaired** medians (SHCF 10.30 vs. As-Assembled 12.34). The **paired median ΔF₀ = −0.31 eV/Å**, and the bootstrap CIs overlap almost entirely. | `uma_scaled_60_summary.json` (Q5) |
| 8 | Medium | HardFlow is a fixed 20-iteration push/pull with no convergence test. A single call stalls at 0.71–0.76 Å, starting from 0.5 Å, against d_min = 0.85 Å. | `ablation_hardflow_ab32.py:76-123` (Q6) |
| 9 | Medium | Table 6's leave-one-out arms use a different base recipe than "Ours". The noise-scale arm (v2) is confounded: 1.77M parameters, weights 80/20, Heun solver. | Q6 |
| 10 | Medium | The random-by-structure split means 94.8% of test query rows have a recipe seen in training. There is **no ID-level leak** (0/5,000). This explains the 93.3% memorization rate. | Q3, Q4 |
| 11 | Medium | Generators hard-code results instead of reading artifacts: `gather_paper_artifacts.py:206-226,688`; `run_icml_baselines.py:958-960,979-1002`. | Q1 |
| 12 | Medium | The release repo cannot reproduce `shcf.pt`. The config has weights 1.0/1.0, and `train_shcf.py` passes a non-existent `--cache` flag. | `stage3_shcf.yaml:14-17`; `train_shcf.py:32-40` (Q6) |
| 13 | Medium | Key raw artifacts are missing locally: Flagship per-query bridge rows, the 320k candidates, n=60 UMA rows, n=19 IDs, and a per-sample OOF vector. FIRE per-step logs were **never saved** (`logfile=None`). | Q7 |
| 14 | Low | Row-level bootstrap CIs on the 1,682 strict-novel rows ignore duplicated recipes (524 distinct), so they are optimistic. | Q4 |
| 15 | OK | Table 8 has **no column swap**: the t=0.85 row (100.0 / 92.0 / 0.849) matches the JSON. Only the old Springer draft (`sn-article.tex:282`) is stale. | Q5 |

---

## Q1. Active paper source location

**Verdict:** the Dec 10 `main.pdf` was built from `after_break/paper/icml2027/main.tex`. The other `main.tex`, in `after_break/paper/overleaf_upload/`, is byte-identical (42,982 B). There is no root-level `main.tex`, and none in `release_repo/`.

| Evidence | Value |
|---|---|
| `find . -name main.tex` | `after_break/paper/icml2027/main.tex` (2026-12-10 17:03:06) and `after_break/paper/overleaf_upload/main.tex` (17:04:22, identical copy) |
| `pdfinfo after_break/paper/icml2027/main.pdf` | CreationDate Thu Dec 10 17:03:06 2026 IST, Producer xdvipdfmx (tectonic), 13 pages |
| `main_anonymous_review.pdf` | same directory, 17:03:59 (`\icmlanontrue` build of the same source) |
| Other paper sources (not used by this PDF) | `after_break/paper/springer-nature_ab7_final/sn-article.tex` (Dec 9; older numbers, e.g. HardFlow t=0.85 row `93.0%/0.850` at line 282 vs `92.0%/0.849` in ICML and JSON), `after_break/paper/springer-nature/sn-article.tex` (Nov 24), nested repos `after_break/paper/research-article/` and `after_break/paper/springer-nature/` |
| Pre-layout-overhaul copy (same day, 15:26) | `/tmp/icml_backup_orig/main.tex` is **not in git**. A numeric-token diff against the current file shows changes only in layout widths (`0.86/0.92/0.82\textwidth`) and one restated `10.30` in the new conclusion paragraph. No table value changed. |

**Note on "uploaded Dec 10 main.pdf".** Two Dec 10 builds exist: the 15:26 pre-overhaul build and the 17:03 post-overhaul build. The commit `c5f477d` (tag `v0.1-preprint-baseline`) contains only the 17:03 source and PDF. The table numbers are identical in both, so every answer below applies to either PDF.

**Files tied to the PDF:**
- **TeX:** `after_break/paper/icml2027/{main.tex, references.bib, icml2026.sty, icml2026.bst, algorithm.sty, algorithmic.sty, fancyhdr.sty}`.
- **Figures** (`after_break/paper/icml2027/image/`): `graphical_abstract.pdf`, `fig_method_shcf.pdf`, `fig2_novelty_buildability_funnel.pdf`, `fig1_parity_and_controls.pdf`, `fig_main_benchmark_pareto.pdf`, `fig3_uma_3way_comparison.pdf`, `fig_ablations_hardflow_nfe.pdf`, `fig4_ablation_structures.pdf`, `fig_pore_realism_audit.pdf`.
- **Figure scripts:**
  - `after_break/paper_artifacts/make_icml_figures.py`: funnel, parity, pareto, uma, ablations, pore, structures.
  - `after_break/paper_artifacts/make_icml_schematics.py`: graphical abstract, method.
  - `after_break/paper_artifacts/icml_fig_style.py`.
  - Legacy: `after_break/paper/springer-nature_ab7_final/image/regen_publication_figures.py`, `after_break/paper_artifacts/plot_icml_paper_panels.py`, `plot_icml_baselines.py`.
- **Table generators:**
  - `after_break/paper_artifacts/gather_paper_artifacts.py`: Table 2 (via `table1()`), Table 3 (via `table2()`), and the auto tables in `after_break/paper_artifacts/tables/`.
  - `after_break/paper_artifacts/run_icml_baselines.py`: Table 4.
  - `run_uma_scaled_panel.py`: Table 5.
  - `ablation_hardflow_ab32.py`: Table 8.
  - `ablation_nfe_sweep_stage1.py`: Table 9.
  - `eval_pore_realism.py`: Table A3.
- **JSON/CSV artifacts behind the tables:**
  - `ms3all_n64_final_results/{e2e_eval.json, full_arc_novelty.json/.md, denovo_run_summary.json/.md, strict_novel_control.json/.md, recipe_stage_control.json/.md, pred_cfm_noise_co2_wc_ms3all_n64_gen_stats.json}`: Flagship.
  - `pragya_pull/co2_wc_fix/results/assemble_bridge_co2_wc_final_v2/{e2e_eval.json, e2e_eval.csv, assembly_log.csv}`: Single-Draw row of Table 2.
  - `after_break/paper_artifacts/icml_baselines/run_5k/{baselines_summary.json, *_query_results.csv}`: Table 4 and Fig. 5.
  - `after_break/paper_artifacts/icml_baselines/uma_scaled_60_summary.json`: Table 5 and Fig. 6.
  - `ablation_hardflow_ab32.json`: Table 8 and Fig. 7a.
  - `ablation_nfe_sweep_stage1.json`: Table 9 and Fig. 7b.
  - `eval_pore_realism.json`: Table A3 and Fig. A1.
  - `shared_cache/recipe_cache.jsonl`.
  - `after_break/paper_artifacts/tables/table3_uma_3way.*` and `table4_ab32_structural_validity.*`: Tables 6 and 7.
  - `after_break/paper_artifacts/showcase_manifest.json` and `showcase_cifs/`: Fig. A2.

**Hard-coded numbers in the generators (not read from artifacts):**
- `gather_paper_artifacts.py:206-226` (`known` dict). The Single-Draw de novo MAE/r (`mae_dn 0.6971, r_dn 0.1809`) and all Mid-Budget values (`denovo_rate 0.6340`) are hard-coded. `mae_dn/r_dn` are **never** overwritten from JSON; only `mae_all/r_all/denovo_rate/valid_cif` are. The Mid-Budget bridge (`assemble_bridge_co2_wc_msq500`) is not present locally, so 63.4% cannot be re-derived here.
- `gather_paper_artifacts.py:688`: `checked, passed = 5034, 2278` is hard-coded.
- `run_icml_baselines.py:958-960`: the HiFlow row's `recipe_validity_pct 99.92` and `buildable_success_pct 97.9` are hard-coded. The baselines' values are computed. `hiflow_published()` (lines 979-1002) is a fully hard-coded fallback.
- `make_icml_figures.py:44` (copied from `regen_publication_figures.py:142`): the funnel bar "Assembled = 2,230" is **not an observed count**; see Q4.

---

## Q2. Table 2 (Single-Draw) vs Table 9 (Euler NFE sweep, S=20)

**Sources:**
- **Table 2, Single-Draw row (`main.tex:294`).** The values come from the hard-coded `known["v2"]` at `gather_paper_artifacts.py:208-213`. They correspond to `pragya_pull/co2_wc_fix/results/assemble_bridge_co2_wc_final_v2/` ("final_v2", Dec 2-3, k=1). Recomputed from `e2e_eval.csv` (5,000 rows):
  - `pormake_denovo==True`: **169** rows, i.e. 169/5000 = **3.38%**.
  - MAE(`pre_y_hat` vs `y_star`) = **0.6971**, Pearson r = **0.1809**. Both match exactly.
  - The draws are `pred_cfm_noise_co2_wc.csv`: pred_mofid matches on **5000/5000** rows; the other four pred CSVs match on ≤0.16% of rows.
  - De novo rows are scored by the **5-fold ensemble**, not a held-out fold (`e2e_eval.json: pre.property.scorer = "strict OOF fold model (template) / ensemble (de novo)"`).
- **Table 9 (`main.tex:540-552`).**
  - Script: `after_break/paper_artifacts/ablation_nfe_sweep_stage1.py`.
  - JSON: `after_break/paper_artifacts/icml_baselines/ablation_nfe_sweep_stage1.json`.
  - S=20 arm (JSON lines 83-97): `n=1000, strict_novel_pct 7.4, strict_uniq 71, cache_hit_pct 99.2, cached_build_pct 40.3, cached_strict_mae 0.532092, cached_strict_r 0.559668, n_cache_scored 401, n_cache_strict_scored 28`.

**Why the two rows look contradictory.** They do not measure the same quantities.

| Aspect | Table 2 Single-Draw | Table 9 S=20 |
|---|---|---|
| Queries | all 5,000 test queries | first 1,000 test queries **in Flagship bridge order** (`select_queries(..., bridge_dir=...)`, `run_icml_baselines.py:180-210`, called at `ablation_nfe_sweep_stage1.py:173`) |
| "Novelty" numerator | **query rows assembled de novo by PORMake** (row-level, after assembly; 96.6% of rows reuse a verbatim train template, `template_copy_rate 0.9658`) | **decoded recipe not in full ARC set**, canonical (`label_recipe`, `probe_goal2ar_mem_ablation.py:308-320`), before any build |
| Relation | 3.38% = novel-recipe rate 7.34% × de-novo-build rate 46.05% (`e2e_eval.json: novel_recipe_rate 0.0734, novel_recipe_denovo_rate 0.4605`) | 7.4% is a recipe-level rate. It is directly comparable to Table 2's **7.34%** novel-recipe rate, **not** to 3.4% |
| MAE/r population | **169** built de novo rows (127 distinct recipes) | **28** strict-novel draws that also have a **built, OOF-scored entry in the shared cache** |
| Property scorer | `pre_y_hat` of this run's PORMake CIF, 5-fold ensemble | `oof_eval_34` of whichever CIF was cached for that canonical recipe (`cache_metrics`, `probe_goal2ar_mem_ablation.py:323-366`) |
| CFM ckpt / noise | `pred_cfm_noise_co2_wc.csv` (Dec 2; ckpt path not recorded in the CSV) | `hydra/singlerun/ablation_30_co2_wc_staged/goal1_cfm_noise.pt`, seeded z0 per query (`make_z0`, lines 49-60), cfg 2.5 |

**Survivorship / selection bias: confirmed for the Table 9 MAE/r columns.**
1. `cache_metrics` only scores a draw if (a) its canonical recipe is in `recipe_cache.jsonl` and (b) the cached row has a finite `oof_eval_34`. A finite value exists only for `build_ok=True` rows: in the local cache, `oof34=True` = **12,267 = build_ok=True** out of **150,596** rows.
2. For S=20, only **28 / 74** strict-novel draws (37.8%) survive. The other 46 are silently dropped. Overall, 401/1000 draws (40.1%) are scored.
3. The cache was filled by the Flagship N=64 runs and the external-baseline runs (`run_icml_baselines.py`, `RecipeCache.upsert`). Its OOF values are attached to recipes the Flagship pipeline or baselines already built. The Table 9 "SN MAE/r" is therefore **conditional on buildability and on prior inclusion in the Flagship/baseline cache**. The caption's "cache-backed strict-novel metrics" does not disclose the n=28 denominator.
4. **Statistical weight.** r=0.560 at n=28 has an approximate Fisher-z 95% CI of **[0.24, 0.77]**. For Table 2, r=0.181 at n=169 gives **[0.03, 0.32]**. These are analytic approximations; per-draw predictions were not saved, so no bootstrap is possible. The difference in r is driven by the n=28 build-surviving subset, not by S=20 being a better single-draw sampler.
5. "Valid%" = 100 for every S counts **token-valid parses**, not buildable recipes (`summarize_nfe`, lines 79-99).

**Conclusion.**
- Strict novelty is not ">2× higher": 7.4% (recipe-level, vs full ARC) is in line with 7.34% (recipe-level, vs train) in the v2 run.
- The "3× higher r" compares r on 28 cache-surviving, buildable strict-novel recipes against r on 169 de-novo-assembled rows from a different run, scorer and query set.
- The rows must not be presented as the same operating point. The text at `main.tex:529` calls S=20 "the lowest strict-novel MAE ... at 40.6 ms/query". That claim rests on n=28.

---


---

## Q3. JEPA encoder E and ARD data-leakage check

Reproduction scripts and raw outputs are in `audit/scripts/q3/` (`audit_overlaps.py`, `inspect_ckpts.py`, `count_labels.py`, `RUN.md`, `*.out`, `audit_overlaps.json`).

### Which models are actually used
- **Released weights:** `release_repo/hiflow-mof/checkpoints/{lrf.pt, ard.pt}`. Both match `SHA256SUMS.flagship`.
- **The E and ARD actually used:**
  - `lrf.pt` embeds a frozen `blob["goal2"]` bundle.
  - E is `goal2.enc`: `RecipeEncoder` at `after_break/ablation_30_dual_enc_jepa/staged_models.py:227-270`, a 3-layer token Transformer with d=512 and **6,546,432 parameters** (verified independently).
  - ARD is `goal2.dec`: `Goal2AR` at `staged_models.py:273-320`, with 4 layers, 8 heads, d=512 and 9,395,712 parameters.
  - Flagship generation reads the decoder from the LRF checkpoint (`pragya/run_multisample_denovo.sh:84,114`).
- **⚠ Paper mismatch.** `main.tex:606` (Table A1) describes E as a "Frozen PaiNN geometric recipe encoder (d=512; ≈1.46M params)". No PaiNN encoder is in the Flagship path.
- **⚠ Packaging mismatch.** The released `ard.pt` (stage `goal2`, a 12.58M classification-head encoder) is **not** the autoregressive decoder that LRF uses. `scripts/package_flagship_from_hydra.sh:31-36,61` falls back to `goal2.pt`.

### Splits and data paths
| Item | Location |
|---|---|
| Split construction (seed 0, val 10%, test 10%, geo-order, 50,000 rows) | `after_break/ablation_29_arc_moformer_jepa/build_arc_mofid_table.py:100-102, 233-260`; `pragya/prep.pbs:29-35`; `pragya/env.sh:35` |
| JEPA pairs built from the train CSV (val pairs from the val CSV) | `prep.pbs:40-52`; `build_jepa_pairs.py:31-33, 52-60` |
| E+ARD training (encoder not frozen during goal2 training) | `pragya/goal2.pbs:17-18` → `train_goal2.py:112-146` (tokenizer built from train **+ val** pairs at L117-131; val used for early stopping) |
| LRF training | `pragya/goal1_recipe.pbs:56` → `train_goal1_recipe.py:247, 273-289, 325-328` |
| The 5,000 test queries | `after_break/ablation_29_arc_moformer_jepa/labels/mofid_arc_co2_wc_test.csv` (5,000 rows); Flagship generation reads it via `--queries $ABL30_TEST` (`pragya/ms_generate_gpu.pbs:38`, `env_staged.sh:16`) |

### Checkpoint fingerprint: proof of what E, ARD and LRF were trained on
- The `lrf.pt` recipe tokenizer (431 tokens) is **identical, in order,** to a rebuild from `jepa_pairs_train_co2_wc.csv` + `jepa_pairs_val_co2_wc.csv`. A train-only rebuild has 420 tokens and does not match.
- The test split has 7 tokens absent from train+val. **0** of them are in the checkpoint tokenizer.
- `vocab.y_mean`/`y_std` = 0.870619 / 0.828203 in `lrf.pt`, `lrf.pt/goal2` and `ard.pt`. That equals the train-pairs and train-split statistics. The test mean is 0.875020.
- The metal/linker/topology vocab keys (14 / 2,919 / 254) equal a rebuild from the train pairs with min_count=2.

### Exact overlap counts
| Set | Size |
|---|---|
| Train split | 40,000 structures, 5,210 parents |
| Val split | 5,000 |
| Test (5,000 queries) | 5,000 structures, 2,445 parents, 2,406 recipes, 2,403 canonical |
| JEPA train pairs | 200,000 rows; unique structures = exactly the 40,000-structure train split |
| ID overlap train∩test / train∩val / val∩test | **0 / 0 / 0** |

| (a) E and (b) ARD (identical training set) vs. the 5,000 test queries | Overlap |
|---|---|
| Structure ID | **0 / 5,000** |
| Parent framework (name without `.sym.N`) | 2,137 / 2,445 (87.4%) |
| Exact recipe | 2,144 / 2,406 |
| Canonical recipe | 2,146 / 2,403 (89.3%) |
| Test **rows** whose canonical recipe is in train | **4,741 / 5,000 (94.8%)** |
| Val pairs (used for tokenizer and early stopping) vs. test | 0 IDs; 1,707 canonical recipes |

| (c) E/ARD vs. ARC-MOF outside the labelled split | Value |
|---|---|
| ARC zip CIFs / parseable to a recipe | 279,118 / **203,024** |
| Parseable structures outside the 40k train split | 163,024 (likely the paper's "~160k") |
| Parseable structures outside all 50k labelled rows | 153,024 |
| Structure-ID overlap with the E/ARD train (and val) pairs | **0** (and 0) |
| Distinct canonical recipes among the 153,024 / of which also in train | 10,193 / 3,019 |
| Of the 153,024 structures, how many have a train recipe | 145,504 |

**The "unlabelled" structures are not label-free.** `overall_process.csv` contains a CO2 working-capacity label for 279,005 structures. They were only excluded from the 50k subset.

### Verdicts
- **(a) E vs. test: no structure or label leak.** However, the split is random by structure, not grouped by recipe or parent. As a result, 94.8% of test query rows have a recipe present in training. This explains the 93.3% train-recipe memorization rate in Q4 and the very low "de novo" rate of Single-Draw. It is a split-design issue that should be disclosed.
- **(b) ARD vs. test: no leak**, with the same caveat. Val (disjoint from test) was used for the tokenizer and early stopping.
- **(c) E/ARD vs. unlabelled ARC-MOF: no leak.** No such structure was used in training. Note: 10 of the "zero-shot ARC recovery" recipes are val-only recipes (`strict_in_val_not_train: 10`, `ms3all_n64_final_results/full_arc_novelty.md`), and val was used for model selection.
- **Could not verify:** cluster-side training logs, epochs and checkpoints (`hydra/singlerun/ablation_30_co2_wc_staged/`, absent locally). The tokenizer, vocab and y-statistics fingerprint above is the evidence that the released weights were trained on the local pair files.

---

## Q4. Full 320,000-draw funnel (Flagship N=64, 5,000 queries)

**Raw per-draw outputs are not in this workspace.**
- The merged candidates CSV (`after_break/ablation_30_dual_enc_jepa/results/pred_cfm_noise_co2_wc_ms3all_n64_candidates.csv`), its 16 shards (`...ms3all_n64.shard{0..15}of16.csv`) and the bridge directory `assemble_bridge_co2_wc_ms3all_n64/` are referenced in `ms3all_n64_final_results/pred_cfm_noise_co2_wc_ms3all_n64_gen_stats.json`.
- All of them sit at cluster paths (`/home/chemical/phd/chz258281/~scratch/...`) and **do not exist locally** (`find` for `*candidates*.csv`, `e2e_eval.csv`, `full_arc_novelty_recipes.csv` returns only smoke and older bridges).
- The counts below are therefore reconstructed from saved summaries. They are exact where the summary stores a mean over 5,000 queries, because mean × 5000 is an integer.

| Stage | Count | Source / derivation |
|---|---|---|
| Total draws | **320,000** | `n_queries 5000 × n_samples 64` (gen_stats) |
| Token-valid draws | **319,746** (99.920625%) | `mean_valid_sample_frac 0.99920625 × 320000` |
| Unique (query, recipe) candidates | **299,780** | `mean_unique_cands 59.956 × 5000` (within-query dedup) |
| Non-training candidates (novel vs 40k train) | **20,039** | `mean_novel_cands 4.0078 × 5000` |
| **Train memorization rate** | **279,741 / 299,780 = 93.32%** of unique per-query candidates are exact ARC-train recipes | derived. The **draw-level** rate (with within-query duplicates) cannot be computed without the raw CSV |
| Strict-novel candidates (linker-order-insensitive vs train) | 17,512 | `mean_novel_strict_cands 3.5024 × 5000` |
| Queries with ≥1 novel candidate | 4,824 (96.48%) | `frac_queries_ge1_novel_recipe 0.9648` |
| **Distinct novel candidate recipes checked** | **5,034** | `denovo_run_summary.md` "precheck: recipes checked / passed 5034 / 2278" |
| **Buildable after pre-check** | **2,278** (45.3%) | same. Rejections: linker_no_consensus 705, code_unused 672, rmsd 482, no_metal_frag 378, linker_ambiguous 272, cn_mismatch_node 154, cn_mismatch_metal 77, topo_missing 16 (sum 2,756) |
| Recipes actually sent to the builder | **2,207** | `denovo_failures.n_attempted`. The other 71 buildable recipes were never attempted (`max_attempts 12 / max_per_query 4`) |
| **Built (assembled)** | **2,161** (2161/2207 = **97.9%**) | `n_failed 46 = clash 29 + rmsd 17` |
| Figure 3 bar "Assembled 2,230 (97.9%)" | **not an observed count** | 2,230 ≈ 2,278 × 0.979 = 2,230.2. Hard-coded at `make_icml_figures.py:44` and `regen_publication_figures.py:142`. The correct figure is **2,161 of 2,207 attempted** |
| Query rows answered de novo | 4,331 / 5,000 (86.62%) | `pormake_denovo_rate 0.8662`. Template copy 11.68% (584), no CIF 85 |
| Distinct recipes behind de novo rows | 1,200 raw (order-sensitive) / **1,167 canonical** | `full_arc_novelty.md` |
| Novel vs full ARC, exact string | 881 recipes (2,279 rows) | `full_arc_novelty.md` |
| **Strict novel vs full ARC (203,024 parsed zip names + labelled CSVs)** | **524 canonical recipes, 1,682 query rows (33.64%)** | `full_arc_novelty.md`, `strict_novel_control.json` |
| Decomposition of 1,167 | 524 strict novel + 377 train linker-order permutations + 266 in full ARC but not train (10 val, 16 test, 242 unlabelled zip, minus overlap) | `full_arc_novelty.md` "Overlap breakdown" |

**524 vs 537 (Table 4).**
- 537 is computed in `run_icml_baselines.py:962` as `st["pred_mofid"].nunique()`. That is the number of distinct **raw, order-sensitive** `pred_mofid` strings among the 1,682 strict-novel rows.
- 524 counts **canonical** recipes, with the linker set sorted (`recipe_canonical`, `in_full_arc_strict==False`).
- So **537 − 524 = 13** strict-novel recipes appear under two linker orderings (e.g. `o1|o15` vs `o15|o1`). Overall there are 1,200 raw vs 1,167 canonical (33 duplicates).
- The Table 4 caption's explanation ("under the shared external-benchmark cache filter", `main.tex:354`) is **wrong**: no cache filter is involved in `hiflow_from_bridge` (lines 916-976). The row set (1,682) and the MAE/r are identical to Table 3's strict panel.
- **Recommendation:** report 524 in Table 4 and drop the dagger note.
- Re-verifying 537 numerically needs the cluster-side `e2e_eval.csv`. The inference above comes from the code path.

**Note on dependence.** The 1,682 strict-novel rows contain only 524 distinct recipes, so many queries share one CIF and its OOF prediction. Row-level bootstrap CIs (`strict_novel_control.json` A: MAE 0.658 [0.623, 0.695], r 0.525 [0.488, 0.562]) treat the rows as independent and are therefore optimistic.

---

## Q5. Table 8 columns and Table 5 CIs

**Table 8 has no column swap.** The JSON is `after_break/paper_artifacts/icml_baselines/ablation_hardflow_ab32.json`, lines 51-59:
```
"arm": "hardflow_tstart_0.85", "valid_0.6A_pct": 100.0, "valid_0.85A_pct": 92.0, "min_dist_p05": 0.8493
```
- `main.tex:522` reads `HardFlow (t_start=0.85) & 100\% & 92.0\% & 0.849`, under the header `≥0.60 Å | ≥0.85 Å` (line 517). The columns are **correct as compiled**. The same row in `/tmp/icml_backup_orig/main.tex:466` is identical.
- The only discrepancy is in the older `springer-nature_ab7_final/sn-article.tex:282` (`100% & 93.0% & 0.850`). That one is **stale** relative to the JSON.
- The other rows match the JSON exactly: nominal 95.6/86.2/0.736, late 100/86.2/0.804, t0.70 100/92.8/0.849, t0.50 100/93.2/0.849.
- The Table 8 checkpoint is `hydra/singlerun/ablation_32_abl_no_strain_prior/seq_phys_cfm.pt` (JSON line 2). This is the checkpoint the paper calls **SHCF (Ours)**. `run_uma_scaled_panel.py:10,90` maps "SHCF (Ours)" to `ab32_abl_no_strain_prior`, and `release_repo/hiflow-mof/scripts/package_flagship_from_hydra.sh:24-40` packages it as `shcf.pt`. In other words, "Ours" is the *no-strain-prior ablation* variant. Disclose this in the paper as model selection.

**Table 5: exact values from `after_break/paper_artifacts/icml_baselines/uma_scaled_60_summary.json`.**

| Arm | F0 median | F0 95% CI (bootstrap, 2000, seed 0) | dE/atom median [CI] | FIRE steps median | Bond ret. median | Conv. % | Wins / p (Wilcoxon) | Paired median ΔF0 vs PORMake |
|---|---|---|---|---|---|---|---|---|
| As-Assembled | 12.337852 | [6.726828, 18.171236] | −0.129069 [−0.193762, −0.088366] | 105.5 | 1.000 | 96.667 | — | — |
| Uncoupled | 29.553590 | [24.502939, 32.180810] | −0.466183 [−0.565790, −0.344176] | 162.0 | 0.977314 | 80.000 | 5/60, 9.506e−10 | +8.1645 |
| SHCF | 10.295872 | [5.158304, 18.171242] | −0.097705 [−0.153727, −0.066398] | 117.5 | 0.997758 | 93.333 | 37/60, 0.006581 | **−0.3126** |
| SHCF+HardFlow | 10.295875 | [5.158298, 18.204176] | −0.097707 [−0.153635, −0.066399] | 123.0 | 0.997758 | 96.667 | 36/60, 0.005623 | −0.3126 |

The LaTeX Table 5 (`main.tex:408-411`) matches the JSON at 2 decimals. Findings an auditor should raise:
- **(a) Unpaired vs paired effect.** The headline "12.34 → 10.30 eV/Å" (abstract, `main.tex:92`) is a difference of **unpaired medians** (Δ≈2.04). The paired median ΔF0 is only **−0.31 eV/Å**, and the median CIs overlap almost completely.
- **(b) Convergence.** "SHCF+HardFlow lifts FIRE convergence 93.3% → 96.7%" only restores the **As-Assembled baseline level (96.7%)**. SHCF alone converges less often than PORMake (93.3% vs 96.7%) and takes more FIRE steps (117.5 vs 105.5).
- **(c) Panel selection.** The n=60 panel was chosen as a seeded random permutation (seed 0) of distinct strict-novel recipes that have all three CIFs (`run_uma_scaled_panel.py:74-136`). It was pre-specified, not outcome-selected.

---

## Q6. SHCF equations, architecture, HardFlow and the `n=19` slice

Reproduction helpers are in `audit/scripts/q6/` (`ck.py` dumps the checkpoint config; `eq.py` checks equivariance and the projection fixed point; `stub/ase` is a minimal ASE shim).

### Which checkpoint "SHCF (Ours)" is
"SHCF (Ours)" is the run tagged `ablation_32_abl_no_strain_prior`. It is referenced from:
- `paper_artifacts/run_uma_scaled_panel.py:10,90,437`
- `paper_artifacts/run_ablation_hardflow_ab32.pbs:22`
- `paper_artifacts/gather_paper_artifacts.py:423`
- `tables/table3_uma_3way.md:23`

`release_repo/hiflow-mof/checkpoints/shcf.pt` is that run (`package_flagship_from_hydra.sh:24-40`).

Training command: `after_break/ablation_32_seq_phys_chunk_cfm/pragya/ab32_ablation_stage.pbs:34-50`:
```
no_strain_prior) EXTRA=(--shift-sigma 0 --max-rot-deg 0 --p-clean-internal 0 --sigma-local-max 0.12 --center-cfm) ;;
```

Embedded `cfg` in `shcf.pt` (re-verified for this report):
- `center_cfm=True, rep_heavy_only=False, w_bond=20.0, w_rep=5.0, rep_d0=1.2, phys_t_power=2.0`
- `sigma_local_max=0.12, shift_sigma=0.0, max_rot_deg=0.0`
- `hidden 128, layers 4, time_dim 64, n_rbf 24, r_cut 4.5, r_halo 3.5, max_halo 96`
- `ema 0.999, best_epoch 139`

Parameter count: **565,505**, which matches the paper's ≈0.57M.

### (a) ChunkFlowNet (`after_break/ablation_32_seq_phys_chunk_cfm/seq_net.py`)
- **Node input** (`:113-124`): \(g=\mathrm{MLP}_t(\gamma(t))+E_{\text{kind}}+c(y^\*)\) (or a null embedding for CFG), and \(h_i^0=E_Z(z_i)+E_{\text{halo}}(\text{is\_halo}_i)+g\).
- **Time embedding** (`:33-37`): 64-d sinusoidal with frequencies scaled ×100. It enters additively in \(h^0\) and in every layer through \(W_c g\).
- **Edges** (`:87-96`): hard cutoff \(d<4.5\) Å with no smooth envelope. At least one endpoint must be active; halo–halo pairs are dropped. Distances are plain Euclidean on halo-augmented coordinates.
- **RBF** (`:78-79,127`): 24 Gaussians with \(\mu_k\) on linspace(0.6, 4.5) and \(\beta=1/(2\Delta^2)\), \(\Delta=3.9/23\).
- **Message passing** (`EdgeLayer`, `:44-53`), 4 layers:
  - message: \(m_{ij}=\phi_e([h_i,h_j,e_{ij}])\)
  - aggregate: \(a_i=\frac{1}{\deg_i}\sum_j m_{ij}\)
  - update: \(h_i\leftarrow \mathrm{LN}(h_i+\phi_h([h_i,a_i]))+W_c g\)
- **Equivariant readout** (`:132-137`):
  \[v_i=\mathbb 1[i\text{ active}]\,\frac{1}{\sqrt{\deg_i}}\sum_{j}\psi([h_i,h_j,e_{ij}])\,\frac{x_j-x_i}{\lVert x_j-x_i\rVert}\]
  - The last layer of \(\psi\) is zero-initialised (`:80-81`).
  - Halo velocity is masked to exactly 0.
  - Equivariance error under a random O(3) transform plus translation: 3.9e−7 (`eq.py`).
- **Periodicity** comes only from explicit halo images: `halo.build_halos`, `halo.py:84-113`, via ASE `neighbor_list` with `r_halo=3.5`, truncated to the 96 nearest atoms (`:109`).
- **Sequential coupling:**
  - The metal stage runs first and its coordinates are written back; linker halos are then rebuilt (`refine_sequential.py:109-158`).
  - Chunks within one stage are flowed **simultaneously**.
  - Single-atom metals, chunks with more than 40 atoms, and guests are never flowed; their atoms are only ever halo (`halo.py:56-65`).

### (b) Losses, schedule and weights (`seq_flow.py`, `physics.py`)
- **Interpolant** (`seq_flow.py:121-131`): \(t\sim U(0,1)\), \(x_t=(1-t)x_0+t x_1\) on active atoms. The halo is held at clean \(x_1\), and the network input adds N(0, 0.04²) halo noise. Target \(v^\*=x_1-x_0\).
- **Prior** for the flagship config (`make_x0`, `:78-96`): \(x_0=x_1+\varepsilon\), with \(\varepsilon\sim N(0,s^2)\), \(s\sim U(0,0.12)\) Å per chunk, \(\varepsilon\) re-centred. **No rotation and no shift.**
- **CFM term** (`:62-67`), with `center_cfm=True` (**centred**):
  \[L_{\text{CFM}}=\tfrac{1}{N_{\text{act}}}\textstyle\sum_i\lVert(v_i-\bar v)-(v^\*_i-\bar v^\*)\rVert^2\]
- **Endpoint estimate** (`:138-144`): \(\hat x=x_t+(1-t)v\).
- **Reference graph** (`physics.py:24-37`): pairs are active–active and active–halo. A pair is bonded if \(d^{(1)}_{ij}\le 1.15(r^{\text{cov}}_i+r^{\text{cov}}_j)\) on the clean \(x_1\); all other eligible pairs are non-bonded.
- **Loss forms** (`physics.py:79-87`; sums over ordered pairs):
  \[L_{\text{bond}}=\frac{\sum_b t_b^{2}\sum_{(i,j)\in\text{bond}}(\hat d_{ij}-d^{(1)}_{ij})^2}{\#\text{bond pairs}},\quad L_{\text{rep}}=\frac{\sum_b t_b^{2}\sum_{(i,j)\in\text{nonbond}}\mathrm{relu}(1.2-\hat d_{ij})^2}{\#\text{active atoms}}\]
- **Schedule:** the weight is \(t^2\) on the interpolant's \(t\), per graph, with no normalisation (`phys_t_power=2.0`, `train_seq_phys_cfm.py:177`).
- **Total loss:** \(L=L_{\text{CFM}}+20\,L_{\text{bond}}+5\,L_{\text{rep}}\). w_b=20 and w_r=5 are CLI defaults (`train_seq_phys_cfm.py:169-171`), not overridden by the PBS.
- **Inference:** deterministic Euler, 50 steps, \(t_s=s/50\) (the velocity is never evaluated at t=1), cfg 1, noise 0 (`seq_flow.py:186-200`).

| Arm | w_b | w_r | rep d₀ | Source |
|---|---|---|---|---|
| SHCF (Ours) = `no_strain_prior` | 20 | 5 | 1.2 Å, all pairs incl. H | ckpt cfg |
| Base 0.15 Å / 5° | 20 | 5 | 1.2 | `ab32_stage.pbs:61-66` |
| v2 Rigid-Noise 0.20 Å / 10° | 80 | 20 | 1.45 heavy / 1.10 H | `ab32_v2_stage.pbs:58-63` |
| w/o Physics | 0 | 0 | — | `ab32_ablation_stage.pbs:49` |

### (c) HardFlow (`after_break/paper_artifacts/ablation_hardflow_ab32.py`)
- **Euler loop** (`:146-181`):
  - predictor: \(\bar x=x+\Delta t\,v(x,t_i)\)
  - HardFlow is active when \(t_{i+1}\ge t_{\text{start}}\) and is forced on the last step.
  - endpoint: \(\bar x_N=\bar x+(1-t_{i+1})\,v(\bar x,t_{i+1})\); backward point: \(\bar w=\bar x-t_{i+1}v(\bar x,t_{i+1})\)
  - If \(\min d(\bar x_N)<d_{\min}\) over active ∪ halo, then \(x^\*_N=\Pi(\bar x_N)\); otherwise \(x^\*_N=\bar x_N\).
  - update: \(x_{i+1}=t_{i+1}x^\*_N+(1-t_{i+1})\bar w\). This reduces to \(\bar x\) when no projection is applied, which is why the median RMSD is about 1e-7.
  - Each hard step costs 2 network evaluations. With t_start=0.50, 26 of the 50 steps are hard.
- **Projection Π** (`:76-123`): a **fixed 20 inner iterations**. Each one has two parts:
  - **Push:** for each violating pair, each active endpoint moves \(\tfrac12(d_{\min}-d)\) along the pair direction. Halo atoms stay fixed; pushes are summed (Jacobi-style).
  - **Proximal pull:** \(y\leftarrow0.75y+0.25\bar x_N\).
- **Stopping criterion: none** beyond the 20 iterations, and no convergence test.
- **Fixed point:** a single call stalls at \(0.75d_{\min}+0.25d_0\) for an active–active pair. Measured from \(d_0=0.5\) Å: **0.7625 Å** active–active and **0.710 Å** active–halo (`eq.py`). Validity at 0.85 Å is reached only by repeating the projection across steps.
- **Parameters:** \(d_{\min}=0.85\), 50 steps, \(t_{\text{start}}\in\{0.5,0.7,0.85\}\) (`run_ablation_hardflow_ab32.pbs:42-51`), n=500 via `HARDFLOW_N_STRUCT` (the PBS default is 200). The n=60 panel uses t_start=0.50 (`run_uma_scaled_panel.py:472-483`).
- **Metric vs. operator:** the validity metric is periodic (ASE `neighbor_list` with a 3 Å cutoff, `metrics.py:7-13`). The projection only sees the truncated local halo.

### (d) The `n=19` "higher-strain" slice
- **No strain-based or F₀-based selection exists in the code.** Searches for `n19`, `higher strain`, `strain slice` and F₀ thresholds return nothing.
- **The actual rule:**
  1. `ab32_ablation_stage.pbs:58-64` and `run_ab32_ablations.sh:8,39` set `--n-structures 20`.
  2. `uma_compare_stages.py:90` takes `U.collect(bridge, dedup, seed=0)[:20]`.
  3. `collect` (`ablation_30_dual_enc_jepa/uma_relax_mofs.py:59-88`) keeps bridge queries with a successful Ab31 refine, sorts them by (recipe, query_id), dedups by recipe, and applies `default_rng(0).permutation`.
  4. Rows are kept only if the UMA status is `converged` or `max_steps` (`uma_compare_stages.py:181`; `gather_paper_artifacts.py:469`). **1 of 20 is dropped, leaving 19.**
- "Higher-strain" is a **post-hoc description**: the median PORMake F₀ is 18.0 on this slice vs. 12.34 on the n=60 panel.
- **No ID list is stored locally.** The bridge subfolders `uma_relax_ab32*` and `ab32_abl_*` exist only on the cluster.
- **Model selection on the reported slice.** The "Ours" arm was launched as the ablation "w/o Strain Prior" (`merge_ab32_ablation_table.py:13`, `run_ab32_ablations.sh:41`). It was relabelled "SHCF (Ours)" (`gather_paper_artifacts.py:423`) after it scored best (16/19) on these same structures.

### Code ↔ paper discrepancies
1. **Critical.** The paper says the CFM loss is "uncentered" (`main.tex:238,244`; Table A1 `:613`). The flagship checkpoint uses a **centred** CFM, so the predicted rigid translation gets no supervision from CFM.
2. The paper says "heavy-atom repulsion". The flagship uses `rep_heavy_only=False`, so the 1.2 Å threshold applies to all pairs including H. Heavy-only repulsion exists only in v2.
3. **Table 6 is not a leave-one-out of "Ours".** The w/o-halo, w/o-sequential and w/o-physics arms are built on the *base* recipe (shift 0.15 Å, 5° rotation, p_clean 0.25, σ 0.08, uncentred). Each comparison changes 2–3 factors at once.
4. **The noise-scale ablation is confounded.** The 0.20 Å / 10° v2 arm also differs in width and depth (192 hidden, 6 layers, 1.77M parameters), loss weights (80/20), d₀, p_clean and solver (Heun). The 0.15 Å / 5° base was trained for 20 epochs without EMA.
5. **Model selected on the reported n=19 slice;** "higher-strain" is a post-hoc label.
6. **HardFlow does not project "until d ≥ d_min".** It runs a fixed 20 push/pull iterations, and a single call stalls at 0.71–0.76 Å. "Late projection stuck at 86.2%" (`main.tex:508`) follows directly from this operator.
7. **The projection is local, not fully periodic.** It sees only a truncated halo. Chunks flowed in parallel within the same stage do not see each other's updates.
8. **The velocity field is discontinuous** at the hard 4.5 Å cutoff (no smooth envelope).
9. **The release training path cannot reproduce `shcf.pt`.**
   - `release_repo/hiflow-mof/configs/stage3_shcf.yaml:14-17` lists bond/repulsion weights 1.0/1.0 and batch 8.
   - `scripts/train_shcf.py:32-40` does not forward those weights.
   - It also passes a non-existent `--cache` flag; the trainer requires `--train` (`train_seq_phys_cfm.py:141`).
10. **Consistent with the paper:** \(t^2\) weighting, hidden 128 / 4 layers / RBF 24 / r_cut 4.5 / 0.57M parameters, 3.5 Å halo, 50 Euler steps, EMA, cosine schedule, patience 12, 150 epochs.

---

## Q7. Existing artifacts and baselines inventory

Workspace totals: 386 `.json`, 193 `.csv`, 4 `.parquet` (all in `tabfm/results`, unrelated), 13,549 `.cif`, 540 `.log`, 8 `.jsonl`. There are **no** `.traj`, `.npz`, `.xyz`, `.extxyz` or `.h5` files, and no PBS `.o`/`.e` job outputs.

### Per-query OOF predictions
| Artifact | Rows | Content |
|---|---|---|
| **Flagship ms3all_n64 per-query (`assemble_bridge_co2_wc_ms3all_n64/e2e_eval.csv`, `assembly_log.csv`, `full_arc_novelty_recipes.csv`)** | — | **Absent locally (cluster only)**; `after_break/ablation_30_dual_enc_jepa/results/` is empty |
| `ms3all_n64_final_results/*.json/.md` (10 files) | aggregates | Flagship summaries only |
| `pragya_pull/co2_wc_fix/results/assemble_bridge_co2_wc{,_final,_final_v2}/e2e_eval.csv` | 5,000 each | `query_id, y_star, pred_mofid, recipe_novel, pormake_denovo, surrogate_fold, pre_y_hat, ref_y_hat, ref_y_hat_ens, ...` (earlier pipelines; `_final_v2` is the Table 2 Single-Draw row) |
| `.../assembly_log.csv`, `eval_rows.csv`, `ab31_refine/results.{csv,json}`, `ab31_queries*.csv` | about 5,000 each | assembly and refinement rows |
| `pragya_pull/co2_wc_fix/results/pred_*_co2_wc.csv` (5 generators) | 5,000 each | recipe predictions only (no ŷ) |
| `pragya_pull/co2_wc_fix/surrogate/arc_co2_wc_surrogate.json` | aggregates | 5-fold OOF MAE 0.1441, r 0.962; **no per-sample OOF vector** |
| `after_break/paper_artifacts/icml_baselines/run_5k/{cond_ar,cond_cvae,knn_mutate,reticular_ga}_query_results.csv` (and `run_1k/`) | 5,000 each | `query_id, y_star, selected_recipe, y_hat (folds 3+4), valid_recipe, build_ok, denovo, strict_novel, arc_recovery, sec`; no HiFlow per-query rows; Random Buildable and Training Mean are aggregate only |
| `icml_baselines/shared_cache/recipe_cache.jsonl` | 150,596 | per-recipe `build_ok, precheck_ok, cif_path, oof_select_012, oof_eval_34, strict_novel, arc_recovery, error`; 12,267 built with OOF |

### FIRE relaxation logs
- **Per-step energies and forces were never saved.** Every relaxation call uses `FIRE(filt, logfile=None)` with no trajectory writer:
  - `run_uma_scaled_panel.py:254`
  - `ablation_30_dual_enc_jepa/uma_relax_mofs.py:134`
  - `scripts/relax_eval_gen.py:134`
- The per-structure schema stores only initial and final values: `e_initial/final, dE, max_force_initial/final, steps, status, bond_retention, sec, ...`.
- **n=60:** only `icml_baselines/uma_scaled_60_summary.json` is present. The raw `uma_scaled_60/{shard_*.jsonl, results.jsonl, hardflow_cifs/}` and the shard logs are absent.
- **n=19:** only `paper_artifacts/tables/table3_uma_3way.{csv,md,tex}` (and release copies) are present. The raw `<bridge>/uma_relax*/results.jsonl` and relaxed CIFs are absent.
- Smoke-test UMA rows exist in `ablation_34_crystalflow_joint/results/{cf_smoke_eval,eval_smoke_lj}/uma_rows.jsonl`.

### Baseline outputs
- **`icml_baselines/`:**
  - `run_5k/`, `run_1k/`, `run_smoke/` (smoke also has `candidates/*.csv`).
  - `shared_cache/_shared_builds/cifs/`: **13,180** de novo PORMake CIFs, 351 MB.
  - `_shared_builds/pormake_denovo/{denovo_results.jsonl (7,931), jobs.jsonl, precheck_{jobs,results}.jsonl (61,452), *_summary.json, bb_frag_cache.pkl}`.
  - `ablation_hardflow_ab32.json`, `ablation_nfe_sweep_stage1.json`, `eval_pore_realism.json` (1,033 rows, keys only), `goal2ar_mem_ablation_diag.json`, `figures/`.
- **`baselines/` (7.5 GB) covers crystal benchmarks only:** Perov-5, MP-20, Carbon-24 and MPTS-52.
  - `cdvae_paper_reproduction/results/eval_metrics_*.json`
  - `crystalflow/hydra/singlerun/{CSP-mp20, CSP-mpts52, DNG-mp20}/` (checkpoints, run logs, `fit-time_report*.txt`)
  - `updated_Cdvae/`, `cdvae/`
- **No MOF or CO2 outputs from CDVAE, CrystalFlow or DiffCSP exist.**

### Wall-clock timing
| Source | Content |
|---|---|
| `ablation_nfe_sweep_stage1.json` and its log | ms/query 20.8, 18.1, 21.9, 28.1, 40.6, 77.8 for S=1, 2, 5, 10, 20, 50 |
| `ablation_hardflow_ab32.json` | sec/structure 0.445 (nominal) to 0.886 (t_start=0.5) |
| `run_5k/*_query_results.csv` (`sec`) and `baselines_table.csv` | baselines about 1e-4 s/query (cache lookup only); **HiFlow `sec_per_query` = NaN** |
| `paper_artifacts/logs/icml_baselines_5k.log` | generation 1053.6 s (16 workers); PORMake precheck 318.4 s |
| `pormake_denovo/denovo_results.jsonl` | per-recipe build time |
| `baselines/crystalflow/.../fit-time_report*.txt` | training time |
| `*.pbs` | requested walltime only |

**Flagship N=64 per-query latency is not recorded anywhere locally.**

### CIF collections
| Folder | CIFs |
|---|---|
| `icml_baselines/shared_cache/_shared_builds/cifs` | 13,180 |
| `paper_artifacts/showcase_cifs` | 38 |
| `release_repo/hiflow-mof/results/showcase_cifs` | 16 |
| `ablation_34_crystalflow_joint/results/pilot/{un,vm,vmfrz}` | 30 each (plus smoke runs) |
| `ablation_30_dual_enc_jepa/clouds/smoke_staged/...` | 24 |
| `baselines/updated_Cdvae/outputs/recon_viz`; `outputs/{spotcheck,recon_compare}/perov5` | 84; 90 |

**Missing CIFs:** the Flagship `pormake_cifs/` and refined CIFs, `uma_scaled_60/hardflow_cifs/`, the relaxed CIFs from both UMA panels, and the pore-audit structures.

### What must be pulled from the cluster to close the gaps
1. `after_break/ablation_30_dual_enc_jepa/results/assemble_bridge_co2_wc_ms3all_n64/`: `e2e_eval.csv`, `assembly_log.csv`, `full_arc_novelty_recipes.csv`, `ab31_refine/`, `ab32_abl_*`, `uma_relax_ab32*`.
2. `.../results/pred_cfm_noise_co2_wc_ms3all_n64_candidates.csv` and the 16 shards. These hold the raw 320k draws needed for an exact draw-level memorization rate.
3. `after_break/paper_artifacts/icml_baselines/uma_scaled_60/` (shard JSONLs and HardFlow CIFs).
4. `hydra/singlerun/ablation_30_co2_wc_staged/` training logs and checkpoints.
5. New runs that save per-step FIRE logs. These never existed, so they require re-running.
