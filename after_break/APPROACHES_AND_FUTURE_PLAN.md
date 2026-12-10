# Approaches Tried, How They Failed, and Future Plan

**Established baseline method:** **Ablation 7 (`RetFlow`)** — energy-conditioned retrieval-anchored rectified flow with a frozen UMA-S encoder for the Stage-2 prior (`val_loss = 1.739` at ep 31) and a last-2-blocks fine-tuned UMA-S velocity decoder + REPA for Stage-3 (`val_loss = 0.6429` at ep 521). On Open DAC $N \le 150$ (1,000 all-candidate draws across the first 200 test queries $\times$ 5 neighbours, `19` seen-parent / `181` unseen-parent queries, no true-CIF selection), `RetFlow` achieves `struct_valid = 1.000`, `comp_valid = 0.367`, `valid = 0.367`, $W_1\text{ density} = 0.514$, $W_1\text{ elements} = 0.319$, $\text{cov\_recall} = 0.922$, $\text{cov\_precision} = 1.000$—matching the retrieval-only baseline (`1.000 / 0.367 / 0.367`, $W_1\text{ dens.} = 0.494$, $W_1\text{ elem.} = 0.319$, `0.923 / 1.000`) and real test crystal SMACT ceiling (`0.350` comp valid, `1.000` struct valid on 1,000 real test crystals), vs. CDVAE (`0.854 / 0.124 / 0.115`) and CrystalFlow DNG (`0.883 / 0.264 / 0.238`). On UMA energy fidelity, `RetFlow` achieves unrelaxed single-point MAE `10.20 eV` over all 1,000 candidates (`5.87 eV` best-of-5, `0.0556 eV/atom`) and relaxed UMA MAE `1.166 eV` (`0.012 eV/atom`, median signed residual `+0.676 eV`, $r = 1.0000$) over 1,000 relaxed crystals.

---

## 1. Recent Approaches Tried and Why They Failed (Negative Results)

### A. Coarse-Grained SBU GNN Neighbour Embedding (`ablation_21_cg_gnn`: `cg_painn`, `cg_scalar`)
- **Idea:** Decompose MOFs into metal clusters, organic linkers, and guest SBUs (`sbu.py`), and train PaiNN (`cg_painn`) and scalar-control (`cg_scalar`) GNNs with supervised contrastive + property heads to see if CG embeddings separate energy-matched neighbours from the true target and predict adsorption beyond composition.
- **How it failed (test split, `cg_report.json` / `train.log`):**
  - **Failed retrieval gate:** Centred pool-spread ratio was `0.72` (worse than `0.69` for `uma_meanpool` and `0.67` for `composition`; lower is better). Same-parent nearest-pool hit was `0.800` (merely tied with `uma_meanpool` `0.800` and `composition` `0.800`). Top-1 nearest train-frame hit was `0.161–0.165`, clearly worse than `uma_meanpool` (`0.320`) and `composition` (`0.211`).
  - **Failed property gate:** CG alone predicted CO$_2$/H$_2$O adsorption energies worse than the mean (negative unseen-parent $R^2$: `-0.19` to `-0.29` on `eads_co2_min`), and `composition+cg` performed worse than `composition` and `composition+uma_meanpool` (`eads_co2_min` unseen-parent $R^2$: `-0.14` to `-0.30` for `composition+cg` vs. `-0.01` for `composition` and `+0.02` for `composition+uma_meanpool`). Validation head $R^2$ plateaued at `0.07–0.10` by epoch 40 while training property loss fell `0.89 -> 0.04` (memorisation).
  - **Only minor positive:** `composition+cg` gave a small bump on GCMC CO$_2$ uptake ridge $R^2$ (`0.40–0.43` vs. `0.31` composition, `0.38` `composition+uma_meanpool`), matching the small geometric bump in Ablation 22 without helping retrieval.

### B. Block-Level Total-Energy Analysis & Block-Edit Feasibility (`ablation_23_block_energy`)
- **Idea:** Test whether energy-matched neighbour mismatch is driven by one building block (metal cluster vs. organic linker vs. topology) and whether replacing a few blocks turns the retrieved neighbour into the true framework.
- **How it failed (`block_energy.json`, `block_edit.json`, `property_blocks.json`):**
  - **Total energy is nearly purely compositional:** Composition alone explains `99.88%` of training total energy ($R^2 = 0.9988$); a block-additive energy residual model still leaves `6.11–6.40 eV` RMSE (`3.12–3.30 eV` MAE) on unseen parents (vs. `8.58 eV` composition-only).
  - **Energy-matched neighbours are structurally unrelated:** Over 10,306 unseen-parent retrieval pairs (`median |\Delta E| = 0.030 eV`), the retrieved neighbour differs from the target in `66.0%` of metal clusters, `71.9%` of linkers, `79.5%` of topologies, and `64.0%` of atom counts (`86.7%` metal, `94.7%` linker, `97.9%` topology, `85.0%` $N$ on the 6,999 structure-novel pairs).
  - **Block editing is infeasible:** Across 3,000 queries (median `8.0` blocks/MOF), converting the top-1 energy-matched neighbour to the target requires a median of `8.0` block replacements (`100%` of blocks; mean `9.61`, or median `14.0` add/remove operations). Only `25.4%` (`28.6%` best-of-5) of pairs are within $\le 1$ block replacement—the $\sim 26\%$ near-copy fraction where retrieval already hits a close structural relative.
  - **Property blocks insight (`property_blocks.json`):** Unlike total energy, GCMC CO$_2$ uptake has unique unseen-parent signal in metal (`\Delta R^2 = 0.083` GBM) and linker (`0.046`), and H$_2$O uptake depends uniquely on topology (`\Delta R^2 = 0.174` GBM).

### C. Multiple MOF Representations with MPNNs (`ablation_24_representations`: `atom`, `block`, `hier`, `net`, `bag_atom`, `bag_block`)
- **Idea:** Benchmark six representations to find the best trainable encoder for residual energy and $\Delta N = N_{\text{query}} - N_{\text{neighbour}}$ prediction.
- **How it failed (`summary.txt`, `runs_seeds/`):**
  - **Earlier `hier` win was single-seed noise:** On a single seed, `hier` (`5.86 eV` RMSE) appeared to beat `atom` (`6.21 eV`), `block` (`7.08 eV`), `bag_block` (`6.73 eV`), `bag_atom` (`8.65 eV`), and `net` (`8.85 eV`). Over 3 seeds (`runs_seeds/`), `atom` achieved **`5.23 ± 0.30 eV` RMSE** (`MAE 2.35 eV`; `5.63, 5.15, 4.90`) vs. `hier` **`5.98 ± 0.97 eV` RMSE** (`MAE 3.25 eV`; `5.21, 7.35, 5.39`), confirming the atom graph is both better and far more stable.
  - **$\Delta N$ is not predictable from the neighbour in any representation:** Over 5,318 pairs ($\text{std}(\Delta N) = 7.13$), zero prediction gave `MAE 4.52 / RMSE 7.14` and a scalar-only MLP gave `MAE 4.38 / RMSE 5.77`, while every graph MPNN performed worse (`mlp+atom`: `4.65 / 6.21`, `mlp+hier`: `4.53 / 6.10`, `mlp+block`: `4.69 / 6.28`, `mlp+net`: `4.49 / 5.93`).

### D. Frozen-Encoder JEPA Premise Test (`ablation_24_representations/jepa_premise.py`, `runs_seeds/jepa_*`)
- **Idea:** Train a JEPA predictor to map `(z_neighbour, E_query, E_neighbour)` to the true framework embedding `z_query` on frozen 3-seed atom/hier encoders.
- **How it failed:**
  - Across 5,318 test pairs (`26.0%` near-copy, `74.0%` structure-novel):
  - **On structure-novel pairs (74%):** Copying the neighbour is much worse than predicting the global train mean (`copy R^2 = -1.050` and `-1.188` for `atom` s0/s1; `-0.674` and `-0.580` for `hier` s0/s1). The JEPA predictor failed to beat an energy-only MLP prior (`jepa - mlp_energy` $z$-MSE: `+0.079`, `+0.087`, `+0.042`, `+0.025` for atom s0/s1, hier s0/s1).
  - **On near-copy pairs (26%):** Simply copying the neighbour (`z-MSE 0.004–0.010`) overwhelmingly beats the JEPA predictor (`0.242–0.312`).

### E. Gradient Ascent on Neighbour Embedding (`ablation_24_representations/ascent_premise.py`, `runs_seeds/ascent_*`)
- **Idea:** Optimise `z_neighbour` directly through a frozen energy head $h(z)$ via gradient descent on $(h(z) - E_{\text{query}})^2 + \lambda\|z - z_n\|^2 (+ \mu\|z - z_{\text{local}}\|^2)$.
- **How it failed:**
  - The energy head reached the target energy accurately (`head_energy_gap = 0.017–0.018 eV` for atom, `0.013–0.014 eV` for hier in both `nearest` and `offset` regimes).
  - However, the moved latent was **no closer to the true crystal** than the unmoved neighbour (`z-MSE` delta vs. copy `< 0.02` across all settings; validation tuning chose maximum anchor $\lambda = 1.0$, meaning the optimal move is virtually no move), and decoded $N$ worsened (`mae_N = 5.49` vs. `4.71` for copy in nearest; `6.33` vs. `5.99` in offset).

### F. End-to-End Teacher–Student JEPA Sweep (`ablation_24_representations/runs_jepa`, `runs_jepa2`, `runs_e2e`)
- **Setup (`jepa_train.py`):** Atom MPNN encoder (1 seed, unseen-parent test pairs); student MPNN encodes the energy-nearest other-parent neighbour under node-state masking and Gaussian noise corruption; EMA teacher (no gradient) encodes the true structure; MLP predictor conditioned *only* on desired total energy $E_q$; latent smooth-$L_1$ loss to teacher embedding, Huber energy-head loss as the ``reconstruction'' objective, plus anchor energy losses on both student neighbour and teacher target embeddings to prevent collapse.
- **Fixed-30-epoch mask sweep on novel nearest-neighbour pairs (`runs_jepa2/`, EMA `0.999`, noise `0`, seed `0`):**
  - `mask = 0`: $R^2 = +0.274$ (`+0.27`), $N$ MAE `5.19`, $K$ MAE `6.35`, head gap `1.3 eV`
  - `mask = 0.25`: $R^2 = +0.285$ (`+0.29`), $N$ MAE `5.21`, $K$ MAE `6.14`, head gap `1.1 eV`
  - `mask = 0.5`: $R^2 = +0.280$ (`+0.28`), $N$ MAE `5.54`, $K$ MAE `5.99`, head gap `6.2 eV`
  - `mask = 1.0` (energy-only): $R^2 = +0.151$ (`+0.15`), $N$ MAE `7.76`, $K$ MAE `5.99`, head gap `39.7 eV`
  - Baselines: copying neighbour gives $N$ MAE `6.13` and $K$ MAE `7.36` (`~7.3`, $R^2 = -0.31$ to `-0.59`); energy-only $k$NN prior gives $N$ MAE `5.28` (`5.27–5.28`) and $K$ MAE `5.83–6.04` (`5.9–6.0`).
- **Key findings (across `runs_jepa`, `runs_jepa2`, `runs_e2e`):**
  - Neighbour conditioning helps beyond energy alone (`mask = 0–0.25` vs. `mask = 1.0`) and beats copying on novel pairs, **but the best JEPA only ties the simple energy-only $k$NN prior** ($N$ MAE $\approx 5.2$ vs. `5.3`).
  - With **offset neighbours** (ranks 50–200), the energy-only $k$NN prior is clearly better ($N$ MAE `4.64` vs. `5.10–5.12`, $K$ MAE `5.36–5.49` vs. `6.72–6.92`, `jepa - eprior` `+0.004 [-0.037, +0.037]` to `+0.039 [-0.012, +0.094]`).
  - On the `~26%` **near-copy pairs**, direct copying wins overwhelmingly ($z$-MSE `~0.006–0.011` vs. `0.288–0.886` across sweeps).
  - Masking/noise corruptions did not help; `hier` ($N$ MAE `82.75`, gap `43.3 eV`) and `block` ($R^2 = +0.003$, $N$ MAE `26.24`) encoders performed much worse than `atom`; differences of a few tenths in $N$/$K$ MAE lie within single-seed noise. (Early `base` run in `runs_jepa/`: `R2 = +0.296`, `N MAE = 14.29`, gap `13.6 eV`, near-copy `z-MSE = 0.634` vs. `0.006`.)
- **Frozen UMA-s-1p2 adapter + energy-gap sweep (`jepa_uma.py`, `runs_jepa_uma/`, `summary_jepa_uma.txt`):** Replacing the custom MPNN with frozen UMA-s-1p2 (`odac`) invariant node features (`384`-d/atom) + trainable per-node adapter (`18` configs at seed `0`, `rank50` repeated at seeds `0,1,2`) and filtering neighbours by `|E_neighbour - E_desired| >= gap` (`0, 2, 5, 10, 20 eV`) did **not** overturn the negative conclusion. First, the UMA adapter produced a noisier teacher representation than from-scratch `AtomMPNN` controls (`decode.true_z` head energy gap `3.78–4.96 eV`, `N MAE 0.15–0.34`, `K MAE 1.77–2.36` vs. `2.80–3.00 eV`, `N 0.14`, `K 1.49–1.63` for `mpnn_gap5`/`mpnn_gap0`). Second, while non-zero training gaps (`--gap >= 5`) improved out-of-gap latent $R^2$ over `--gap 0` (`+0.35–0.38` vs. `+0.27–0.31`) and JEPA strongly beat the `mask=1.0` energy-only predictor control (`R2 +0.15–0.16`, `N MAE 32.1–32.6`, head gap `62–67 eV`), **JEPA still failed to beat the 50-NN `energy_prior`** on structure-novel pairs at every non-trivial gap (`gap2/5/10/20`: `rank50` 3-seed $R^2$ `+0.357` to `+0.373`, `N MAE 4.81–4.94`, `K MAE 6.53–6.69` vs. `energy_prior` $R^2$ `+0.392` to `+0.404`, `N MAE 4.36–4.40`, `K MAE 5.26–5.33`; paired `jepa - eprior` $z$-MSE `+0.019` to `+0.045`; `base` at `gap5`: $R^2$ `+0.366` vs. `+0.388`, `N 5.04` vs. `4.39`), and the apparent `gap0` novel $R^2$ win (`+0.313` vs. `+0.219`) vanishes when evaluated over all `gap0` pairs (`energy_prior` `+0.400–0.408` vs. JEPA `+0.344–0.362`).

### G. Earlier Ablations (Ablations 1–6, 7-joint, 9–20, 22)
- **Ablations 1–5 (atom-count heads on $z$):** Stage-1 validation loss stalled at `34.72–40.45` (`n_accuracy ~ 0.01–0.02`; predicted-$N$ flow gave `0.574` struct valid / `0.165` joint valid). Adding total energy $E$ (Ab3) lowered Stage-1 loss to `9.77–23.19` only via $N$-leakage ($r = -0.978$).
- **Ablations 9–14 (pooled-latent JEPA/delta heads):** Pooled neighbour vs. target UMA codes had cosine similarity `~0.987`, with $E$ explaining $R^2 \approx 0.028$ of top-8 PCs (`ab14` `dn_sum_cat` `2.98`, `lattice` `22.29`, `comp_cos` `1.71`, `ascent` collapsed to `1.55e-4`).
- **Ablation 6 & 7-joint:** `ab6` (no energy in prior, `val_loss 0.6427`) matched `ab7` (`0.6429`) on Stage-3 loss; `ab7_joint` (`2.417` total) let the Stage-2 prior term (`~1.8`) dominate early stopping over flow (`~0.65`).
- **Ablations 15–17 (trainable MPNN priors):** `ab15_s2` (`eSCN 1.729`, `EquiformerV2 1.742`, `MACE 1.780`, `UMA 1.798`), `ab16_s2` (`LoRA-UMA 1.795`), `ab17_s2` (`NequIP 1.772`) did not beat frozen UMA Stage 2 (`1.714–1.739`), and several `ab15_s2` auxiliary heads diverged (`10^4–10^8`).
- **Ablation 18 (`escn_critic`):** Overfit training MOFs (`train property_mae ~ 38–43 eV` vs. `val ~ 108–112 eV` at epochs 21–31).
- **Ablation 19d (BB fallback & live UMA graph targeting):** Element-set BB retrieval saturated (`mean_bb_jaccard = 1.0`, `bridge` $W_1\text{ density} = 1.229$, `bb_flow` `0.527`, `comp_valid = 0.395`). Live UMA targeting reduced pre-flow MAE from `13.03` to `7.56 eV`, but the Stage-3 flow undid the targeting (`18.32 eV` over all $k=5$, `8.59 eV` top-1).
- **Ablation 22 (`pore_sdf`):** Did not separate energy pools (centred spread ratio `0.990` vs. `0.988` cell; `pool_nn_same_parent = 0.32` vs. `0.50` composition) and gave a non-significant CO$_2$ uptake gain over `composition+cell` (`\Delta R^2 = +0.015`, 95% CI `[-0.017, +0.045]`).

---

## 2. Ablation 26 — LEMO × RetFlow (active)

**Path:** `after_break/ablation_26_recipe_retflow/`  
**Idea:** keep RetFlow neighbour→flow, but retrieve by **SBU recipe** (topology / metal / linker) and condition on **adsorption \(y\)** (Ab20 carrier), not total energy. Optional ARC-MOF process labels for a LEMO-style surrogate.

**PRAGYA:**
```bash
ABL26_PROP=h2o_up_mean ABL20_FD=1 \
  bash after_break/ablation_26_recipe_retflow/pragya/submit.sh all
```
See that folder’s `README.md` for stage-wise commands, diagnose, and ARC download.

---

## 3. Future Plan

1. **Lock and sync Ablation 7 (`RetFlow`) cluster evaluations:**
   - Retrieve `paper_numbers.json` from completed `ab7_paper` (`190417`) to fill the remaining unrelaxed single-point, retrieval-only paired CIs, inference sweeps (`steps20/5`, `w0/0.3/1`, `shuffle`), seen/unseen parent splits, and `real_test` SMACT ceiling in `sn-article.tex` via `fill_paper_tables.py`.
   - Run full 200-query `eval_vs_ab7.pbs` on finished flow ablations (`ab6`, `ab7_joint`, `ab7_pool_s3`, `ab16j_lora`) and finalize `ab7_mp20` and `ab8_gt150` ($N>150$) evaluations.
   - Triage held sweep jobs `swj_pw03` (`190515`) and `swj_monflow` (`190516`): inspect PBS/sweep logs, `qdel`, and resubmit cleanly via `after_break/ablation_sweep/pragya/submit.sh`.
2. **Shift from total energy to non-compositional adsorption properties (`ablation_20_property_flow`):**
   - **Local baseline done:** property-nearest other-parent retrieval already hits H$_2$O/CO$_2$ uptake for ~93–98% of unseen queries (`|Δy|≤0.1` log1p), so flow cannot beat that neighbour on `y`. Energy-nearest starts leave ~60% H$_2$O / ~38% CO$_2$ outside that band — that is the “beats neighbour” setting.
   - **PRAGYA submitted 2026-11-23 (`all_beats`):** jobs `197318–197322` (prep → S2 → S3 + eSCN critic → DFT energy-start gen/score) for `h2o_up_mean` + `ABL20_FD=1`. Success file: `BEATS_NEIGHBOUR_h2o_up_mean_fd.json` (`frac_flow_beats_retrieval_sur > 0.5` on unseen). If met → CO₂; if not → stop JEPA/encoder scaling and go to §4. Ablation 24 energy-JEPA is a **closed negative**.
3. **In-loop MLIP guidance inside the ODE:**
   - Replace pre-flow targeting (which suffered post-flow drift in Ablation 19d) with live UMA energy/force guidance inside the rectified-flow ODE steps and independent ranking.
4. **Hierarchical building-block / topology synthesis for genuine structural novelty:**
   - Because energy-matched neighbours differ in $100\%$ of blocks on novel MOFs (Ablation 23) and latent predictors cannot bridge unrelated topologies (Ablation 24), move toward generating new metal–linker–topology combinations (coarse building-block graph generation + all-atom flow refinement) for true inverse design of adsorbents.
5. **Ablation 25 — BB-JEPA + property-conditioned flow (`ablation_25_bb_jepa_flow/`):**
   - **Design locked:** Polymer-JEPA-style dual BB-MPNN (neighbour vs true, EMA teacher) with predictor conditioned on adsorption \(y_{\mathrm{cond}}\); heads for composition/lattice; neighbour-started flow conditioned on predicted latent + \(y\); optional consistency head \(ŷ(\hat M)\).
   - **Beats-retrieval protocols:** (A1) elevated/shifted \(y_{\mathrm{cond}}=y^\star+\delta\); (A2) sample \(y_{\mathrm{cond}}\) from a low-variance property pool around \(y^\star\); (A3) Ab20 energy-start control. Property-nearest alone saturates \(y\) — do not use it as the only stress test.
   - **Graph:** trainable SBU/building-block MPNN (Ab21), not atom JEPA (Ab24 closed negative).
   - **Gates:** G0 BB spread; G1 latent beats copy + \(y\)-MLP; G2 head MAE; G3 `frac_flow_beats_retrieval_sur>0.5` unseen; G4 property-start hard-subset. Phase 1 = JEPA only; Phase 2 = attach to RetFlow conditioner; Phase 3 = BB-native velocities only if needed.
   - **Do not block** Ab20 H₂O/ratio gen (`ABL20_N_TOL=10`) on this track.
