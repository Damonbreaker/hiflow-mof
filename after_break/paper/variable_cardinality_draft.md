# Conditional generation on a union of point-set manifolds

**Draft, 3 November 2026.** Working paper for the sequential UMA pipeline on ODAC crystals with at most 150 atoms. Numbers for ablations 6 and 7 are the last confirmed validation losses, taken while both jobs were still inside a wall-time chunk. They are not early-stopped finals.

Jatin Pratap Singh  
Supervisors: Hariprasad Kodamana, Manojkumar Ramteke  
CAPS Lab, Department of Chemical Engineering, IIT Delhi

---

## Abstract

A periodic crystal with a variable atom count is a point on a disjoint union of manifolds whose dimensions change with that count. Published crystal generators, CDVAE and CrystalFlow, define their training measure on slices of this union with at most 20 or 24 atoms. The measure used here is the ODAC split restricted to at most 150 atoms, where the median count is 107. A density fit on the small-count slice does not extend to the large-count slice: the count marginal has the wrong support, pairwise geometry costs scale with the square of the count, and a property head fit at small count has no evaluation measure at a count near 100.

This paper specifies a conditional sampler on that union. A frozen 384-dimensional node field is mean-pooled and compressed to a diagonal Gaussian code. Cardinality is an 8-bit integer head. Composition and lattice are predicted at a supplied count. A conditional flow then transports a source crystal to a sample. A scalar total energy can enter the composition head, the lattice head, and the flow, either as 50 fixed Gaussian features or by retrieving a training crystal of nearby energy and using it as the flow source. The cardinality head does not read the energy, because on this split the energy is nearly a linear function of the atom count (correlation \(-0.978\)).

The loss trains the map from the scalar to a sample. It does not constrain the energy of the sample. That energy is defined only after an external calculation. On 1,000 samples scored against the ODAC test set, a CDVAE rerun is geometrically valid more often (85.4% against 57.4%) and covers more of the test set. Among crystals that pass both the charge filter and the geometry checks, the sequential model is closer in density (Wasserstein-1 0.103 against 0.353). It also passes the charge filter more often. Structure-fingerprint distance still favors CDVAE. Neither model dominates. Property-conditioned training, as of this draft, matches the neighbor-source flow at validation loss \(0.646\) and has no evaluated property on its outputs.

---

## 1. The object is a disjoint union

A crystal in this paper is a finite, variable-size object

\[
M = (N, A, F, L),
\]

where the atom count \(N\) lies in \(\{1,\ldots,150\}\), the atom-type vector \(A\) lies in \(\{1,\ldots,100\}^N\), and the fractional coordinates \(F\) lie in \([0,1)^{N \times 3}\). The lattice \(L\) is a point in \(\mathbb{R}^6\), three lengths and three angles, and is later converted to a matrix in \(\mathrm{GL}(3)\). Two crystals with different \(N\) are not points of one vector space. The configuration space is the disjoint union

\[
\mathcal{M}
=
\bigcup_{n=1}^{150}
\Big(
\{1,\ldots,100\}^n
\times
[0,1)^{n \times 3}
\times
\mathcal{L}
\Big),
\]

with \(\mathcal{L}\) the set of lattices. A generative model on \(\mathcal{M}\) has to place mass on the correct component before it places mass on coordinates.

The inverse problem stated in the June 2026 slides is to draw \(M\) from a property value \(e\). The map that is implemented is a conditional path from a scalar \(e\) to a sample \(\hat M\). The training loss is a function of \(\hat M\) and of the training crystal. No term sets \(E(\hat M)\) equal to \(e\). The property of \(\hat M\) is unknown until a calculation outside the model.

The scalar in use is the total energy

\[
E = e_{\mathrm{atom}} \cdot N,
\]

with training correlation \(\mathrm{Corr}(E, N) \approx -0.978\). Conditioning on \(E\) is, to that accuracy, conditioning on cardinality. It is not an independent thermodynamic constraint. The June deck also describes a carbon-dioxide uptake condition. That condition was not trained on this split.

## 2. Small-count generators are a different function class

CDVAE factorizes a crystal as a latent \(z\), then predicts the atom count, the composition, and the lattice, and runs a diffusion on coordinates [Xie et al., ICLR 2022]. CrystalFlow is a conditional flow on the same tuple, with the atom count drawn from a training histogram or predicted upstream [Luo et al., arXiv:2412.11693]. Both were measured on Perov-5 (\(N = 5\)), Carbon-24 (\(N \le 24\)), and MP-20 (\(N \le 20\)). On those sets the composition object is a short vector, and the periodic distance matrix is \(N \times N\) with \(N\) small.

A model whose training measure lives on \(n \le 20\) does not define a density on the union above. Three failures follow from the support, before any chemistry is invoked.

1. The atom-count marginal \(p(N)\) is supported on the wrong range.
2. Pairwise costs scale as \(O(N^2)\). The \(N \times N\) distance matrix at the median count \(N = 107\) has \((107/20)^2 \approx 29\) times as many entries as the same matrix at \(N = 20\).
3. A property head trained at small \(N\) cannot be evaluated at \(N \sim 100\) without a new measure. Changing the input dimension changes the model.

CDVAE can emit a 150-atom cell. A rerun of that model on this split is reported in Section 7, and it is geometrically valid more often than the sequential pipeline. CrystalFlow has no matching 1,000-sample file on this split, so it is not ranked here. The code check that justifies using the CDVAE implementation at all is the small-set reproduction in Appendix A. That check is not the result on this measure.

## 3. Data and the frozen node field

The base measure is the ODAC crystal set restricted to \(N \le 150\). Split sizes, from the preflight print, are:

| Split | Crystals | Frameworks | \(N\) min / median / max |
|---|---:|---:|---|
| Train | 23,674 | 1,212 | 10 / 107 / 150 |
| Validation | 7,964 | 404 | 20 / 108 / 150 |
| Test | 7,942 | 404 | 20 / 104 / 150 |

No framework is shared between train and validation.

Each crystal carries a frozen node field \(h_i \in \mathbb{R}^{384}\) from the UMA model `uma-s-1p2` on the ODAC task, with degrees \(\ell = 0, 1, 2\). The field is cached. Recomputing it is not part of training. The tables are `data/odac_nle150/{train,val,test}.csv` and the preprocessed `train.pt`. The embedding cache is `outputs/uma_embeddings/odac_nle150` (3.70 / 1.25 / 1.23 GB). The columns used as variables are `formation_energy_per_atom`, `natoms`, `energy_total`, and `cif`. The identity used everywhere is \(E = e_{\mathrm{atom}} \cdot N\).

Training moments of \(E\), hard-coded in `after_break/seq_prior.py` and `after_break/energy_condition.py`, are

\[
\mu_E = -710.1373047201959,
\qquad
\sigma_E = 222.73313439663238.
\]

The graph array consumed by the flow stores fractional coordinates, atom types, lengths, angles, edges, image offsets, \(N\), and the polar lattice. The material identifier sits on the cache dictionary as `mp_id`. It is copied onto the PyG object only by `TaggedCrystDataset` in `after_break/property_cloud.py`.

## 4. Generative factorization

The pipeline replaces one joint denoiser by

\[
p(M)
=
p(N, A, L \mid z)\,
p(F, A, L \mid N, A_0, L_0, z),
\qquad
z \sim q_\phi(z \mid h).
\]

### 4.1 Code

Node features are mean-pooled,

\[
\bar h = N^{-1} \sum_{i=1}^{N} h_i.
\]

A diagonal Gaussian encoder maps \(\bar h\) to \(\mu(\bar h)\) and \(\log \sigma^2(\bar h)\), and the code is the reparameterization \(z = \mu + \sigma \odot \varepsilon\) with \(z \in \mathbb{R}^{384}\). The KL term is

\[
\beta\, \mathrm{KL}\big(q(z \mid h) \,\|\, \mathcal{N}(0, I)\big),
\]

with \(\beta = 0.01\) and a linear warmup over 10 epochs. Validation uses the full \(\beta\), so early stopping compares epochs on one objective. Code: `after_break/seq_prior.py`.

### 4.2 Cardinality

The integer that is regressed is \(N - 1\), written as 8 bits,

\[
N - 1 = \sum_{i=0}^{7} b_i \, 2^i,
\]

each bit a Bernoulli logit. The training loss is the weighted binary cross-entropy of Maat and Bloem,

\[
\sum_{i=0}^{7} 2^i \, \mathrm{BCE}_i,
\]

rescaled by \(8 / (2^8 - 1)\) when `normalize_bit_weights` is true, so the term stays on the same scale as the other heads. The flat-head decode is the bitwise mean, rounded and clamped to \([1, 150]\).

A hierarchical variant writes \(N\) as a 3-way bin of width 50, the bins \([1, 50]\), \([51, 100]\), and \([101, 150]\), plus a 6-bit residual, and samples the bin at generation. That variant does not beat the majority bin. The majority bin already holds about 59% of the mass, so the hierarchy is not a method claim.

### 4.3 Composition and lattice at a given count

Composition is a 100-way categorical. The logged loss is the mean, over crystals, of the per-atom cross-entropy. The exact-formula rate is the largest-remainder rounding of that categorical to a count vector of length \(N\). Lattice loss is mean squared error on the scaled pair \((\mathrm{lengths}, \mathrm{angles})\). Reported mean absolute error is in ångströms and degrees after the scaler is inverted.

Stage 2 freezes the count head (`cost_natom = 0`) and trains composition and lattice at the true \(N\). The count used by the later flow is copied from the data. It is not read from the frozen head.

### 4.4 Flow

The second factor is conditional flow matching from a source at \(t = 0\) to the data crystal at \(t = 1\). The logged validation objective is

\[
\mathcal{L}_{\mathrm{flow}}
=
10\, \mathcal{L}_{\mathrm{coord}}
+
\mathcal{L}_{\mathrm{lattice}}
+
\mathcal{L}_{\mathrm{type}}.
\]

Coordinates are about 96% of \(\mathcal{L}_{\mathrm{flow}}\) in every Stage 3 run in Section 6. A representation-alignment term is added on the training step only. Validation early-stopping ignores it. The decoder is a UMA velocity field. The condition vector is concatenated into the node–time fusion, the analogue of CrystalFlow’s per-layer bias. Code: `diffcsp/pl_modules/flow.py`, `aligned_pipeline/uma_flow_decoder.py`, `after_break/seq_flow.py`.

## 5. Conditional sampling

Two ways of inserting the scalar are implemented. Both produce a sample \(\hat M\). Both leave \(E(\hat M)\) to a later calculation.

### 5.1 Gaussian concatenation

CrystalFlow expands a scalar with fixed Gaussian bumps and concatenates the expansion with the structure code. The same expansion is `GaussianExpansion` in `diffcsp/pl_modules/conditioning.py`: 50 centers, widths equal to the gap between centers, buffers rather than trained parameters. The training scripts in this repository leave the condition gate on. There is no two-pass classifier-free guidance.

Total energy is standardized and expanded on \([-4, 4]\):

\[
\tilde e = \frac{E - \mu_E}{\sigma_E},
\qquad
\phi_j(\tilde e)
=
\exp\Big(
-\frac{(\tilde e - c_j)^2}{2 w^2}
\Big),
\quad
c_j = \mathrm{linspace}(-4, 4, 50).
\]

The condition used by the lattice head, the composition head, and the flow is

\[
c = \big[\, z \,\|\, \phi(\tilde e) \,\big] \in \mathbb{R}^{434}.
\]

The cardinality head reads \(z\) only. Feeding \(E\) into \(p(N \mid z)\) would copy the correlation of Section 1 into the count. That choice is recorded as ablation 7, in `after_break/energy_condition.py`, `after_break/conf/model/ab7_stage2_energy.yaml`, and `after_break/conf/model/ab7_stage3_energy.yaml`.

### 5.2 Nearest-neighbor source

Ablation 6 is the retrieval version of the same idea. For a query \(e\),

\[
S_k(e)
=
\operatorname*{arg\,min}_{|S| = k}
\sum_{x \in S} \big| E(x) - e \big|,
\]

with \(k = 5\). Training the flow further restricts the neighbor to the same \(N\), because atoms of different counts cannot be paired. Source coordinates and the cardinality are copied from the neighbor. Composition features and lattice parameters are the convex combination

\[
0.6\, \mathrm{neighbor} + 0.4\, \mathrm{head}(z).
\]

At training time, \(z\) and \(E\) belong to the target crystal and the neighbor is only the source. At generation there is no target, so \(z\) is the neighbor’s posterior mean \(\mu\), the geometry is the neighbor, and \(\phi\) is the query \(e\), not the neighbor’s energy. The sample therefore stays near a known crystal of nearby energy. It is not a transport toward a crystal that was never shown. Code: `after_break/property_cloud.py`, `after_break/scripts/generate_property_cloud.py`.

A query \(e\) absent from the training set still returns five neighbors. The gap \(|E(x) - e|\) can be large outside the training range. That gap is logged. It is a statement about the retrieved training crystals, not a statement about \(E(\hat M)\).

## 6. What the ablations measured

### Stage 1: how much of \(N\) sits in \(z\) or in \(E\)

| Model | Exact \(N\) on validation | Where |
|---|---:|---|
| Linear readout \(N = 1.525 - 0.1407\, E\) | 5.5% (MAE 5.1 atoms; 64% within 5; 50-atom band 93.6%) | count-versus-energy canvas |
| Flat bitwise, no energy | about 14% | ablation 1, Stage 1 |
| Flat bitwise, \(E\) concatenated onto the count head | 19.6% | ablations 1 and 3, epochs 45 and 75 |
| Maat & Bloem MLP on \([\bar h \,\|\, E]\), no latent, \(\beta = 0\) | 7–11% | ablation 4 |
| Pool only, no KL | submitted as ablation 5 | not used as a Stage 2 prior |

The linear readout already places 93.6% of validation crystals in the correct 50-atom band and is exact on 5.5%. The best bitwise head that also sees \(E\) is exact on 19.6%. Most of the predictable part of \(N\) is the energy correlation, and exact count remains rare.

### Stage 2: composition and lattice at the true count

Unconditioned and energy-conditioned runs both land at composition loss \(\approx 1.40\), which is the entropy of a typical formula, exact-formula rate under \(0.2\%\), length error \(\approx 1.8\,\text{Å}\), and angle error \(\approx 8^\circ\). Ablation 7 Stage 2 finished cleanly: best validation loss \(1.739\) at epoch 31, checkpoint `epoch=30-step=11470.ckpt`, test composition top-1 \(0.432\). The count head’s logged accuracy fell from 5% to 1% because \(z\) kept moving under a frozen head. Cardinality for the flow is copied from data.

### Stage 3: the flow

Validation loss is \(\mathcal{L}_{\mathrm{flow}}\) only. Status is the morning of 3 November 2026.

| Run | Best validation \(\mathcal{L}_{\mathrm{flow}}\) | State |
|---|---:|---|
| Main sequential model, predicted \(N\) | about 0.72 after a long run | finished; generation is Section 7 |
| Ablation 6, neighbor source | 0.805 at epoch 1; 0.684 at epoch 85; 0.657 at epoch 228; **0.646 at epoch 486** | second 48 h chunk ended one epoch after the best, checkpoint `epoch=485-step=719280.ckpt`; early stopping (patience 50) had not fired |
| Ablation 7, neighbor source plus \(\phi(E)\) | **0.646 at epoch 473**; latest then epoch 483 at 0.651 | same plateau; a further 48 h chunk was queued |

Coordinates moved from about \(0.078\) to about \(0.062\). Lattice stayed near \(0.012\) and type near \(0.016\). A same-count, close-energy neighbor is still a different framework, so the flow only has a short coordinate correction to learn. Ablation 7 has not beaten ablation 6 on this objective. Treat \(0.646\) as the last confirmed best, not as a finished early-stopped number.

## 7. The only head-to-head generation table

One thousand samples, SMACT charge filter on, MP-20 coverage cutoffs, test set of 7,942 crystals. CDVAE is the first 1,000 of a 2,000-sample file. Lower Wasserstein and fingerprint distances are closer to the test set.

| | CDVAE | Pipeline, predicted \(N\) | Pipeline, true \(N\) |
|---|---:|---:|---:|
| Composition valid | 12.4% | 26.5% | 27.1% |
| Structure valid (min distance \(\ge 0.5\,\text{Å}\), volume \(\ge 0.1\,\text{Å}^3\)) | 85.4% | 57.4% | 54.7% |
| Both | 11.5% | 16.5% | 15.3% |
| \(W_1\) density | 0.353 | 0.103 | 0.091 |
| \(W_1\) element count | 0.682 | 0.602 | 0.701 |
| Coverage recall / precision | 0.998 / 0.914 | 0.896 / 1.000 | 0.889 / 1.000 |
| AMSD recall / precision | 0.102 / 0.099 | 0.268 / 0.158 | 0.280 / 0.158 |
| AMCD recall / precision | 1.520 / 3.404 | 1.882 / 1.162 | 1.879 / 1.189 |

With the charge filter ignored, structure validity is unchanged and the both-valid rate becomes 84.1% / 57.0% / 54.3%. Giving the flow the true \(N\) does not repair geometry. CDVAE is closer in structure space (AMSD) and covers more of the test set (coverage recall). The pipeline’s valid samples are closer in density, pass the charge filter more often, and have a smaller composition distance on the precision side of AMCD. Neither dominates.

The JSON files are on the cluster, not in this checkout: CDVAE under `odac25_uma/cdvae_mp20_paper/.../odac_nle150_max150/eval_metrics_first1000.json`; the pipeline under `hydra/singlerun/odac_nle150-seq-partB-uma-ft-l1/generated_aggregate/eval_metrics.json` and `generated_aggregate_trueN/eval_metrics.json`. The local reading is the canvas `odac-cdvae-1000-comparison` and the deck `after_break/supervisor_slides/odac_status_slides.pptx`.

## 8. \(E(\hat M)\) is not identified

The conditional path of Sections 5.1 and 5.2 is a sampler. Standardizing \(E\), expanding it in fixed Gaussians, and concatenating the expansion changes the inputs of the lattice head, the composition head, and the velocity field. Retrieval changes the source of the flow. In both cases the objective remains \(\mathcal{L}_{\mathrm{flow}}\) plus the Stage 2 regression losses. None of those terms reads \(E(\hat M)\).

A query returns the five training crystals with the smallest \(|E(x) - e|\), and the sample stays near one of those crystals. Inside the training range that gap can be small. Outside the range the same retrieval still returns five crystals, and the logged gap records that those crystals sit far from the query. The gap is not a residual on the generated crystal. Until an external calculation reports \(E(\hat M)\), the sentence “the model returned a crystal of energy \(e\)” is not a statement about this system.

Property-conditioned generation is therefore a method section with a negative result so far. Ablation 7 matches ablation 6 at loss \(0.646\). No property of either output has been computed.

## Appendix A. Code checks, not the ODAC result

Two checks establish that the baseline code and the integer head reproduce published numbers on the sets those papers used. They do not transfer to Section 7.

### A.1 CDVAE on Perov-5, Carbon-24, and MP-20

Slide 26 of the June 2026 deck `26_05_fixed_v28`. Datasets are the paper CSVs with a 60/20/20 split. The deck notes two possible sources of mismatch: the paper selects \(\beta \in \{0.01, 0.03, 0.1\}\) by validation loss, while the public configuration uses one global value \(\beta = 0.01\), and the MP-20 release used here has 45,229 rows where the paper states 45,231.

Reconstruction match rate (percent) and RMSE. The Perov-5 RMSE matches the paper at 0.0156.

| | Match rate, Perov-5 / Carbon-24 / MP-20 | RMSE, Perov-5 / Carbon-24 / MP-20 |
|---|---|---|
| CDVAE paper | 97.52 / 55.22 / 45.43 | 0.0156 / 0.1251 / 0.0356 |
| This rerun | 97.04 / 65.67 / 42.31 | 0.0156 / 0.0985 / 0.0370 |

Generation, from the same slide. MP-20 coverage is 99.16 / 99.54 against the paper’s 99.15 / 99.49.

| | Structure / composition valid (%) | Coverage recall / precision | \(W\) density / energy / element count |
|---|---|---|---|
| Paper, Perov-5 | 100.0 / 98.59 | 99.45 / 98.46 | 0.1258 / 0.0264 / 0.0628 |
| Rerun, Perov-5 | 100.0 / 98.86 | 99.08 / 98.72 | 0.1272 / 0.0442 / 0.1240 |
| Paper, Carbon-24 | 100.0 / — | 99.80 / 83.08 | 0.1407 / 0.2850 / — |
| Rerun, Carbon-24 | 100.0 / 100.0 | 99.75 / 83.95 | 0.1433 / 0.2143 / 0.0000 |
| Paper, MP-20 | 100.0 / 86.70 | 99.15 / 99.49 | 0.6875 / 0.2778 / 1.432 |
| Rerun, MP-20 | 100.0 / 85.55 | 99.16 / 99.54 | 0.6780 / 0.2750 / 1.162 |

### A.2 Bitwise integer regression on the tabular sets

Slides 24 and 28. Test negative log-likelihood in bits, mean \(\pm\) spread as printed on the slides, against Maat and Bloem. Bicycles and upvotes sit within a few hundredths of a bit of the published non-mixture numbers. The mixture settings that the paper reports agree on bicycles (\(8.13 \pm 0.07\) against \(8.09 \pm 0.03\)) and on migration (\(18.0\) against \(18.0\)). The non-mixture migration cell does not: the rerun is \(18.0 \pm 0.0\) against the paper’s \(22.9 \pm 1.0\).

Non-mixture (\(K = 1\)):

| | Bicycles | Upvotes | Migration |
|---|---:|---:|---:|
| This rerun | \(8.25 \pm 0.04\) | \(6.85 \pm 0.01\) | \(18.0 \pm 0.0\) |
| Paper | \(8.13 \pm 0.04\) | \(6.86 \pm 0.00\) | \(22.9 \pm 1.0\) |

Mixture, at the \(K\) each source reports:

| | Bicycles | Upvotes | Migration |
|---|---|---|---|
| This rerun | \(K{=}8\), \(8.13 \pm 0.07\) | \(K{=}8\), \(6.83 \pm 0.01\) | \(K{=}1\), \(18.0 \pm 0.0\) |
| Paper | \(K{=}8\), \(8.09 \pm 0.03\) | \(K{=}4\), \(6.93 \pm 0.02\) | \(K{=}8\), \(18.0 \pm 0.0\) |

## Appendix B. Where a reader should look

| Question | Path |
|---|---|
| VAE, bitwise \(N\), composition and lattice losses | `after_break/seq_prior.py` |
| Flow source, neighbor blend, condition concatenation | `after_break/seq_flow.py` |
| Gaussian property map | `after_break/energy_condition.py`, `diffcsp/pl_modules/conditioning.py` |
| Retrieval | `after_break/property_cloud.py` |
| Generation from a query energy | `after_break/scripts/generate_property_cloud.py` |
| Ablation 6 and 7 configs | `after_break/conf/model/ab6_stage3_property_cloud.yaml`, `ab7_stage2_energy.yaml`, `ab7_stage3_energy.yaml` |
| What each ablation is allowed to claim | `after_break/ablation_6_property_cloud/README.md`, `after_break/ablation_7_energy_cond/README.md` |
| Slide narrative and the reproduction table | deck `26_05_fixed_v28`; local status deck `after_break/supervisor_slides/odac_status_slides.pptx` |
| 1,000-sample comparison | canvas `odac-cdvae-1000-comparison` |
| Count-versus-energy identity | canvas `odac-true-vs-predicted-n` |

## References

- T. Xie, X. Fu, O.-E. Ganea, R. Barzilay, T. Jaakkola. Crystal Diffusion Variational Autoencoder for Periodic Material Generation. ICLR 2022.
- X. Luo et al. CrystalFlow: A Flow-Based Generative Model for Crystalline Materials. arXiv:2412.11693.
- Maat and Bloem. Predicting integers from continuous parameters. 2026. The bitwise head and the weighted binary cross-entropy are taken from this paper; the tabular reproduction is Appendix A.2.
- The Gaussian expansion follows the fixed radial basis used by cG-SchNet and by CrystalFlow’s conditioning module. Centers and widths are not trained.
