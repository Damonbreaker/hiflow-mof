# Limitations and experimental assumptions

1. **CSP train/inference mismatch for composition.** Training conditions CSPNet
   on ground-truth atom types. De-novo inference conditions it on atom types
   decoded from the composition head. Composition therefore needs separate
   held-out evaluation before trusting generation.
2. **N and composition are nondifferentiable only at inference.** Training uses
   supervised bitwise-N and composition CE losses. Integer N and
   largest-remainder type allocation are applied only when generating.
3. **Random coordinates remain.** The global branch predicts no coordinate
   source; fractional coordinates start uniformly random.
4. **Flow source quality is empirical.** The predicted lattice starts the flow,
   but does not guarantee better generated structures.
5. **Prior sampling needs validation.** De-novo sampling draws `z ~ N(0,I)`.
   The VAE KL term encourages, but does not guarantee, posterior/prior match.
6. **Baseline losses cannot be compared directly.** CDVAE, CrystalFlow, and the
   joint model optimize different objectives. Compare common held-out and
   generated-structure metrics.
7. **Smoke tests are contracts, not scientific validation.** Report N accuracy,
   lattice error, composition accuracy, validity, uniqueness, novelty,
   coverage, and property distributions on matched splits.
