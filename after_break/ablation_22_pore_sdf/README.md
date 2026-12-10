# Ablation 22: SDF pore descriptors as a cheap test (no generator)

Question: do signed-distance pore descriptors carry CO2-uptake information beyond composition and
cell size, and do they help tell apart energy-matched neighbours? Only if yes are they worth
adding to the Ablation 20 conditioning / retrieval descriptor. A full SDF-first generator
(POReGen / DiffPore style) is out of scope: it needs an SDF-to-atoms decoder.

* `pore_sdf.py`: free radius R(x) = min_i(|x-a_i| - r_i) on a periodic grid (sdf = -R: negative in the
  pore). Descriptors: LCD, PLD (percolation of the probe-accessible region), void fraction, probe-
  accessible fraction / channel dimensionality / surface proxy for probes 1.0, 1.4 (H2O), 1.65 (CO2),
  2.0, 3.0 A, a histogram of R, plus cell scalars (size, density). vdW radii from ase (2.0 A where
  undefined). Not Zeo++: grid resolution 0.8 A, so LCD/PLD carry about 0.4 A of discretisation error.
* `build_pore_cache.py`, `pore_probe.py`, `tests/smoke_pore.py` (analytic checks: sphere lattice, slab).
* Probes in `pore_probe.py`: energy-pool spread, same-parent retrieval, pool label transfer, ridge and
  gradient-boosting R2 (val and test, unseen parents), paired R2 gain of adding pore descriptors with a
  MOF-level bootstrap CI. Gate: CI of the gain over `composition+cell` excludes 0 on unseen parents.

```bash
bash after_break/ablation_22_pore_sdf/pragya/submit.sh all      # cache (4 frames/MOF) -> probe
ABL22_TARGETS="co2_up_mean eads_co2_min" bash .../submit.sh probe
```

Local run (one frame per MOF, all 2020 MOFs, about 1 minute):
`python after_break/ablation_22_pore_sdf/build_pore_cache.py --csv <split>.csv --out /tmp/abl22/pore_<split>.pt --frames-per-mof 1`
then `python after_break/ablation_22_pore_sdf/pore_probe.py --cache-dir /tmp/abl22 --labels .../mof_labels.csv --out-dir /tmp/abl22/out`.
