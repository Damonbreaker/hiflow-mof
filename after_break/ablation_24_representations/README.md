# Ablation 24: MOF representations for a trainable MPNN

Goal: pick the representation on which an MPNN is easiest to train and which can later be
generated (a coarse block graph is far smaller than the atom graph). Compared on the same
data, split and protocol (unseen-parent val/test frames, CO2 crystals dropped).

## How the literature represents MOFs
| work | representation | used for |
|---|---|---|
| CGCNN / MOFTransformer (Kang et al. 2023) | atom bond graph + 3D energy-grid patches (local + global) | property prediction |
| MOFid / MOFormer (Cao et al. 2023) | string: SMILES of metal node + linkers, RCSR topology code | structure-agnostic property prediction |
| MOFNet (Cao et al. 2023) | hierarchical representation + graph transformer | adsorption isotherms |
| MOFDiff (Fu et al. 2023, ICLR 2024) | coarse graph of K building blocks (K << N): block identity embedding + centroid of connection points + lattice; atoms re-assembled afterwards | generation |
| MOFMOD / MOFSEG (RPS workshop 2026) | hierarchical multi-resolution GNN: atoms, linker motifs, linkers, inorganic nodes with messages across levels | band gap |
| HIMP (Fey et al. 2020) | molecule graph + junction tree with fine<->coarse inter-message passing | molecules, the model pattern copied here |

## Representations built here (`build_repr_cache.py`, `reps.py`)
| rep | graph | model |
|---|---|---|
| `atom` | atoms, periodic covalent bonds (length features) | AtomMPNN |
| `block` | metal clusters / linkers, bonded pairs (centroid distance), block features = kind + element counts + size + degree | BlockMPNN |
| `hier` | atoms + blocks + atom->block pooling and block->atom injection each layer | HierMPNN |
| `net` | block topology only (kind, degree, bond count; no chemistry, no lengths) | BlockMPNN |
| `bag_block` | multiset of blocks, no connectivity | DeepSets |
| `bag_atom` | multiset of atoms (composition) | DeepSets |

## Tasks (`train_repr.py`)
* `energy`: delta learning of total energy, `E = eps . composition + r`; the net predicts `r`
  as a sum over nodes. Baselines: composition only and a ridge on block types.
* `dn`: given the closest-energy train crystal of another parent (Ablation 7 retrieval) and
  both energies, predict `N_query - N_neighbour` and the block count change. Baselines: zero,
  mean, scalar-only GBM / MLP (no structure).

`run_all.sh` runs everything on two GPUs, `summarize.py` prints the tables, results are in `runs/`
and `summary.txt` (single seed, about 1.2k distinct train structures, ~20 frames each).

## Run
```bash
for s in train val test; do python after_break/ablation_24_representations/build_repr_cache.py \
    --csv $ODAC_DATA_ROOT/$s.csv --out $CACHE/rep_$s.pt --workers 16; done      # about 8 min on CPU
CACHE=$CACHE bash after_break/ablation_24_representations/run_all.sh
python after_break/ablation_24_representations/summarize.py
```

## Seeds and the JEPA premise (`run_seeds.sh`, `jepa_premise.py`, `runs_seeds/`)
Energy task, 3 seeds, test RMSE of the residual on unseen parents (composition only 8.65, block-type ridge 6.79):
atom 5.23 +- 0.30 (MAE 2.35), hier 5.98 +- 0.97 (MAE 3.25). The single-seed win of `hier` in `summary.txt`
was noise; the atom encoder is better and more stable.

Premise test (frozen encoder; predict z_query from z_neighbour and the energy gap; atom s0/s1, hier s0/s1 agree):
for the 74% structure-novel pairs the neighbour representation is farther from the true one than the global
mean (copy R2 about -1.0 vs mean), and the JEPA predictor is no better than an energy-only prior
(novel pairs, jepa - mlp_energy z-MSE is +0.08, +0.09, +0.04, +0.03 for atom s0, atom s1, hier s0, hier s1;
only atom s1 has a CI above 0, none is below 0).
For the 26% near-copy pairs simply copying the neighbour (z-MSE 0.01) beats the predictor (0.24-0.31).

## Gradient ascent on the representation (`ascent_premise.py`, `runs_seeds/ascent_*.json`)
Energy head h(z) on the frozen encoder; z_neighbour is moved by gradient descent on (h(z)-E_q)^2 + lam|z-z_n|^2
(+ mu|z-z_local|^2), lam/mu tuned on val. Two regimes: energy-nearest neighbour (|dE| 0.03 eV) and an offset
neighbour (ranks 50-200, |dE| ~2 eV). The head energy reaches the target (gap 0.01-0.02 eV) but the moved
representation is no closer to the true one than the unmoved neighbour (z-MSE difference |<0.02|, tuned lam at the
grid edge, i.e. the best move is no move), and it decodes to the wrong block count as often as the copy.
Atom and hier encoders, seed 0 each.

## Teacher-student JEPA, trained end to end (`jepa_train.py`, `run_jepa_sweep.sh`, `run_jepa_round2.sh`)
Student MPNN on the energy-nearest other-parent neighbour; EMA teacher on the true structure (no gradient).
A fraction `--mask` of the student's node states is replaced by a learned mask token and/or noise `--noise` is
added; a predictor conditioned only on the desired total energy E_q maps the pooled corrupted embedding to the
teacher embedding of the true structure (smooth-L1). An energy head on the predicted embedding gives the
"reconstruction" loss (energy gap in units of 10 eV, `--beta`); anchor energy losses on the student's own
neighbour embedding and on the teacher embedding (`--gamma`) keep the encoder grounded. Evaluation: unseen-parent
test pairs, nearest (|dE| ~0.03 eV) and offset (ranks 50-200) neighbours, z-space R2 against the train mean,
decoded N / K (ridge probe on teacher z), head-energy gap, paired bootstrap over parents. Each run's numbers are in
its own embedding space; decoded N / K and the energy gap are the comparable units. `summary_jepa.txt` has the sweep.

Sweep (15 runs, one factor at a time, early stopping on val, atom encoder initialised from the energy checkpoint):
the stopping epoch varied from 8 to 20, which confounds mask/noise effects, so the mask ratio was re-run at a
fixed 30 epochs, ema 0.999, no noise (`runs_jepa2`). Structure-novel test pairs, nearest regime:

| mask | R2 jepa (z) | decoded N MAE | decoded K MAE | head-energy gap |
|---|---|---|---|---|
| 0 | +0.27 | 5.19 | 6.35 | 1.3 eV |
| 0.25 | +0.29 | 5.21 | 6.14 | 1.1 eV |
| 0.5 | +0.28 | 5.54 | 5.99 | 6.2 eV |
| 1.0 (energy only) | +0.15 | 7.76 | 5.99 | 39.7 eV |
| copy neighbour | -0.3 to -0.6 | 6.13 | 7.3 | - |
| energy-only kNN prior in z | +0.04 to +0.18 | 5.28 | 5.9-6.0 | - |

Reading: (i) the predictor beats copying the neighbour on novel pairs (copy R2 is negative) and, with the
neighbour visible, beats the energy-only variant (mask 1.0) on block count and energy consistency, so the
neighbour carries information beyond the energy; (ii) masking/noise did not help, mask 0-0.25 is best, noise 0.5
and ema 0.9 are worse; (iii) in comparable units (decoded N, K) the best JEPA ties the energy-only kNN prior
(N 5.2 vs 5.3, K 6.1-6.4 vs 5.8-6.0; offset regime the prior is better, N 4.64 vs 5.1); (iv) on near-copy pairs
copying beats the predictor (z-MSE ~0.006 vs 0.3-0.9); (v) hier and block encoders are worse than atom
(decoded N MAE 83 and 26 vs 14 in the early-stopped runs). Single seed per config; differences of a few
tenths in N MAE are within seed noise (atom energy-task RMSE varied by +-0.3 eV across seeds).

## Frozen UMA-s-1p2 adapter + energy-gap JEPA (`extract_uma_nodes.py`, `jepa_uma.py`, `runs_jepa_uma/`, `summary_jepa_uma.txt`)

To test whether the custom AtomMPNN bottlenecked JEPA and whether near-energy neighbours (`|dE| ~ 0.02 eV`)
made the desired-energy condition redundant, we replaced AtomMPNN with frozen UMA-s-1p2 (`odac`) invariant
node features (`l0, |l1|, |l2|`, 384-d/atom, fp16 cached) followed by a trainable 3-layer per-node adapter
(student + EMA teacher, `sum/10` + `mean` pooling) and enforced a minimum energy gap `--gap` (`|E_neighbour - E_desired| >= gap`,
other parent, nearest beyond the gap, drawn from top `rank-max`). 18 sweep configs (`30` epochs for UMA,
`20` epochs for `mpnn_gap5`/`mpnn_gap0` controls; single seed `0`) plus 2 extra seeds (`rank50_s1`, `rank50_s2`)
were evaluated across 5 test gap regimes (`gap0, gap2, gap5, gap10, gap20`, 5,318 unseen-parent test pairs;
near-copy fraction drops from `26.0%` at `gap0` to `1.7%` at `gap2` and `0.5–0.7%` at `gap5–20`).

Structure-novel test pairs (selected key runs; `summary_jepa_uma.txt` has all 20 runs x 5 regimes):

| run | eval regime | R2 jepa | R2 eprior | N jepa | N copy | N eprior | N trueZ | K jepa | K eprior | trueZ dE gap | jepa - eprior [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `base` (UMA, gap5) | `gap0` | +0.302 | +0.207 | 5.45 | 6.17 | 5.27 | 0.25 | 6.76 | 5.98 | 4.68 eV | -0.091 [-0.128,-0.046] |
| `base` (UMA, gap5) | `gap5` | +0.366 | +0.388 | 5.04 | 6.82 | 4.39 | 0.25 | 6.52 | 5.40 | 4.68 eV | +0.022 [-0.021,+0.064] |
| `base` (UMA, gap5) | `gap20` | +0.337 | +0.402 | 5.12 | 6.71 | 4.38 | 0.25 | 6.43 | 5.32 | 4.68 eV | +0.066 [+0.016,+0.128] |
| `rank50` (3 seeds, gap5) | `gap0` | +0.313+-0.005 | +0.219+-0.006 | 5.07+-0.12 | 6.14 | 5.27 | 0.22 | 6.38+-0.29 | 5.94 | 3.99 eV | -0.091+-0.007 |
| `rank50` (3 seeds, gap5) | `gap5` | +0.373+-0.004 | +0.392+-0.008 | 4.81+-0.19 | 6.81 | 4.40 | 0.22 | 6.57+-0.16 | 5.33 | 3.99 eV | +0.019+-0.007 |
| `rank50` (3 seeds, gap20) | `gap20` | +0.358+-0.008 | +0.404+-0.006 | 4.91+-0.12 | 6.71 | 4.38 | 0.22 | 6.69+-0.17 | 5.26 | 3.99 eV | +0.045+-0.007 |
| `noise50` (UMA, gap5) | `gap5` | +0.367 | +0.386 | 4.75 | 6.82 | 4.39 | 0.26 | 6.17 | 5.39 | 4.46 eV | +0.020 [-0.021,+0.063] |
| `gap20` (UMA, gap20) | `gap20` | +0.374 | +0.383 | 5.53 | 6.71 | 4.38 | 0.30 | 6.77 | 5.22 | 4.93 eV | +0.009 [-0.031,+0.052] |
| `mask100` (energy-only) | `gap5` | +0.160 | +0.383 | 32.42 | 6.86 | 4.40 | 0.60 | 8.13 | 5.26 | 13.56 eV | +0.222 [+0.161,+0.291] |
| `mpnn_gap5` (AtomMPNN) | `gap5` | +0.350 | +0.371 | 4.76 | 6.83 | 4.39 | 0.14 | 6.38 | 5.27 | 2.80 eV | +0.020 [-0.024,+0.061] |
| `mpnn_gap0` (AtomMPNN) | `gap5` | +0.275 | +0.380 | 5.08 | 6.83 | 4.38 | 0.14 | 6.59 | 5.29 | 3.00 eV | +0.099 [+0.049,+0.144] |

Conclusions & caveats:
1. **Teacher encoder quality (`decode.true_z`):** Frozen UMA features + trainable per-node adapter did NOT train
   cleaner energy/size teachers than the from-scratch AtomMPNN (`true_z` head-energy gap `3.78–4.96 eV`,
   `N MAE 0.15–0.34`, `K MAE 1.77–2.36` across non-degenerate UMA runs vs. `2.80–3.00 eV`, `N 0.14`, `K 1.49–1.63`
   for `mpnn_gap5`/`mpnn_gap0`, and `2.94–3.50 eV` in `runs_jepa2`).
2. **JEPA vs `mask100` and vs `energy_prior`:** At all gaps (`gap0–gap20`), JEPA decisively beats the
   `mask=1.0` energy-only predictor control (`R2 +0.30 to +0.38`, `N 4.8–5.5` vs. `mask100` `R2 +0.15–0.16`,
   `N 32.1–32.6`, head gap `62–67 eV`), and training with `--gap >= 5` improves large-gap latent `R2` over
   `--gap 0` (`+0.35–0.38` vs. `+0.27–0.31`). However, **JEPA still fails to beat the simple 50-NN `energy_prior`**
   at any non-trivial gap (`gap2/5/10/20`: `R2 eprior +0.38 to +0.44` vs. JEPA `+0.30 to +0.38`; `jepa - eprior`
   z-MSE is positive in every run, `+0.009 to +0.091`; `N eprior 4.36–4.41` vs. JEPA `4.55–5.53`; `K eprior
   5.20–5.42` vs. JEPA `5.92–7.23`). The apparent `gap0` novel-subset `R2` win (`+0.31` vs. `+0.21`) is a
   subset-selection artifact of removing the 26% near-copy pairs (`all`-pair `gap0` `R2`: `energy_prior +0.400–0.408`
   vs. `base +0.344` / `rank50 +0.362`); even on `gap0` novel pairs `energy_prior` ties/beats JEPA on decoded `K`
   (`5.83–6.07` vs. `5.75–7.06`) and `N` (`5.27` vs. `5.45` `base`, `5.07 +- 0.12` `rank50`).
3. **Caveats:** Single seed (`0`) for 17 of 18 sweep configs (`rank50` checked at seeds `0,1,2`, std `<= 0.008` in `R2`,
   `0.12–0.19` in `N MAE`); `z-MSE` / `R2` are per-run teacher spaces (decoded `N`, `K`, and `head_energy_gap_eV` are
   the common units); UMA features were frozen (no end-to-end UMA fine-tuning) and `mpnn_gap5`/`mpnn_gap0` ran 20 epochs
   vs. 30 for UMA.

