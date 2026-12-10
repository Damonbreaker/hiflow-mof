# Normalization and representation boundaries

## Global lattice target

The training datamodule fits `lattice_scaler` only on the training split:

```text
[true lengths / true_N^(1/3), true angles]
  → StandardScalerTorch
  → batch.scaled_lattice [B,6]
```

The lattice head predicts this standardized target. Validation and test reuse
the training scaler.

## Differentiable boundary into CrystalFlow

Each batch converts the current standardized prediction as follows:

```text
predicted standardized [B,6]
  → inverse training StandardScaler
  → first three values multiplied by true_N^(1/3)
  → physical lengths in Å and angles in degrees
  → lattice matrix [B,3,3]
  → polar lattice [B,6] inside CrystalFlow
```

The inverse scaler is a torch multiply/add operation, so flow lattice loss can
backpropagate into the lattice head. Early untrained physical predictions are
clamped to positive lengths and angles in `[30°,150°]` only when constructing
the source matrix. The supervised standardized lattice MSE remains unclamped.

CrystalFlow's target is the true physical lattice in polar representation.
The CDVAE scaler is never applied inside the flow loss.

## Atom types

- Composition head: 100 logits where class 0 means atomic number 1.
- Hard bridge: exact-N one-based atomic numbers.
- CrystalFlow table encoder: one 28-D continuous vector per atom.
- Type flow: MSE velocity matching in 28-D space, then valid-element decode.

The 28-D tensor is not a UMA feature and is not a global composition
probability. UMA node features are 128-D.

In soft-type Ablation 1, the source 28-D vector is the expectation of these
table encodings under the global composition probability and is repeated N
times. It remains on the same numerical scale (one expected row component plus
one expected column component) and is used unchanged at training and sampling.

## Fractional coordinates

Fractional coordinates are dimensionless. No lattice or Cartesian scaler is
applied. Their velocity target is:

```text
(f_target - f_source - 0.5) % 1 - 0.5
```

## Atom count

The bitwise head encodes `N - n_min`. With `n_min=1` and `n_max=20`, five
Bernoulli logits are required. Training uses weighted binary cross entropy.
Inference computes the expected offset from bit probabilities, rounds, and
clamps it to the configured range.

Training does not use decoded predicted N for flow tensor sizing because a
different source/target number of nodes has no per-site flow velocity target.
