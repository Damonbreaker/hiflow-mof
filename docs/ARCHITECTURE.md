# Joint architecture and tensor contracts

For B crystals containing M = ΣNᵢ atoms, GEMMI/Niggli preprocessing produces
atomic numbers `[M]`, fractional coordinates `[M,3]`, lengths `[B,3]` in Å,
and angles `[B,3]` in degrees.

## Frozen UMA and residual attention-VAE

UMA-S-1p2 with the ODAC task supplies a frozen spherical node embedding. For
the configured `lmax=2` representation, its first nine components are:

```text
l=0: one scalar component × 128 channels
l=1: three vector components × 128 channels
l=2: five tensor components × 128 channels
```

The model converts each l=1/l=2 channel to its irrep norm, then concatenates:

```text
[l0 || norm(l1) || norm(l2)] : [N,384]
  → trainable LayerNorm/MLP fusion
  → X : [N,256]
```

These norms are rotation invariant, so global heads cannot change their
prediction when the same crystal is merely rotated. UMA itself is frozen and
detached; the fusion adapter is trainable.

For `X=[N,256]`:

```text
Xn      = LayerNorm(X) if normalize_input else X
target  = mean(Xn)                                  [1,256]
q       = Wq(target)                                [1,256]
k, v    = Wk(Xn), Wv(Xn)                            [N,256]
a       = softmax(q k^T / sqrt(256))                [1,N]
message = a v                                       [1,256]
delta   = W_update([target || message])             [1,256]
h       = LayerNorm(target + delta)                 [1,256]
mu, logvar = fc_mu(h), fc_logvar(h)                 [1,256]
z       = mu + exp(0.5 logvar) * epsilon            [1,256]
```

Input normalization defaults to false. Irrep fusion, Q/K/V, `W_update`, output
LayerNorm, and latent projections are trainable. Mean attention entropy
`-Σ a log(a)` enters the objective with coefficient 0.1.

## Global heads

The current z in each batch feeds:

- bitwise N logits `[B,ceil(log2(n_max-n_min+1))]`;
- standardized lattice values `[B,6]`;
- composition logits `[M,100]`, after repeating each z exactly true N times.

Supervised losses directly train all three heads. No CDVAE GemNet decoder,
coordinate/type denoising, or property prediction exists in this path.

## Two-phase optimization

Epoch indices 0 through 19 are a global-head warmup. The optimizer contains all
parameters, but CrystalFlow is not called in the training step, receives no
gradients, and remains unchanged. The optimized loss is `L_global`.

Starting at epoch index 20, training calls CrystalFlow with live sources and
optimizes `L_global + lambda_flow * L_flow`. The attention-VAE and global heads
continue training; this is one run, not two separately trained checkpoints.

Validation and test always evaluate the complete joint objective. This keeps
the monitored `val_loss` definition consistent across the phase transition.

## Live CrystalFlow source

Training requires equal source and target node counts, so true N is used only
for tensor sizing. At t=0 the source contains the current lattice-head
prediction, exact hard counts from the current composition prediction, and
uniform random fractional coordinates. At t=1 the target contains the true
lattice, site types, and fractional coordinates; both sides contain true N
nodes.

Composition probabilities are averaged per crystal, multiplied by N, floored,
and remaining atoms are assigned by largest fractional remainder. The result
is exactly N one-based atomic numbers. CrystalFlow then table-encodes each
identity as a 28-D periodic-table vector.

This is the default `type_bridge=hard` baseline. Its flow type gradient stops
at integer apportionment.

For Ablation 1, `type_bridge=soft`, let `E` be the constant `[100,28]`
periodic-table encoding matrix and `p` the predicted composition:

```text
expected_type_feature = p @ E                         [28]
source_type_features  = repeat(expected_type_feature, N)  [N,28]
```

No floor, ranking, or atomic-number indexing is used, so flow type loss
backpropagates into composition logits. Training and generation both use this
soft source representation. It removes arbitrary hard source ordering but does
not guarantee exact integer source or final composition.

The live source is passed directly to `CSPFlow.forward`; no dataset cache is
modified. CrystalFlow performs its usual interpolation and velocity matching:

```text
x(t) = x0 + t(x1 - x0)
v*   = x1 - x0
```

Coordinate displacement uses the wrapped minimum-image difference.

## Loss and gradients

```text
L_total = cN L_N + cL L_lattice + cC L_composition
        + beta L_KL + 0.1 L_attention_entropy
        + lambda_flow (
            cfL L_flow_lattice
          + cfF L_flow_coordinate
          + cfT L_flow_type
          )
```

During warmup one backward pass updates only the global section because flow
parameters have no gradients. During joint training one backward pass and one
optimizer update all trainable parameters.

- UMA receives no gradients.
- Hard bit decoding and largest-remainder type construction receive no
  gradients in the baseline.
- `L_N` and `L_composition` train those global heads.
- In soft-type Ablation 1, `L_flow_type` also trains the composition head
  through the expected 28-D source feature.
- The differentiable predicted lattice lets flow loss train the lattice head,
  compressor, and shared latent path.
- CrystalFlow losses train CSPNet directly.

## De-novo generation

```text
z ~ Normal(0,I)
 → predicted integer N
 → predicted physical lattice
 → exact-N predicted atom identities
 → random fractional coordinates
 → joint checkpoint's CrystalFlow ODE
 → final lattice, identities, coordinates
```

No target structure, target composition, or training histogram N is used.
