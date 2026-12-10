# Executable joint pipeline

This document describes the code selected by
`conf/crystalflow/model/joint_uma_global_flow.yaml`. It supersedes older
references to a 256-dimensional fusion, type bridges, and a flow warmup.

## Training objective

Every epoch optimizes both branches:

\[
L = L_\mathrm{global} + \lambda_\mathrm{flow} L_\mathrm{flow},
\qquad \lambda_\mathrm{flow}=1.
\]

The UMA backbone is frozen. The attention-VAE compressor, the three global
heads, the lattice bridge, the `z` conditioning adapters, and CSPNet are
trainable.

## Batch shapes

For a PyG batch with \(B\) structures and \(N=\sum_iN_i\) atoms:

| Tensor | Shape | Representation |
|---|---:|---|
| `atom_types` | `[N]` | integer atomic numbers 1--100 |
| `frac_coords` | `[N,3]` | fractional coordinates |
| `num_atoms` | `[B]` | atoms per structure |
| `batch` | `[N]` | atom-to-structure index |
| `scaled_lattice` | `[B,6]` | global-head lattice target |
| `lattice_polar` | `[B,6]` | physical CrystalFlow lattice target |

Frozen UMA produces `[N_i,384]` per structure: 128 l=0 channels, 128 l=1
channel norms, and 128 l=2 channel norms. The trainer can either compute those
features live or read `uma_node_features [N,384]` from a validated cache keyed
by `material_id`. The Pragya joint jobs use the cache. The attention-VAE returns
`z`, `mu`, and `logvar`, each `[B,384]`.

## Global heads

All heads consume `z [B,384]` and have an internal width of 384:

| Head | Output | Target / loss |
|---|---|---|
| bitwise N | `[B,n_bits]` | Maat--Bloem bitwise NLL |
| lattice | `[B,6]` | MSE to `scaled_lattice` |
| composition | `[N,100]` | CE to `atom_types - 1` |

\[
L_\mathrm{global} =
1L_N + 10L_\mathrm{lattice} + 1L_\mathrm{composition}
+ 0.01L_\mathrm{KL}.
\]

Attention entropy is logged but is not an objective term.

## Lattice representations

The global head and flow intentionally use different spaces.

1. The global target is `[lengths / N^(1/3), angles]`, standardized with a
   train-split `StandardScaler`.
2. The global lattice head predicts this standardized `[B,6]` target.
3. The bridge applies inverse scaling, restores lengths with \(N^{1/3}\),
   constructs a physical lattice matrix, and polar-decomposes it.
4. CrystalFlow consumes that physical polar `[B,6]` as its t=0 lattice.

CrystalFlow does **not** apply a second StandardScaler to lattices.

## CSP flow training

The joint model supplies:

* `source_lattice_polar [B,6]` from the global lattice head;
* `source_cemb=z [B,384]`;
* no predicted atom types.

For each batch, CrystalFlow samples time `t [B]`. It uses random fractional
coordinates at t=0 and ground-truth coordinates at t=1. For lattice it uses
the bridged head prediction at t=0 and `batch.lattice_polar` at t=1. Types are
fixed to ground-truth `batch.atom_types`, because this is CSP mode
(`pred_type: false`).

The velocity targets are:

\[
u_l=l_1-l_0,\qquad
u_f=\operatorname{MIC}(f_1-f_0).
\]

CSPNet predicts `pred_l [B,6]` and `pred_f [N,3]`, with:

\[
L_\mathrm{flow}=1\,\mathrm{MSE}(pred_l,u_l)
 +10\,\mathrm{MSE}(pred_f,u_f).
\]

At every one of six CSPNet message-passing layers, `z [B,384]` is projected
by a layer-specific adapter `384→512→512`, broadcast across the atoms of each
structure, and added to `[N,512]` node features. Node features begin with an
atom-type embedding plus the `[B,256]` time embedding; graph edges are rebuilt
from the current coordinates and lattice.

## Gradient paths

`L_flow` updates CSPNet, the z-to-CSPNet adapters, the attention-VAE compressor,
and the lattice head through the differentiable lattice bridge. It does not
update the frozen UMA backbone. The composition head receives its gradient only
from composition cross-entropy because atom types are ground truth during CSP
training.

## De-novo inference

`JointUMAGlobalFlow.sample()`:

1. samples `z ~ N(0,I)` with shape `[B,384]`;
2. predicts integer N, standardized lattice, and composition logits;
3. converts logits `[N,100]` to probabilities, allocates exact element counts
   using largest remainder, and creates `atom_types [N]`;
4. bridges the lattice prediction to initial physical polar lattice;
5. starts fractional coordinates randomly and integrates the conditioned flow
   for the requested ODE steps while keeping predicted atom types fixed.

The resulting structure contains predicted lattice, fractional coordinates,
and predicted fixed composition. Because training conditions on real latent
posteriors while de-novo inference samples the prior, evaluate generation
quality empirically; the KL coefficient is a regularizer, not a proof of
perfect prior matching.
