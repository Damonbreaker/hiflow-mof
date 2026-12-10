# Intentional change register

## Joint training

- Added `aligned_pipeline.joint_model.JointUMAGlobalFlow`.
- Replaced two separately trained checkpoints with one Lightning module, one
  backward pass, and one optimizer.
- Added a 20-epoch global-head warmup inside the same run. CrystalFlow training
  begins at epoch index 20 while global-head training continues.
- Removed CDVAE GemNet/Langevin and property objectives from the active joint
  path.
- Added global bitwise-N, standardized-lattice, composition, KL, and attention
  entropy losses to CrystalFlow's lattice/coordinate/type flow losses.
- Use current global predictions in every batch; no precomputed source is used.
- Deprecated the precompute command and made the joint config the default.

## UMA and compressor

- Added frozen FairChem UMA-S-1p2, task ODAC, as the atom encoder.
- Convert each batched crystal to ASE and expose UMA l=0/l=1/l=2 node irreps.
- Reduce l=1 and l=2 channels to rotation-invariant norms, concatenate them
  with l=0 into frozen `[N,384]` descriptors, then train a `384→256` fusion
  adapter before global attention/VAE pooling.
- Add explicit shape checks requiring the 1+3+5 spherical layout; the model
  fails rather than silently discarding l=1/l=2.
- Keep the UMA module external to `state_dict` to avoid checkpoint duplication.
- Added the requested single-query Q/K/V attention, concatenated residual
  update, output LayerNorm, `mu/logvar`, and VAE reparameterization.
- Input LayerNorm is optional and disabled by default.

## Global-to-flow bridges

- Added weighted bitwise BCE N training and bounded integer decode.
- Added exact largest-remainder composition apportionment.
- Added configurable `type_bridge=hard|soft`. The soft Ablation 1 maps global
  composition probabilities to expected 28-D table features, allowing flow
  type gradients to update the composition head.
- Use true N only to size supervised flow source/target tensors.
- Added `source_mode=live` and explicit source lattice/type arguments to
  `CSPFlow.forward`.
- Use CrystalFlow's 28-D periodic-table type encoding.
- Preserve random fractional-coordinate source initialization.
- Keep the lattice source differentiable from the flow loss back to the global
  lattice head.

## Lattice handling

- Fit one six-value training scaler to
  `[lengths/N^(1/3), angles]`.
- Attach standardized lattice targets to each dataset sample.
- Inverse-transform current predictions before constructing physical lattice
  matrices and CrystalFlow polar representations.
- Do not apply the global scaler inside CrystalFlow's physical polar loss.

## Data and crystallography

- Replaced pymatgen CIF parsing/Niggli processing with GEMMI.
- Set Perov-5 `primitive=false`, `use_space_group=false`, and
  `graph_method=none`.
- Added explicit unsupported-path errors rather than silently changing
  crystallographic semantics.

## Runtime and generation

- Migrated run paths to the modern `lightning` namespace.
- Updated modern `torch.load` calls to set `weights_only=False` where object
  caches/scalers are intentionally loaded.
- Rewrote integration generation to load one joint run and call its sampling
  API.
- Retained aligned staged configs only as deprecated provenance.
