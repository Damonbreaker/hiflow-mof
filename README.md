# UMA-aligned CrystalFlow CSP

The active model jointly trains a frozen UMA encoder, a 384-D attention-VAE
structure latent, global N/lattice/composition heads, and CrystalFlow CSPNet.
The executable specification is [docs/JOINT_TRAINING.md](docs/JOINT_TRAINING.md).

```text
crystal → frozen UMA → [N,384] invariant atom features
        → attention-VAE → z [B,384]
        ├─ N / lattice / composition global heads
        └─ CSPNet condition (z → cemb bias)

global lattice → physical polar bridge → CrystalFlow lattice t=0
random fractional coords → CrystalFlow → final fractional coords
```

## Current model contract

- UMA is frozen. The trainer supports either live inference or validated cached
  `[N,384]` features; the Pragya launchers use the latter.
- `z`, global head hidden layers, and flow `cemb` are 384-D.
- CSP mode fixes atom types. Training uses ground-truth types; de-novo
  inference predicts N and composition, converts composition logits to exact
  atom counts, then supplies those fixed predicted types to CSPNet.
- The global lattice head is standardized; CrystalFlow lattice is physical
  polar space. The lattice bridge performs inverse scaling and conversion.
- Global and flow losses are optimized together from epoch 0.

No hard/soft type bridge, type-flow loss, or global-only warmup is active.

## Run joint training

```bash
python diffcsp/run.py \
  data=perov_5_joint \
  model=joint_uma_global_flow \
  expname=joint-perov5-100ep
```

Set `WANDB_MODE=online` for live W&B charts (default) or `WANDB_MODE=offline`
for local runs. The terminal and `metrics.log` receive one compact training
line and one validation line per epoch; all epoch metrics also appear in W&B.

## Generate

```bash
python scripts/joint/generate.py \
  --run-dir hydra/singlerun/joint-perov5-100ep \
  --num-samples 100 \
  --ode-steps 100 \
  --output-dir outputs/joint-perov5
```

## Fair baseline reproductions

Canonical CDVAE and CrystalFlow clones are vendored under `baselines/` at
pinned revisions. The cluster launchers use the same shared Perov-5 or MP-20
CSV files for all three models:

```bash
python scripts/validation/verify_baseline_splits.py
bash pragya/submit_comparison_suite.sh perov_5
bash pragya/submit_comparison_suite.sh mp_20
```

See [baselines/README.md](baselines/README.md) and
[pragya/README.md](pragya/README.md) for environments, resources, and metric
comparison guidance.

## Layout

```text
aligned_pipeline/    joint module, VAE compressor, lattice bridge, reporting
conf/crystalflow/    active Hydra model/data/training configuration
diffcsp/             joint CrystalFlow implementation
scripts/joint/       joint inference
scripts/validation/  data-split verification
baselines/           pinned canonical CDVAE and CrystalFlow clones
pragya/              PBS launchers for joint and baseline runs
docs/                executable design notes
```
