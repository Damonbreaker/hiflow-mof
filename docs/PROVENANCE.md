# Source provenance and repository audit

Canonical sources inspected:

- CDVAE: `/media/user/New/Jatin/phd/cdvae`
  (`f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea`)
- CrystalFlow: `/media/user/New/Jatin/phd/crystalflow`
  (`9c25ff0245d787efd87c9d1d797a8968443608cc`)
- intermediate experiments:
  `/media/user/New/Jatin/phd/obj1/cdvae_reproduction`

The canonical directories were not edited.

## Taken from CDVAE

Copied as the complete `cdvae/` Python package:

- VAE/model base, GemNet decoder, Langevin dynamics;
- datasets/datamodule and lattice/property scalers;
- PBC geometry utilities;
- atomic embeddings;
- original evaluation and metrics scripts under `scripts/cdvae/`;
- complete canonical Hydra tree under `conf/cdvae/`;
- Perov-5 CSV files under `data/perov_5/`;
- pretrained property-model assets retained under `cdvae/prop_models/`.

Intentional CDVAE replacements/additions:

- `cdvae/common/data_utils.py`: GEMMI CIF/Niggli path;
- `cdvae/pl_modules/encoder_uma.py`: UMA ODAC + attention readout;
- `cdvae/pl_modules/gnn.py`: DimeNet implementation removed;
- `cdvae/pl_modules/n_predict/`: bitwise integer-N implementation;
- `cdvae/pl_modules/model.py`: bitwise loss/decode, entropy loss, flow-source
  helpers, latent-dimension sampling correction;
- `conf/cdvae/model/vae.yaml`, `model/encoder/uma_odac.yaml`,
  `data/perov.yaml`: research configuration.

## Taken from CrystalFlow

Copied as the complete canonical `diffcsp/` package, not the earlier partial
vendor:

- all flow/diffusion variants;
- CSPNet/GemNet decoders;
- lattice polar representation and ODE solvers;
- type-table encoding;
- symmetry, conditioning, optimal transport, and data modules;
- canonical training/finetuning entrypoints;
- complete canonical Hydra tree under `conf/crystalflow/`;
- all canonical scripts under `scripts/crystalflow/`;
- property models retained under `diffcsp/prop_models/`.

Intentional CrystalFlow changes:

- `diffcsp/common/data_utils.py`: GEMMI path for Perov-5;
- `diffcsp/pl_data/dataset.py`: optional cached CDVAE source fields;
- `diffcsp/pl_modules/flow.py`: aligned training source and warm-start sample
  arguments;
- `diffcsp/run.py`: isolated config root and PyTorch 2.6-safe loading;
- new aligned model/data configs.

## Newly authored here

- `aligned_pipeline/`: cross-model contracts, robust composition
  apportionment, checkpoint loading, CIF writing, shared GEMMI implementation;
- `scripts/integration/precompute_cdvae_sources.py`;
- `scripts/integration/generate.py`;
- aligned smoke tests and all documentation.

## Deliberately not copied

- `.git/` histories from either source repository;
- non-Perov datasets (MP-20, Carbon-24, MPTS-52, CALYPSO, Alex);
- local Conda installations, wheels, caches, Hydra runs, W&B runs, and model
  checkpoints;
- duplicate root assets/figures not required to execute Perov-5;
- experimental folders from `cdvae_reproduction` unrelated to this final
  architecture;
- the earlier partial `crystalflow/` vendor, which omitted `run.py`, several
  flow variants, configs, and other training necessities.

## Removed from the executable CDVAE path

- `conf/cdvae/model/encoder/dimenet.yaml`;
- `conf/cdvae/model/supervise.yaml`, because it depended on the removed
  DimeNet encoder;
- DimeNet++ blocks/imports from `cdvae/pl_modules/gnn.py`.

GemNet remains because it is the CDVAE coordinate/type decoder, not the
replaced encoder.

## Licensing

The upstream license texts are retained separately as:

- `LICENSE-CDVAE`
- `LICENSE-CRYSTALFLOW`

Research code derived from either project should preserve their notices and
cite both upstream papers.
