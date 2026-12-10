# Canonical baseline reproductions

This directory contains unmodified shallow clones of the canonical sources:

| Baseline | Repository | Pinned revision |
|---|---|---|
| CDVAE | `https://github.com/txie-93/cdvae` | `f857f598d6f6cca5dc1ea0582d228f12dcc2c2ea` |
| CrystalFlow | `https://github.com/ixsluo/CrystalFlow` | `9c25ff0245d787efd87c9d1d797a8968443608cc` |

The PBS launchers deliberately point both baseline repositories at the shared
CSV files in `../../data/{perov_5,mp_20}`. This prevents the clones' bundled
CSV copies from silently defining a different comparison dataset.

`scripts/validation/verify_baseline_splits.py` has verified that the current
joint, CDVAE, and CrystalFlow CSVs contain identical `material_id` sequences:

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| Perov-5 | 11,356 | 3,787 | 3,785 |
| MP-20 | 27,136 | 9,047 | 9,046 |

CSV byte hashes differ because their serialized content differs, but split
membership and ordering are identical. The launchers still force the shared
joint CSV paths for a reproducible common input.

Use isolated environments for the two baselines. CDVAE and CrystalFlow have
their own dependency pins and should not be installed into the UMA/FairChem
joint environment.

The losses of the three models are not numerically comparable: their
architectures and objectives differ. Compare held-out reconstruction/generation
metrics using the respective canonical evaluation scripts, plus common
structure-validity metrics computed on equally sized generated sets.
