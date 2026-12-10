# after_break: sequential UMA prior (Part A) + UMA-decoder flow (Part B)

Self-contained: nothing under `aligned_pipeline/`, `conf/` or `pragya/` is
modified. Hydra finds the model configs via `--config-dir after_break/conf`;
Python imports resolve as `after_break.*` with `PYTHONPATH=<pipeline root>`.

| Path | Purpose |
|------|---------|
| `seq_prior.py` | Part A `UMAGlobalPrior`: cached UMA `[N,384]` → mean pool (+ N bits, log N; `encode_num_atoms`) → VAE 384 → bitwise N / lattice / composition |
| `seq_flow.py` | Part B `UMASequentialFlow`: frozen Part A sources → CrystalFlow CFM with live UMA decoder (+ optional REPA loss) |
| `uma_finetune.py` | `FineTunableUMAVelocityDecoder`: last UMA blocks + norm trainable, exposes UMA(x_t) features for REPA |
| `type_align.py`, `coord_init.py` | Slot alignment of predicted types; min-distance random fractional coords |
| `checkpoints.py` | `load_prior_run`, `load_seq_flow_run` (read `hparams.yaml`, best `epoch=*.ckpt`) |
| `conf/model/seq_uma_prior.yaml`, `seq_uma_flow_dng.yaml`, `seq_uma_flow_dng_ft.yaml` | Hydra model configs (Part A; Part B frozen; Part B fine-tuned + REPA) |
| `scripts/check_odac_inputs.py` | Preflight: CSVs, atom-count range, bit width, UMA cache files |
| `scripts/fit_latent_stats.py` | Gaussian over Part A train `mu` → `latent_stats.pt` |
| `scripts/check_prior_samples.py` | Prior samples vs train: N histogram, volume/atom, angles, composition → `prior_sample_check.{json,png}` (run by the Part A job) |
| `scripts/export_prior_structures.py` | Part A starting structures (Part B t=0) as CIFs: prior samples + val reconstructions next to the real crystals (`pragya/export_prior_structures.pbs`) |
| `scripts/generate.py` | Samples, CIFs, CrystalFlow-format `eval_gen.pt` |
| `pragya/*.pbs`, `submit_odac_nle150_seq.sh`, `seq_env.sh` | PRAGYA jobs (qsub from pipeline root) |
| `scripts/check_uma_l1_frame.py` | Fits the (x, y, z) map of UMA's l=1 channels from a rotated crystal, for the Part B vector coord head (`pragya/check_uma_l1_frame.pbs`) |
| `scripts/compute_gen_metrics.py` | GenEval wrapper (allows fewer than 1000 SMACT-valid; SMACT on/off) |
| `scripts/compare_odac_gen_metrics.py` | Side-by-side table of Part B / CrystalFlow / CDVAE metrics JSONs |
| `scripts/diagnose_component_errors.py` | Test/val table: N / lattice / composition (Part A) + coord/lattice/type after Part B ODE |
| `ablation_1_study/` | Staged ablation: \(p(N\mid z)\) → composition+lattice → Part B (3000 ep / ES 50); see its README |
| `pragya/eval_baseline_cf_dng_odac.pbs` | CrystalFlow DNG ODAC: 1000 gen + metrics |
| `pragya/eval_baseline_cdvae_odac.pbs` | Paper CDVAE ODAC: 1000 gen + metrics |
| `tests/smoke_seq_pipeline.py` | CPU smoke test (stub decoder, no FairChem) |

## Inputs (ODAC N≤150)

- Structures: `data/odac_nle150/{train,val,test}.csv` (+ cached `{split}.pt`).
  train 23,674 / val 7,964 / test 7,942; N from 10 to 150 (median ~107).
  Val/test MOFs are disjoint from train (1,212 train MOFs, 404 val, 404 test).
- UMA embeddings: `{train,val,test}_uma_l012.pt` under the first of
  `$SEQ_UMA_EMBEDDINGS_ROOT`, `$UMA_EMBEDDINGS_ROOT`, `outputs/uma_embeddings`,
  `perov_uma_forward/outputs/uma_embeddings` that has all three
  (`odac_nle150/` subfolder), keyed by `material_id`.
- Bitwise N: `n_min=1`, `n_max=150` → 8 unsigned bits (no sign bit).

## Jobs

```bash
bash after_break/pragya/submit_odac_nle150_seq.sh A    # Part A: 1 GPU, ≤1000 ep, ES 50
bash after_break/pragya/submit_odac_nle150_seq.sh B    # Part B: 4 GPU DDP, ≤100 ep, ES 25
bash after_break/pragya/submit_odac_nle150_seq.sh AB   # A, then B if A exits cleanly
```

Both resume from `last.ckpt` when resubmitted after a walltime kill. Logs:
`after_break/logs/odac_nle150_seq_part{A,B}.log`. Run dirs:
`$HYDRA_JOBS/singlerun/odac_nle150-seq-partA-prior` (+ `latent_stats.pt`) and
`$HYDRA_JOBS/singlerun/odac_nle150-seq-partB-{uma-ft-l1,uma-dec}`.

While PRAGYA's `standard` GPU cap (`std_high_gpu_quota`) is full, add
`-q standard_ext` to `qsub`.

### Part B decoder (`PARTB_UMA`)

- `finetune` (default, `seq_uma_flow_dng_ft`): last 2 UMA eSCN blocks + final
  norm trainable at lr 1e-5 (heads at the optimizer lr), frozen for the first
  2 epochs. Train loss adds CrystalREPA (EA-NCE, tau 0.1, weight 1) between a
  projection of UMA(x_t) atom features and the cached clean UMA embeddings;
  `val_loss` (early stopping) is the flow loss only, `repa_loss` is logged.
  UMA activation checkpointing is off in this copy, so memory grows with the
  number of trainable blocks (`PARTB_UMA_BLOCKS`, `PARTB_BATCH`).
  Coordinate velocity: `coord_head: vector`, a gated sum of UMA's raw l=1
  channels (Cartesian, like UMA's force head) mapped to fractional
  coordinates with the inverse cell. The invariant features (l0, |l1|, |l2|)
  have no direction: with the old `scalar` head the ODAC coord loss stayed at
  the predict-zero value 1/12 ≈ 0.0833 (run `uma-ft`). Check the l=1 axis map
  once with `qsub after_break/pragya/check_uma_l1_frame.pbs`
  (`after_break/logs/uma_l1_frame.log`) and set `l1_axis_order` /
  `l1_axis_sign` in `seq_uma_flow_dng_ft.yaml` if it is not the identity.
- `frozen` (`seq_uma_flow_dng`): original frozen-UMA decoder (shared
  `UMAVelocityDecoder`, scalar coord head, same limitation).

Short real-UMA test before the 48 h job (separate run dir, 1 GPU):

```bash
source pragya/common_env.sh >/dev/null
qsub -N seqB_smoke -o after_break/logs/seqB_smoke.log -l walltime=01:00:00 \
  -l select=1:ncpus=8:ngpus=1 \
  -v NGPUS=1,SEQ_PARTB_RUN_DIR=$HYDRA_JOBS/singlerun/seqB-ft-smoke,PARTB_EXTRA="+train.pl_trainer.limit_train_batches=20 +train.pl_trainer.limit_val_batches=5 +train.pl_trainer.limit_test_batches=2 train.pl_trainer.max_epochs=2 data.train_max_epochs=2 model.uma_freeze_epochs=1" \
  after_break/pragya/train_odac_nle150_seq_partB.pbs
```

Prior check (also run at the end of the Part A job; reports the atom-count
decoders and a `composition_min_quota` sweep):

```bash
qsub after_break/pragya/check_prior_samples.pbs
```

Part A decoding is set by `n_decode` (default `range_mode`: most likely N in
[n_min, n_max]), one metal per crystal from the `*_metal_topk` most likely
metals (`*_metal_mode`: `top1` = most likely, `sample` = drawn in proportion)
and `composition_min_quota` (1.5: then drop elements with p*N below it).
Generation (sampled z) uses `composition_metal_*` (sample, top 3); Part B
training sources (z of the real crystal) use `posterior_metal_*` (top1, top 1). Both only affect sampling, so they can be changed without
retraining; Part B reads them from the Part A `hparams.yaml` (code defaults if
absent).

Generation (1 GPU PBS; default 1000 samples → `$SEQ_PARTB_RUN_DIR/generated_aggregate/`):

```bash
qsub after_break/pragya/generate_seq_partB.pbs
# optional: qsub -v GEN_NUM=100,GEN_BATCH=4,GEN_EXTRA="--label smoke" ...
```

Or on a GPU node directly:

```bash
"$JOINT_PYTHON" after_break/scripts/generate.py \
  --run-dir "$SEQ_PARTB_RUN_DIR" \
  --num-samples 1000 --batch-size 8 --prior aggregate
```

Gen metrics (CrystalFlow GenEval vs ODAC test CSV →
`generated_aggregate/eval_metrics.json` + `eval_metrics_ignore_smact.json`).
Uses `after_break/scripts/compute_gen_metrics.py` so fewer than 1000
SMACT-valid samples still score (paper script aborted at 165/1000 on ODAC):

```bash
qsub after_break/pragya/eval_seq_partB_gen.pbs
```

Component error table on test (N / lattice / composition / coords):

```bash
qsub after_break/pragya/diagnose_component_errors.pbs
# full Part B ODE over all test batches (slow):
# qsub -v DIAG_PARTB_BATCHES=0 after_break/pragya/diagnose_component_errors.pbs
```

Writes `$SEQ_PARTB_RUN_DIR/component_errors_test.json`.

### Baseline compare (same 1000-sample GenEval, after CDVAE / CF DNG finish)

```bash
# CrystalFlow DNG → .../DNG-odac_nle150/eval_metrics_cmp1000*.json
qsub -v METRICS_PYTHON=$HOME/.conda/envs/crystalflow/bin/python \
  after_break/pragya/eval_baseline_cf_dng_odac.pbs

# Paper CDVAE (default run dir under odac25_uma/cdvae_mp20_paper; override CDVAE_ODAC=)
qsub -v METRICS_PYTHON=$HOME/.conda/envs/crystalflow/bin/python \
  after_break/pragya/eval_baseline_cdvae_odac.pbs

# Side-by-side table (on login or workstation once JSONs exist)
python after_break/scripts/compare_odac_gen_metrics.py \
  --seq  $SEQ_PARTB_RUN_DIR/generated_aggregate/eval_metrics.json \
  --cf   baselines/crystalflow/hydra/singlerun/DNG-odac_nle150/eval_metrics_cmp1000.json \
  --cdvae $HOME/~scratch/Jatin/Proj1/odac25_uma/cdvae_mp20_paper/outputs/hydra_jobs/singlerun/2026-09-01/odac_nle150_max150/eval_metrics_cmp1000.json
```

`METRICS_ONLY=1` skips generation if `eval_gen_cmp1000.pt` is already there.

Smoke tests (CPU, no FairChem):

```bash
PROJECT_ROOT=$PWD PYTHONPATH=$PWD python after_break/tests/smoke_seq_pipeline.py
PROJECT_ROOT=$PWD PYTHONPATH=$PWD python after_break/tests/smoke_uma_finetune.py
```
