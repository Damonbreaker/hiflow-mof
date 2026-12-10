# Pragya experiment suite

The supported experiment matrix has three one-GPU jobs per dataset:

| Dataset | Joint model | Canonical CDVAE | Canonical CrystalFlow (DNG) |
|---|---|---|---|
| Perov-5 | `train_joint_perov_100ep.pbs` | `train_cdvae_perov_100ep.pbs` | `train_crystalflow_perov_100ep.pbs` |
| MP-20 | `train_joint_mp20_100ep.pbs` | `train_cdvae_mp20_100ep.pbs` | `train_crystalflow_mp20_100ep.pbs` |

MPTS-52 mean-pool suite (1000 ep; see [docs/MPTS52_MEAN_POOL_ABLATIONS.md](../docs/MPTS52_MEAN_POOL_ABLATIONS.md)):

| Script | Ablation |
|---|---|
| `train_mpts52_cdvae_uma_mean_ce_1000ep.pbs` | A1: UMA mean pool + paper CE N |
| `train_mpts52_cdvae_uma_mean_bitwise_1000ep.pbs` | A2: UMA mean pool + bitwise N |
| `train_mpts52_joint_mean_soft_1000ep.pbs` | A3-soft: joint mean + soft type (detached) |
| `train_mpts52_joint_mean_blend50_1000ep.pbs` | A3-blend50: joint mean + 50/50 soft/random type |

Submit all: `bash pragya/submit_mpts52_mean_ablations.sh`

CrystalFlow baselines use **DNG** (`model=flow_polar_w_type`, `type_encoding=table`)
so atom types are denoised along with coordinates and lattice — aligned with CDVAE
and the joint model, which also predict composition / atom types. (CSP-only
`flow_polar` is not used in the comparison suite.)

Joint Perov ablations (submit with `bash pragya/submit_joint_perov_ablations.sh`):

| Script | Changes vs default (`β=0.01`, `cost_lattice=10`, `cost_composition=1`) |
|---|---|
| `train_joint_perov_100ep_ablate_beta0.1.pbs` | `β=0.1` |
| `train_joint_perov_100ep_ablate_beta0.1_lattice1.pbs` | `β=0.1`, `cost_lattice=1` |
| `train_joint_perov_100ep_ablate_beta0.1_comp10_lattice1.pbs` | `β=0.1`, `cost_composition=10`, `cost_lattice=1` |
| `train_joint_perov_100ep_ablate_lat5_comp5.pbs` | `cost_lattice=5`, `cost_composition=5` (`β=0.01`) |
| `train_joint_perov_100ep_ablate_comp_dng.pbs` | Composition→hard types as flow t=0; DNG `pred_type` denoise to GT |
| `train_joint_perov_100ep_ablate_comp_mix50_dng.pbs` | Mixed comp/random DNG type bridge (`p=0.5`); weights `0.5·n + 1·lat + 1·comp + 0.1·KL + 0.5·flow_lat + 10·flow_coord + 1·flow_type` |
| `train_joint_perov_100ep_ablate_comp_dng_type_ce.pbs` | Matched comp-DNG plus categorical endpoint type CE and discrete per-step type re-projection |
| `train_joint_perov_100ep_ablate_kl0.5_lat0.5_dng.pbs` | Same DNG bridge; `β=0.5`, global lattice=`0.5`, N/comp=`1`; flow coord=`10`, type=`1`, lattice=`0.5` |
| `train_joint_perov_100ep_ablate_cov.pbs` | CoV + composition→DNG hard bridge; warm-start includes `cost_type=1` |

| `train_joint_perov_100ep_ablate_ewma.pbs` | EMA (arXiv:2211.12999); `λ_k = 1/tilde{L}_k` |
| `train_joint_perov_100ep_ablate_rema.pbs` | REMA (arXiv:2211.12999); `λ_k = r_k / tilde{L}_k` |
| `train_joint_perov_100ep_ablate_dwema.pbs` | DWEMA (arXiv:2211.12999); `λ_k = DWA(r)_k / tilde{L}_k` |

Composition-focused pair (CoV vs composition→DNG):  
`bash pragya/submit_joint_comp_comparison.sh`  
Compare both to default `joint_perov_100ep` (fixed original weights).

`comp_dng_type_ce` keeps the original continuous type-velocity MSE and adds
`cost_type_class=1`: atom-number CE from every interpolated type-flow state.
Its sampler reprojects the categorical endpoint prediction to a discrete atom
type at each ODE step. Monitor `flow_type_accuracy` alongside
`source_formula_accuracy`; velocity MSE alone does not measure endpoint
formula correctness.

Adaptive weighters (`cov` / `ewma`) treat the six terms
`{n, lattice, composition, KLD, flow_coord, flow_lattice}` and log per-term
weights as `w_*`. They warm-start from the original joint costs for 200 steps
(CoV: normalized; EMA family: absolute), then adapt. EMA / REMA / DWEMA track
scalar loss history only (no gradient hooks) and apply Adam-style bias
correction on the EWMA cold start. LDC is not in this suite.

Every job requests `1 GPU + 24 CPUs`. The CPU allocation is used for initial
dataset preprocessing; each model then trains on its own GPU allocation. Submit
the three jobs for a dataset independently:

```bash
bash pragya/submit_comparison_suite.sh perov_5
# or
bash pragya/submit_comparison_suite.sh mp_20
```

This creates concurrent jobs; it does not put three models on one GPU.

All scripts request `walltime=48:00:00` on the `standard` queue (72h requests
are rejected). If you already queued Perov-5 and hit a concurrent GPU limit,
wait for some jobs to finish before submitting MP-20, or submit the failed PBS
files individually with `qsub pragya/train_joint_mp20_100ep.pbs`.

## Required environments

Keep baseline environments separate:

```bash
export JOINT_PYTHON="$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python"
export CDVAE_PYTHON="${CDVAE_PYTHON:-$JOINT_PYTHON}"
# Dedicated CrystalFlow paper env (do NOT point this at the UMA joint python)
export CRYSTALFLOW_PYTHON="$HOME/.conda/envs/crystalflow/bin/python"
export UMA_EMBEDDINGS_ROOT=/path/to/outputs/uma_embeddings
export WANDB_MODE=offline          # recommended on PBS; sync with pragya/wandb_sync.sh
```

On PRAGYA, discover the correct paths:

```bash
bash pragya/verify_baseline_envs.sh
```

`JOINT_PYTHON` needs Lightning, PyG, and this repository installed. A FairChem
checkpoint is only needed for the live-UMA fallback; the supplied joint PBS
jobs validate and use the precomputed `UMA_EMBEDDINGS_ROOT` cache instead. The
two baseline interpreters must have the respective canonical repository
environments installed; do not mix their dependency stacks.

Expected cache layout:

```text
$UMA_EMBEDDINGS_ROOT/perov_5/{train,val,test}_uma_l012.pt
$UMA_EMBEDDINGS_ROOT/mp_20/{train,val,test}_uma_l012.pt
```

If the prior forward pass wrote into `perov_uma_forward/outputs/uma_embeddings`,
set `UMA_EMBEDDINGS_ROOT` to that exact directory rather than relying on the
default `$PIPELINE_ROOT/outputs/uma_embeddings`.

## Shared data and fair comparison

Joint / CDVAE PBS jobs still override `data.root_path` to the shared pipeline CSVs:

```text
$PIPELINE_ROOT/data/perov_5
$PIPELINE_ROOT/data/mp_20
```

CrystalFlow PBS jobs use the **upstream GitHub layout** inside the baseline clone
(no `data.root_path` override):

```text
$PIPELINE_ROOT/baselines/crystalflow/data/{perov_5,mp_20,...}
```

Populate / restore CrystalFlow data with:

```bash
bash pragya/sync_crystalflow_baseline_data.sh
```

Before scheduling, run:

```bash
$JOINT_PYTHON scripts/validation/verify_baseline_splits.py
```

The checker verifies that joint, CDVAE, and CrystalFlow split membership and
order match: Perov-5 `11356/3787/3785`, MP-20 `27136/9047/9046`
(train/val/test).

## Logs and W&B

PBS stdout/stderr logs are written to `pragya/logs/`. Each joint run also
writes:

```text
$HYDRA_JOBS/singlerun/<experiment>/
  run.log
  diffcsp.metrics.log
  hparams.yaml
  lattice_scaler.pt
  *.ckpt
```

Joint terminal output is intentionally compact:

```text
EPOCH 0056 | TRAIN | loss=... | global_loss=... | flow_loss=... | ...
EPOCH 0056 | VAL   | loss=... | global_loss=... | flow_loss=... | ...
```

### WandB plots on Pragya (recommended: offline + sync)

Wandb is wired (`project: uma-crystal-generation`). Ablation PBS jobs set
`logging.wandb.group=ablation-perov5` and a distinct `logging.wandb.name`.

**IITD reality:** setting `WANDB_MODE=online` alone does **not** give compute
nodes internet. Proxy auth is tied to the node IP that ran `iitd-proxy on`;
login-node auth usually does not cover PBS compute hosts. Setting `http_proxy`
in the job is not enough.

**Recommended workflow (reliable near-live curves):**

1. Keep training offline in `.env`:
   ```bash
   export WANDB_MODE=offline
   export WANDB_API_KEY=<your-key>   # still useful for sync/login; never commit
   ```
2. On a login node, keep proxy alive:
   ```bash
   tmux new -s proxy
   iitd-proxy on          # detach with Ctrl-b d
   ```
3. While / after jobs run, sync from another login shell:
   ```bash
   eval "$(iitd-proxy env)"
   bash pragya/wandb_sync.sh
   # near-live:  watch -n 120 'bash pragya/wandb_sync.sh'
   ```

**True online (optional, often fails on compute nodes):** set
`WANDB_MODE=online` + API key. `common_env.sh` loads `pbs_proxy_env.sh` and
probes `https://api.wandb.ai`; if unreachable it **falls back to offline** and
prints a warning so training does not hang.

```bash
"$JOINT_PYTHON" -c "import wandb; print(wandb.__version__)"
```

Raw losses are not comparable across CDVAE, CrystalFlow, and the joint model.
Compare held-out reconstruction and generated-structure validity/novelty with
the canonical evaluation programs on an equal number of samples.

### 5-point reconstruction spot-check (RecEval)

Both CDVAE and CrystalFlow score reconstruction with pymatgen
`StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)` → match rate + RMS
(`RecEval` in `compute_metrics.py`). For a quick qualitative check on the
same 5 Perov-5 test indices:

```bash
# on PRAGYA, pipeline root (after 100-ep ckpts exist) — use a GPU node
qsub pragya/recon_spotcheck_perov5.pbs
# watch:  tail -f pragya/logs/recon_spotcheck_perov5.log
#
# optional path overrides (edit the .pbs, or):
#   qsub -v JOINT_RUN=/abs/path/to/joint-run,CF_RUN=/abs/path/to/cf-dng,CDVAE_RUN=/abs/path/to/cdvae \
#     pragya/recon_spotcheck_perov5.pbs
```

Do **not** run the interactive script on the login node (no GPU; Torch import looks hung).

Writes CIFs + `results.json` under `outputs/spotcheck/perov5/{joint,crystalflow,cdvae}/`
and a printed summary table. This is a sanity check — full-test RecEval /
generation COV still come from the original `evaluate.py` + `compute_metrics.py`.

## Transfer

Sync source, configs, baseline clones, and data; exclude generated artifacts:

```bash
rsync -avz --progress \
  --exclude '__pycache__' \
  --exclude 'hydra/' \
  --exclude 'wandb/' \
  --exclude 'outputs/' \
  --exclude '*.ckpt' \
  /local/uma_aligned_pipeline/ USER@PRAGYA:/remote/uma_aligned_pipeline/
```
