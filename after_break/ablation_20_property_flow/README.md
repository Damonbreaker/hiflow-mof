# Ablation 20 - property-conditioned, retrieval-anchored flow with classifier-free guidance

**Success metric:** on unseen parents, fraction of queries where the selected
generated crystal is closer to target uptake `y*` than the retrieved neighbour
(`frac_flow_beats_retrieval_sur` / `_label` in `score_generated.py`). Must be
clearly **> 0.5** or the run is still retrieval.

**Local finding (see `results/README.md`):** property-nearest neighbours already
match H₂O/CO₂ uptake for ~93–98% of unseen queries (`|Δy|≤0.1` in log1p), so
there is almost no headroom to beat the neighbour on `y`. The run that can:
**DFT-energy nearest start** (`retrieval_energy` on queries +
`ABL20_RETRIEVAL_CLOUD`) **+ condition flow on uptake** — H₂O first
(`ABL20_PROP=h2o_up_mean ABL20_FD=1`).

Ablation 7 conditions on total DFT energy. For ODAC that number is 99.85%
composition (a linear fit on element counts explains it), so "energy
targeting" mostly asks the model for a formula. Ablation 20 swaps the scalar for
a per-MOF property that composition does not explain, and adds the pieces the
CSP/generation papers use around a condition:

| Piece | Source of the idea | Where |
|---|---|---|
| Property label = CO2 / H2O GCMC uptake or adsorption energy | ODAC25 raw LMDBs | `build_property_labels.py` |
| Condition via 50 Gaussians of standardized y (unchanged stack) | CrystalFlow | `make_property_dataset.py` (carrier column `y/natoms`) |
| Classifier-free guidance on the property slice | MatterGen (gamma=2), uFlowCSP (1.5) | `seq_flow.py` (`cond_dropout`), `flow.py` (`source_cemb_null`), `--guidance-scale` |
| Surrogate property predictor to score / select candidates | Con-CDVAE, MatterGen | Ablation 18 critic, retargeted (`ab20_critic.yaml`), `score_generated.py` |
| Retrieval-only baseline reported next to retrieval+flow | CSP benchmark (templates are strong) | `score_generated.py`, `summarize_ablation20.py` |
| Parent-family stratification + family-disjoint training | prototype-dependence benchmark | `families.py`, `audit_parent_leakage.py`, `ABL20_FD=1` |

Uptake labels are log1p-transformed (`--transform auto`; raw max is 12 mmol/g against a median of 1), so
all errors below are in log1p(mmol/g). Query = (property y, atom budget N). An intensive property says nothing about
cell size, so neighbours are the k nearest-y train crystals from k different
parents with `|N - N_query| <= n_tol`; the k neighbours are the flow starts.

## Measured facts (local, no GPU)

* 33% of test MOFs (133/404) and 37% of val MOFs have a parent that also has a
  MOF in train (`labels/parent_audit.json`). A random MOF-level split therefore
  leaks families; every Ablation 20 table is split into seen / unseen parent.
* Composition explains little of the GCMC labels. Ridge on element fractions +
  N + MOF type, parent-grouped 5-fold CV (partial scan, GCMC only, 1.3k MOFs
  with labels): CO2 uptake (mean over 5-50 kPa) R^2 = 0.27, H2O uptake R^2 =
  0.04, against R^2 = 0.9985 for total energy. So the conditioning signal is
  structural, not "give me a formula". GCMC coverage: 818/1212 train MOFs have
  a CO2 label (67%).
* Default property is now `h2o_up_mean` with `ABL20_FD=1` (weakest composition
  prior). `co2_up_mean` is the follow-up. Adsorption-energy labels land after
  the adsorbate scan finishes.
* Quick local probes: `retrieval_property_baseline.py` (property vs energy start)
  and `train_uptake_surrogate.py` (composition+N ranking head, no GPU).

## Step 0 - labels, local machine (resumable, ~1 h on a spinning disk)

```bash
cd <pipeline root>
bash after_break/ablation_20_property_flow/labels/run_local_labels.sh   # WORKERS=5 default
# -> labels/mof_labels.csv, labels/label_coverage.json
python after_break/ablation_20_property_flow/audit_parent_leakage.py \
    --frames <Nle150>/all_frames.csv --out labels/parent_audit.json
python after_break/ablation_20_property_flow/label_probe.py \
    --frames <Nle150>/all_frames.csv --labels labels/mof_labels.csv \
    --out labels/label_probe.json
```

`label_probe.py` is the go / no-go: a label that composition already predicts
(grouped-CV R^2 near 1) is "energy again"; pick the label where `comp` is weak.
Needs `lmdb orjson ase numpy pandas` (no torch). Reading of the GCMC file name:
`mol0.00` = pure CO2, `mol-1.00` = pure H2O (from nco2/nh2o counts). Confirm in
the ODAC25 documentation before quoting numbers.

## Step 1 - ship to the cluster

```bash
# from the local pipeline root
rsync -av --exclude '__pycache__' --exclude 'labels/scan_cache' \
  after_break/ablation_20_property_flow after_break/conf after_break/scripts \
  after_break/seq_flow.py after_break/structure_critic.py after_break/property_cloud.py \
  <user>@<cluster>:<pipeline root>/after_break/        # see RUNBOOK commands in chat for exact paths
rsync -av diffcsp/pl_modules/flow.py <user>@<cluster>:<pipeline root>/diffcsp/pl_modules/
```

## Step 2 - everything else on PRAGYA

```bash
cd <pipeline root>
# one property, whole chain with PBS dependencies:
ABL20_PROP=co2_up_mean CRITIC_BACKBONES="escn" \
  bash after_break/ablation_20_property_flow/pragya/submit.sh all
# or stage by stage: prep | stage2 | critic | stage3 | gen | score | relax
```

Stage 2 and Stage 3 resume from `last.ckpt` if a walltime kill happens:
resubmit that stage (`submit.sh stage3`), then `gen` / `score`.

Family-disjoint run (unseen-prototype test; separate data root and runs):
`ABL20_FD=1 ABL20_PROP=co2_up_mean bash .../submit.sh all`.

## Outputs

* `$HYDRA_JOBS/singlerun/ablation_20_<prop>/stage3_flow/gen_g<gamma>/` with
  `eval_gen.pt`, `queries.json`, `eval_metrics*.json`, `scores.json`.
* `after_break/ablation_20_property_flow/results_<prop>.md`: retrieval-only vs
  retrieval+flow for gamma in `ABL20_GAMMAS`, split by seen / unseen parent.

## How to read the table

* `retrieval only (label gap)`: what copying the nearest-y neighbour promises.
* `retrieval only (surrogate view)` vs `retrieval + flow`: if the flow's
  surrogate error is lower, the property condition moves structures toward the
  target beyond copying. If it is not, report that: it is the CSP-benchmark
  finding for this task.
* gamma=1.0 is plain conditional sampling; compare gamma 1.5-3 against it.
* "best of k" rows use the selector surrogate; score with a second backbone
  (`ABL20_EVAL_BACKBONE`) to avoid scoring with the model that selected.
* `flow shift` is the mean minimum-image fractional displacement from the
  neighbour start (0 = identical to retrieval).

## Backbones

* Generator decoder: UMA-S with the last two blocks trainable + REPA (the
  Ablation 7 Stage 3 setup, `PARTB_UMA_BLOCKS=2`).
* Surrogate (critic): `escn` (default, batch 1), `mace` (dense, ~4.7M params,
  batch 8, fastest), `uma` (all weights trainable, batch 1). Pick by
  `val_property_mae`. MACE and UMA share `JOINT_PYTHON`, so that pair can be
  used as selector + independent evaluator in one `score` job.

## Caveats

* Labels come from GCMC / DFT on the parent frames; the surrogate is trained on
  the same labels, so it is a proxy, not ground truth. `relax.pbs` plus a few
  UMA adsorbate calculations are the spot check.
* Stage 1 (`ablation_1_study/stage1_n`) must already exist on the cluster; it
  is the frozen N head both Ablation 7 and 20 warm-start from.
* Unlabeled train MOFs (`ABL20_MISSING=null`, default) stay in training with
  the property slice always nulled; `drop` removes them.
