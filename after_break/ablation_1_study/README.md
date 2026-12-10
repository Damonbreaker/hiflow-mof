# Ablation-1 study: staged \(p(N\mid z)\) → props → Part B flow

Self-contained under `after_break/ablation_1_study/`. Reuses `after_break.seq_prior` /
`seq_flow` / UMA FT Part B; does **not** overwrite the main `odac_nle150-seq-*` runs.

| Stage | What | Config | Run dir (default) |
|-------|------|--------|-------------------|
| **1** | Learn \(p(N\mid z)\) only; `encode_num_atoms=false`; `cost_natom=10`, lattice/comp=0; gen `n_decode=sample` | `conf/model/ab1_stage1_n.yaml` | `$HYDRA_JOBS/singlerun/ablation_1_study/stage1_n` |
| **1h** | Same as 1 but **hierarchical N**: CE over bins of 50 (`[1,50]/[51,100]/[101,150]`) + bitwise residual in-bin | `ab1_stage1_n_hier.yaml` | `.../stage1_n_hier` |
| **2** | Warm-start Stage 1; **freeze N head**; train composition (1.0) + lattice (0.3) | `ab1_stage2_props.yaml` | `.../stage2_props` |
| **3** | Part B CFM (UMA FT + REPA + vector coords); prior = Stage 2 | `seq_uma_flow_dng_ft` | `.../stage3_flow_uma-ft-l1` |

All stages: **max_epochs=3000**, **early_stopping_patience=50** on `val_loss`.
Resubmit the same PBS after a 48 h walltime kill to resume `last.ckpt`.

Gen path: sample \(z\) → **sample** \(N\sim p(N\mid z)\) → composition + lattice with that \(N\) fixed → Part B ODE.

---

## 1. Sync to PRAGYA (from your workstation)

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline

REMOTE=chz258281@pragya.iitd.ac.in
ROOT=~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline

scp after_break/seq_prior.py \
  "$REMOTE:$ROOT/after_break/seq_prior.py"

scp -r after_break/ablation_1_study \
  "$REMOTE:$ROOT/after_break/"

scp after_break/conf/model/ab1_stage1_n.yaml \
    after_break/conf/model/ab1_stage2_props.yaml \
  "$REMOTE:$ROOT/after_break/conf/model/"

# Hierarchical Stage-1 (category bins of 50 + bitwise residual):
scp after_break/seq_prior.py "$REMOTE:$ROOT/after_break/seq_prior.py"
scp after_break/conf/model/ab1_stage1_n_hier.yaml \
  "$REMOTE:$ROOT/after_break/conf/model/"
scp -r after_break/ablation_1_study "$REMOTE:$ROOT/after_break/"
# then: bash after_break/ablation_1_study/pragya/submit.sh 1h
```

---

## 2. On PRAGYA — submit

```bash
cd ~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline

# Hierarchical path (cat+bitwise Stage 1 → props → Part B). Use this for the new try.
bash after_break/ablation_1_study/pragya/submit.sh 1h23

# Flat path (original Stage 1 → props → Part B)
bash after_break/ablation_1_study/pragya/submit.sh 123

# `1h` alone = Stage 1 hier ONLY — does not compare and does not start 2/3
# bash after_break/ablation_1_study/pragya/submit.sh 1h

# After Stage 3:
bash after_break/ablation_1_study/pragya/submit.sh gen
ABL1_N_MODE=hier bash after_break/ablation_1_study/pragya/submit.sh gen
```

Compare flat vs hier later from the two Stage-1 run dirs / logs (not automatic).

Direct `qsub` (same as submit.sh):

```bash
qsub after_break/ablation_1_study/pragya/train_stage1.pbs
qsub after_break/ablation_1_study/pragya/train_stage2.pbs
qsub after_break/ablation_1_study/pragya/train_stage3.pbs
qsub after_break/ablation_1_study/pragya/generate.pbs
```

Walltime resume (same command again):

```bash
qsub after_break/ablation_1_study/pragya/train_stage1.pbs   # resumes last.ckpt
```

Single-GPU Part B / smaller batch if OOM:

```bash
qsub -l select=1:ncpus=8:ngpus=1 -v NGPUS=1,PARTB_BATCH=2 \
  after_break/ablation_1_study/pragya/train_stage3.pbs
```

---

## 3. Logs & checkpoints

| Item | Path |
|------|------|
| Stage 1 log | `after_break/ablation_1_study/logs/stage1_n.log` |
| Stage 2 log | `.../logs/stage2_props.log` |
| Stage 3 log | `.../logs/stage3_flow.log` |
| Gen log | `.../logs/generate.log` |
| Checkpoints | `$HYDRA_JOBS/singlerun/ablation_1_study/stage{1_n,2_props,3_flow_uma-ft-l1}/` |

```bash
grep EPOCH after_break/ablation_1_study/logs/stage1_n.log | tail
grep -E 'EarlyStopping|done' after_break/ablation_1_study/logs/stage1_n.log | tail
```

---

## 4. Design notes

- **No N leak:** Stage 1/2 set `encode_num_atoms=false` (no log-N / N-bits on the encoder).
- **Stage 2 init:** first launch sets `ABL1_LOAD_INIT=1` + `JOINT_FORCE_NEW_RUN=1` and loads Stage-1 `epoch=*.ckpt`. Later resumes use `last.ckpt` only (init not reapplied).
- **Part B train** still uses **true N** (CFM needs matching atom counts). Only **generation** samples \(N\sim p(N\mid z)\).
- Main sequential runs (`odac_nle150-seq-partA-prior`, `...-partB-uma-ft-l1`) are untouched.
