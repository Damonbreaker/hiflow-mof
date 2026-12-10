# PRAGYA copy + run commands (priority ablations + prior jobs)

Replace nothing if your paths match. PC → cluster user: `chz258281`.

```bash
# ===== paths =====
PC=/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE='chz258281@pragya.iitd.ac.in'
PIPE_R='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'
CF_R='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline/baselines/crystalflow'
```

---

## A) Sync code from PC (run on your laptop)

```bash
# core after_break code + new ablations
rsync -avP \
  --include='after_break/***' \
  --exclude='after_break/**/logs/**' \
  --exclude='after_break/**/structure_views/**' \
  "$PC/after_break/" \
  "$REMOTE:$PIPE_R/after_break/"

# CrystalFlow eval script patch (small B / 10k) if you edited it locally
scp "$PC/baselines/crystalflow/pragya/eval_dng_odac_nle150.sh" \
  "$REMOTE:$CF_R/pragya/eval_dng_odac_nle150.sh"
scp "$PC/baselines/crystalflow/scripts/generation.py" \
  "$REMOTE:$CF_R/scripts/generation.py"
```

Or a smaller sync of just the new pieces:

```bash
scp -r \
  "$PC/after_break/ablation_15_joint" \
  "$PC/after_break/ablation_16_lora_uma" \
  "$PC/after_break/ablation_16_joint" \
  "$PC/after_break/ablation_17_nequip" \
  "$PC/after_break/ablation_17_joint" \
  "$PC/after_break/ablation_18_structure_critic" \
  "$PC/after_break/lora_utils.py" \
  "$PC/after_break/structure_critic.py" \
  "$PC/after_break/PRAGYA_COMMANDS.md" \
  "$REMOTE:$PIPE_R/after_break/"

# conf models go under after_break/conf/model/
scp \
  "$PC/after_break/conf/model/ab15_joint_escn.yaml" \
  "$PC/after_break/conf/model/ab16_lora_uma_stage2.yaml" \
  "$PC/after_break/conf/model/ab16_joint_lora.yaml" \
  "$PC/after_break/conf/model/ab17_nequip_stage2.yaml" \
  "$PC/after_break/conf/model/ab17_joint_nequip.yaml" \
  "$REMOTE:$PIPE_R/after_break/conf/model/"
scp \
  "$PC/after_break/trainable_mpnn.py" \
  "$PC/after_break/mpnn_prior.py" \
  "$PC/after_break/seq_flow.py" \
  "$PC/after_break/checkpoints.py" \
  "$PC/after_break/lora_utils.py" \
  "$REMOTE:$PIPE_R/after_break/"
```

---

## B) On PRAGYA — one-time setup

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
chmod +x after_break/ablation_15_joint/pragya/*.sh \
         after_break/ablation_16_lora_uma/pragya/*.sh \
         after_break/ablation_16_joint/pragya/*.sh \
         after_break/ablation_17_nequip/pragya/*.sh \
         after_break/ablation_17_joint/pragya/*.sh
mkdir -p after_break/ablation_15_joint/logs \
         after_break/ablation_16_lora_uma/logs \
         after_break/ablation_16_joint/logs \
         after_break/ablation_17_nequip/logs \
         after_break/ablation_17_joint/logs
```

---

## C00b) Ablation 19 — full gated path (see `ablation_19_RUNBOOK.md`)

```bash
# sync from PC
scp -r "$PC/after_break/ablation_19d_atomflow/pragya" "$REMOTE:$PIPE_R/after_break/ablation_19d_atomflow/"
scp "$PC/after_break/ablation_19_RUNBOOK.md" "$REMOTE:$PIPE_R/after_break/"
scp "$PC/after_break/scripts/generate_bb_energy_flow.py" \
  "$PC/after_break/scripts/prep_mofid_odac.py" \
  "$PC/after_break/scripts/build_bb_energy_index.py" \
  "$PC/after_break/scripts/bridge_bb_energy_sample.py" \
  "$REMOTE:$PIPE_R/after_break/scripts/"

# on PRAGYA — runnable climax (BB → our Stage-3 atom flow)
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
chmod +x after_break/ablation_19d_atomflow/pragya/*.sh
# gate: index n≈23674 (else: submit.sh all_runnable)
# preferred: PBS afterok chain flow → geneval
bash after_break/ablation_19d_atomflow/pragya/submit.sh flow_then_geneval
qstat -u "$USER" | grep ab19d
# AtomMOF DiT (optional SI): after_break/ablation_19d_atomflow/pragya/atommof_phase3b.md
```

## C00) Ablation 19 — AtomMOF-inspired steer + critic rank (19a–c)

```bash
# sync
scp -r "$PC/after_break/ablation_19_atommof_bb" \
  "$REMOTE:$PIPE_R/after_break/"
scp "$PC/after_break/scripts/analyze_bb_overlap.py" \
  "$PC/after_break/scripts/steer_neighbor_to_energy.py" \
  "$PC/after_break/scripts/rank_by_property_critic.py" \
  "$REMOTE:$PIPE_R/after_break/scripts/"

cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
chmod +x after_break/ablation_19_atommof_bb/pragya/*.sh
# 19a overlap study + 19b steer (19c ranks if ab18 critic exists)
bash after_break/ablation_19_atommof_bb/pragya/submit.sh both
# or: analyze | steer
qstat -u "$USER" | grep ab19
```

Prefer running **Ablation 18** first so steer/rank use the real critic instead of the N+volume proxy.

## C0) Ablation 18 — structure critic (eSCN default)

Full-structure MPNN predicts N + composition + lattice + energy; rank gens by `|Ê−e_query|` (no true CIF).

**Fix (2026-11-14):** critic head trains on **standardized** `energy_total` (raw-eV MSE was skipping every batch → no `val_loss` → crash). Sync `structure_critic.py` + `ab18_structure_critic.yaml` before resubmitting.

```bash
# --- sync from PC ---
scp "$PC/after_break/structure_critic.py" \
  "$REMOTE:$PIPE_R/after_break/"
scp "$PC/after_break/conf/model/ab18_structure_critic.yaml" \
  "$REMOTE:$PIPE_R/after_break/conf/model/"
scp "$PC/after_break/ablation_18_structure_critic/pragya/submit.sh" \
  "$REMOTE:$PIPE_R/after_break/ablation_18_structure_critic/pragya/"

# --- on PRAGYA: fresh train (failed run left no last.ckpt) ---
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
chmod +x after_break/ablation_18_structure_critic/pragya/*.sh
# submit.sh defaults ESCN_CHECKPOINT=$PIPE/checkpoints/odac_mpnn/eSCN-S2EF-ODAC.pt
FORCE=1 bash after_break/ablation_18_structure_critic/pragya/submit.sh
qstat -u "$USER" | grep ab18
# healthy: Epoch lines + train_loss / val_loss / property_mae (eV), not only *_nonfinite_skipped
grep -E 'Epoch|val_loss|property_mae|Misconfiguration|Error' \
  after_break/ablation_18_structure_critic/logs/stage2.log | tail -n 40
ls hydra/singlerun/ablation_18_structure_critic/escn_critic/*.ckpt
```

## C) Priority options 1 / 2 / 3 (submit)

### 1) eSCN joint + attn pool (full grads)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
# optional: stop further eSCN stage2 resumes first
# qdel <ab15e_s2_jobid>

# eSCN prior + UMA flow in ONE process (JOINT_PYTHON + fairchem1 dual bootstrap)
bash after_break/ablation_15_joint/pragya/submit.sh
qstat -u "$USER" | grep ab15j
tail -f after_break/ablation_15_joint/logs/joint_escn.log
# log should show: [preflight] fairchem2 UMA units OK / fairchem1 escn OK
```

If dual-stack preflight fails, use same-env joint:

```bash
ABL15J_BACKBONE=mace bash after_break/ablation_15_joint/pragya/submit.sh
# or LoRA-UMA joint:
bash after_break/ablation_16_joint/pragya/submit.sh
```

Fully train N head too:

```bash
ABL15J_TRAIN_N_HEAD=true bash after_break/ablation_15_joint/pragya/submit.sh
```

Sync dual-bootstrap patch from PC:

```bash
scp "$PC/after_break/fairchem_v1_bootstrap.py" \
  "$PC/after_break/fairchem_v1_encoder.py" \
  "$REMOTE:$PIPE_R/after_break/"
scp "$PC/after_break/ablation_15_joint/pragya/train.pbs" \
  "$REMOTE:$PIPE_R/after_break/ablation_15_joint/pragya/train.pbs"
```

### 2) LoRA-UMA joint (preferred over Stage-2-only)

Needs Stage-2 ckpt under `hydra/singlerun/ablation_16_lora_uma/stage2/` (run Stage 2 first if missing).

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
ls hydra/singlerun/ablation_16_lora_uma/stage2/*.ckpt 2>/dev/null | head
# if empty: bash after_break/ablation_16_lora_uma/pragya/submit.sh
bash after_break/ablation_16_joint/pragya/submit.sh
qstat -u "$USER" | grep ab16j
tail -f after_break/ablation_16_joint/logs/joint_lora.log
```

### 3) NequIP/radial joint (preferred over Stage-2-only)

Needs Stage-2 ckpt under `hydra/singlerun/ablation_17_nequip/stage2/`.

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
ls hydra/singlerun/ablation_17_nequip/stage2/*.ckpt 2>/dev/null | head
bash after_break/ablation_17_joint/pragya/submit.sh
qstat -u "$USER" | grep ab17j
tail -f after_break/ablation_17_joint/logs/joint_nequip.log
```

Submit joints (15 eSCN + 16 LoRA + 17 NequIP):

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
bash after_break/ablation_15_joint/pragya/submit.sh
bash after_break/ablation_16_joint/pragya/submit.sh
bash after_break/ablation_17_joint/pragya/submit.sh
qstat -u "$USER" | grep -E 'ab15j|ab16j|ab17j'
```

---

## D) CrystalFlow ODAC GenEval (paper column) — still do this

```bash
CF="$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline/baselines/crystalflow"
cd "$CF"
RUN=hydra/singlerun/DNG-odac_nle150

# best ckpt only
test -f "$RUN/last.ckpt" && mv -f "$RUN/last.ckpt" "$RUN/last.ckpt.hide_for_besteval"
ls "$RUN"/*.ckpt

# 10k samples, batch 8
sed -i.bak 's/-S [0-9]* -B [0-9]*/-S 1250 -B 8/' pragya/eval_dng_odac_nle150.sh
grep -n 'S .*B' pragya/eval_dng_odac_nle150.sh

mkdir -p pragya/logs
qsub -v DNG_ODAC="$CF/$RUN",LAB=dng_odac_nle150_best1595_10k \
  pragya/eval_dng_odac_nle150.pbs
qstat -u "$USER" | grep cf_eval
# ONLY after metrics finish:
# mv "$RUN/last.ckpt.hide_for_besteval" "$RUN/last.ckpt"
```

---

## E) Earlier jobs — status / resume / submit

### Ablation 7 energy Stage 3 (showpiece) — do **not** overwrite eval

```bash
PIPE="$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
# status only
qstat -u "$USER" | grep -E 'ab7|ablation'
ls -lt "$PIPE/hydra/singlerun/ablation_7_energy_cond/"*/ 2>/dev/null | head
```

### Ablation 7 joint (frozen-UMA prior + flow)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
bash after_break/ablation_7_joint/pragya/submit.sh
# or FORCE=1 if refused
qstat -u "$USER" | grep ab7_joint
tail -f after_break/ablation_7_joint/logs/joint_flow.log
```

### Ablation 7 pool (if not finished)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
# see after_break/ablation_7_pool/pragya/
ls after_break/ablation_7_pool/pragya/
bash after_break/ablation_7_pool/pragya/submit.sh 2>/dev/null || \
  qsub after_break/ablation_7_pool/pragya/train.pbs
```

### Ablation 15 eSCN Stage 2 — **stop chasing** (best 1.729)

```bash
qstat -u "$USER" | grep ab15e
# if still running and val not improving: qdel <jobid>
grep 'New best score' after_break/ablation_15_trainable_mpnn/logs/escn_stage2.log | tail
# resume ONLY if you insist:
# FORCE=1 bash after_break/ablation_15_trainable_mpnn/pragya/submit.sh escn stage2
```

### Ablation 8 / CDVAE N>150 / MP-20 (status)

```bash
qstat -u "$USER" | grep -E 'ab8|cdvae_g|ab7mp|ab7p|ab7_joint'
```

---

## F) Quick health checks + completed-job triage

```bash
qstat -u "$USER"
PIPE="$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
cd "$PIPE"

# ab19 analyze (1s wall → usually failed; dry-run on login if needed)
tail -n 40 after_break/ablation_19_atommof_bb/logs/analyze.log
ls -l after_break/ablation_19_atommof_bb/results/bb_overlap.json

# ab18 critic — sync standardized-energy fix then FORCE=1 resubmit
grep -E 'Misconfiguration|val_loss|property_mae|Error' \
  after_break/ablation_18_structure_critic/logs/stage2.log | tail -n 20

# ab17 NequIP / ab14 PCA / ab7mp+ab8 48h wall
grep -E 'New best score|Error|Traceback|done' after_break/ablation_17_nequip/logs/stage2.log | tail -n 30
ls -lt hydra/singlerun/ablation_17_nequip/*/*.ckpt 2>/dev/null | head
grep -E 'New best score|exited|EarlyStopping|Error' \
  after_break/ablation_7_mp20/logs/stage3_flow.log | tail -n 40
ls -lt hydra/singlerun/ablation_7_mp20/stage3_flow/*.ckpt 2>/dev/null | head

# CrystalFlow GenEval locked (10k)
CF="$PIPE/baselines/crystalflow"
python -m json.tool "$CF/hydra/singlerun/DNG-odac_nle150/eval_metrics_dng_odac_nle150_best1595_10k.json"
# Paper figures (PC): python after_break/paper/springer-nature/image/make_structure_panel.py --metrics-only
```

---

## G) What each option is

| # | Job name | What |
|---|----------|------|
| 1 | `ab15j_escn` | Joint flow + trainable eSCN prior + attn pool |
| 2 | `ab16_lora` | Stage 2 LoRA adapters on frozen UMA |
| 3 | `ab17_neq` | Stage 2 builtin radial MPNN (NequIP stand-in) |
| — | `cf_eval_odac` | CrystalFlow ODAC GenEval 10k |
| — | `ab7_joint` | Joint with **frozen-cache** UMA prior (older) |
