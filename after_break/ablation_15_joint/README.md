# Ablation 15 joint (trainable MPNN prior + flow)

CDVAE-style single loss:

```text
L = L_flow (+ REPA) + prior_loss_weight * L_stage2
```

Warm-start the prior from **ablation_15** Stage 2 (default **eSCN**, best val ≈ 1.729).  
Gradients reach:

| Block | Trainable? |
|-------|------------|
| eSCN / MACE / UMA / EquiformerV2 encoder | yes (`prior_encoder_lr`) |
| Attention pool (if `prior_pool=attn`) | yes |
| Composition / lattice / compressor | yes (`prior_lr`) |
| N head | frozen unless `ABL15J_TRAIN_N_HEAD=true` |
| Flow decoder (+ last UMA blocks) | yes (`uma_lr`) |

## Env: eSCN + UMA in one job

fairchem **1.10** (eSCN) and fairchem **2** (UMA flow) cannot share one `import fairchem`.
This joint job therefore always uses **`JOINT_PYTHON`** (UMA) and loads eSCN from the
fairchem1 tree via `after_break/fairchem_v1_bootstrap.py` (`FAIRCHEM1_SITE`).

PBS runs a dual-stack preflight before training. If it fails:

```bash
# same-env alternatives (no fairchem1 needed)
ABL15J_BACKBONE=mace bash after_break/ablation_15_joint/pragya/submit.sh
bash after_break/ablation_16_joint/pragya/submit.sh   # LoRA-UMA prior + UMA flow
```

Run dir: `hydra/singlerun/ablation_15_joint/escn_joint`  
Does **not** overwrite `ablation_7_joint` or Stage 2.

```bash
# on PRAGYA, from pipeline root
bash after_break/ablation_15_joint/pragya/submit.sh
# optional
ABL15J_TRAIN_N_HEAD=true bash after_break/ablation_15_joint/pragya/submit.sh
ABL15J_PRIOR_POOL=mean bash after_break/ablation_15_joint/pragya/submit.sh
```

## Which trainable MPNNs to try next

Already wired in `after_break/trainable_mpnn.py` (`KINDS`):

| Backbone | Status on ODAC Stage 2 | Joint? | Notes |
|----------|------------------------|--------|-------|
| **eSCN** | Best so far (val ≈ 1.729) | **this job** | JOINT_PYTHON + fairchem1 dual bootstrap |
| EquiformerV2 | Finished, did not beat frozen UMA | possible | same dual path |
| UMA-S (full FT) | Finished, did not beat ab7 | possible | JOINT_PYTHON only |
| MACE-MP | Ascent/unstable history | possible | JOINT_PYTHON only; good fallback |

### Worth adding (not wired yet)

| Model | Fit for this pipeline | Effort | Comment |
|-------|----------------------|--------|---------|
| **LoRA / adapters on UMA** | **High priority** | medium | Keep frozen UMA backbone; train low-rank adapters + heads. Best “make UMA trainable without 50M full FT” option. |
| **NequIP / Allegro** | High | medium–high | E(3)-equivariant; strong for crystals; needs ASE graph + checkpoint. |
| **ALIGNN** | Medium | medium | Line-graph + angles; good materials benchmarks; PyG port. |
| **DeeperGATGNN** | Medium | medium | Global attention; less standard for periodic cells. |
| **Chemprop** | Low for structures | low | Molecule graphs / SMILES-centric; weak for periodic MOF cells. |
| **MOFNet / MOFTransformer / “MOFASA”-style** | Medium–high | high | MOF-specific; often CIF/topology tokens, not drop-in for our `(Z, frac, cell)` batch. |

### Practical order (after CrystalFlow GenEval)

1. **This eSCN joint** (attn pool) — one GPU.  
2. If joint val/flow looks good → **generate 1k** (same protocol as ab7).  
3. **LoRA-UMA Stage 2** (new ablation) before wiring more exotic MPNNs.  
4. **NequIP or ALIGNN** only if eSCN joint + LoRA both stall.

We are **not** out of options: eSCN already slightly beats frozen-UMA Stage 2; joint + attn pool + LoRA-UMA are the next honest levers. Frozen UMA + neighbor flow (Ablation 7) remains the generation baseline until a joint/LoRA run has its own GenEval JSON.
