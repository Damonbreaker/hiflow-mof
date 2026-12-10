# Ablation 18 — Full-structure MPNN + property critic

## MOF sizes in related work vs ours

| Work | Representation | Typical / allowed size | Notes |
|------|----------------|------------------------|-------|
| **MOFDiff** (ICLR 2024) | Coarse-grained building blocks + GemNet-OC | **~185 atoms/cell average**, but diffusion over **~6.9 blocks** (≤20 BB); ~26.8 atoms/BB | Explicitly avoids all-atom diffusion at MOF scale |
| **MOFFUSION** | Periodic SDF voxels (32³) | Exclude **>1500 atoms** or cell edge **>60 Å** | Not an atomistic MPNN |
| **GHP-MOFassemble** | Linker molecules → assemble | Linker-scale, then MOF assembly | Not unit-cell atom MPNN |
| **ChatMOF / MOFGPT** | Language / sequences | Varies | Not (Z,R,L) graph |
| **MOFGen** | Composition → all-atom diffusion + filters | Broad experimental/computational MOFs | Agent stack |
| **AtomMOF** | All-atom flow (DiT) | ODAC25 MOF–**adsorbate** poses | Closest all-atom cousin; different task |
| **This work (ODAC N≤150)** | All-atom (Z, frac, cell) | Train median **N=107**, max **150** | Same scale as MOFDiff *atoms*, but we stay all-atom |

**MPNN hint from the literature:** MOFDiff’s GemNet is trainable on **block graphs**, not 100+ atoms. For our objective the transferable idea is: **equivariant encoder on the structure + property head for inverse-design ranking**, not their CG assembly. Backbones that already ingest `(atom types, coordinates, lattice)` on ODAC-scale cells in this repo: **eSCN, UMA-S, MACE, EquiformerV2, LoRA-UMA**. Default here: **eSCN** (best Ablation-15 Stage 2 so far).

## What this ablation trains

Live crystal → trainable MPNN → pool → `z` → heads for:

| Field | How it enters |
|-------|----------------|
| Coordinates | Encoder input (frac + cell) |
| Atom types | Encoder input |
| Lattice | Encoder input (cell) + lattice head target |
| Atom count `N` | N head (trainable; `cost_natom>0`) |
| Composition | Composition head |
| Property (energy) | **New critic head** `ŷ(z)` |

`prop_cond=none`: energy is **predicted from structure**, not concatenated as a free feature (so the critic can score generated cells by `|ŷ − e_query|` without the true CIF).

The critic head trains on **standardized** `energy_total` (ODAC mean/std). Logging `property_mae` and `predict_property` use **eV**. Training on raw eV MSE trips `max_sane_loss` and leaves `val_loss` unset.

## Run (PRAGYA)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
bash after_break/ablation_18_structure_critic/pragya/submit.sh
# optional backbone (default escn)
ABL18_BACKBONE=mace bash after_break/ablation_18_structure_critic/pragya/submit.sh
```

Monitor: `val_property_mae` and `val_loss`. After a checkpoint exists, rank generated neighbors:

```bash
python after_break/scripts/rank_by_property_critic.py \
  --run-dir $HYDRA_JOBS/singlerun/ablation_18_structure_critic/escn_critic \
  --gen-dir path/to/generated_property_k5_q1000 \
  --query-csv data/odac_nle150/test.csv \
  --output-dir path/to/ranked_by_critic
```

Then GenEval on `--output-dir` (no true-CIF selection).

## Does not replace Ablation 7 yet

Ablation 7 remains the generation baseline until this critic has (1) locked `val_property_mae` and (2) a 1k GenEval under critic ranking.
