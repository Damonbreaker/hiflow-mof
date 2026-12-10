# Ablation 34 — CrystalFlow-style joint (A, X) refinement after PORMake assembly

**Strictly read-only sandbox.** Everything is written under this directory. `sandbox.py` refuses any write
to `paper/icml2027`, `ablation_{30,31,32}_*`, `assemble_bridge`, `uma_scaled_60`, `seq_phys_cfm.pt`,
`chunk_cfm.pt`, and SHA-256-hashes the protected files (main.tex, references.bib, Ab32 core .py files,
`uma_scaled_60_summary.json`) before/after every script. **No PRAGYA job has been submitted.**

## Layout
| file | purpose |
|---|---|
| `elements.py` | site classes (PIN, METAL_M2/M3/OTH, TERM_H, TERM_X, TERM_HET), allowed-element sets, physical-descriptor codebook (d_A=16) |
| `audit_step1.py` | Step 1 audit (code contract + ARC / novel-PORMake census); `--bridge-dir` for the exact n=60 panel on PRAGYA |
| `joint_net.py` | `JointChunkFlowNet`: Ab32 `ChunkFlowNet` with `Z`-embedding replaced by a linear map of A_t; extra type-velocity head v^A; coordinate head untouched (E(3)-equivariant) |
| `joint_flow.py` | CFM on (A, X): A_t=(1-t)A_0+tA_1, v^A=A_1-A_0, nearest-prototype decode at t=1 + prototype-logit CE; `--atom-type-mode {unconstrained,valence_masked}` |
| `lattice_flow.py` | optional `--flow-lattice`: 6D polar-decomposition lattice flow, L = Q exp(sum k_i B_i) |
| `joint_data.py`, `train_joint.py`, `refine_joint.py` | data cache, trainer (warm start from SHCF read-only), refiner |
| `eval_joint_crystalflow.py` | Step 3 evaluator and GO / NO-GO gates |
| `tests/smoke_ab34.py` | dry-run + unit tests (U0-U7) |
| `pragya/*.pbs` | DRAFT scripts, **not submitted** |

## Key findings (see `results/step1_audit.md`)
* `ChunkFlowNet` takes a hard `nn.Embedding(101, H)` on integer Z; velocity head is one scalar per directed pair -> coordinates only (no type output).
* Training pairs are **(noisy_relaxed -> relaxed)**: `x0 = x1 + jitter(sigma~U(0,0.12 A))` of the ARC geometry; PORMake never enters training.
* ARC train (n=2000): 100% of MOFs have an exchangeable metal (Zn/Cu 85%, Fe/V 14%); mutable atoms (M2/M3 metals + terminal H/F/Cl/Br on C) = 31.3%. Terminal H is 96% of terminal sites.
* Strict-novel PORMake (n=600; first 60 as panel proxy): 30.7% / 31.1% mutable atoms, but terminal halogens are essentially absent (F 0.017%, Cl/Br 0) -> `-H -> -X` swaps have no in-distribution evidence; metals are Zn/Cu/Fe/Co/Ni.
* 51-64% of metal atoms sit in single-atom SBUs which SHCF never flows; the joint module includes them (`--include-single-metals`).

## Go / no-go gates
C1 chemical integrity (no worse than PORMake), C2 mutation legality, U1 beats PORMake (UMA F0), U2 non-inferior (or better) than SHCF, U3 bond retention + convergence, P1 OOF co2_wc (folds 3,4) MAE / Pearson r, P2 shuffled-y* control. Unavailable stages give INCONCLUSIVE, never GO.

## Limitations
* Training signal is synthetic substitution-denoising; no PORMake -> relaxed ground truth exists.
* Swapping metals / terminal groups changes the recipe, so novelty and y*-conditioning claims need re-validation.
* Exact n=60 panel, UMA weights, Ab32 checkpoints and OOF surrogate exist only on PRAGYA; local runs are plumbing/legality previews.

## CrystalFlow 6-D lattice extension (Arms C / B / B+C)

New files: `lattice_polar.py` (polar-decomposition lattice, k in R^6), `joint_crystalflow.py` (CrystalFlowNet + JointCrystalFlow + HardFlow `project_dmin` + `refine_cell_cf`), `train_joint_cf.py`, `refine_joint_cf.py`, `audit_lattice_strain.py`, `eval_joint_cf.py`, `pragya/_arm_common.sh`, `pragya/run_train_arm_{c,b,bc}.pbs`, `pragya/run_eval_all_arms.pbs` (DRAFTS, never submitted), `tests/smoke_cf.py`.

| Arm | flags |
|---|---|
| C | `--atom-type-mode fixed --flow-lattice` |
| B | `--atom-type-mode valence_masked` |
| B+C | `--atom-type-mode valence_masked --flow-lattice` |
| diagnostic | `--atom-type-mode unconstrained` |

Local checks: `python tests/smoke_cf.py` (polar tests, equivariance, type modes, HardFlow, losses, 1-epoch/10-MOF dry runs, refine, evaluator, protected-file hashes).
Before any PRAGYA GPU job: run `audit_lattice_strain.py --uma-dir <uma_scaled_60> [--relax-drift N]` on PRAGYA to calibrate sigma_k (default 0.04 is UNCALIBRATED; sigma_k ~ rms(ln V_ratio)/sqrt(3)).
Known limitation: the local-chunk strain signal is weak (bond-length heterogeneity ~1-2%); the lattice head has only been shown to fit fixed noise, not to beat the k-prior on random noise. Pilot before trusting Arms C / B+C.
