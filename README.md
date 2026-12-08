# HiFlow-MOF

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Preprint](https://img.shields.io/badge/preprint-arXiv-b31b1b.svg)](#citation)

**Hierarchical latent-to-atomic flow matching** for *de novo* metal–organic framework (MOF) inverse design conditioned on **CO₂ working capacity (CO₂-WC)**.

<p align="center">
  <img src="assets/graphical_abstract.png" width="92%" alt="HiFlow-MOF graphical abstract"/>
</p>

HiFlow-MOF factors inverse design into three stages:

1. **Latent Recipe Flow (LRF)** + **Autoregressive Recipe Decoder (ARD)** — property-conditioned recipe generation  
2. **Buildability screen + PORMake assembly** — deterministic pre-check, periodic CIF assembly, fold-disjoint OOF ranking  
3. **Sequential Halo Chunk Flow (SHCF)** — coordinate-only geometry repair under a 3.5 Å periodic halo  

Geometry stages reported in the paper:

| Publication name | Role |
|---|---|
| **As-Assembled (PORMake)** | PORMake cell before coordinate flow |
| **Uncoupled Chunk Flow** | Independent chunk flow + clash relief |
| **SHCF (Rigid-Noise Prior)** | Sequential halo flow with 0.20 Å / 10° rigid prior |
| **SHCF (Ours)** | Local prior + EMA (manuscript operating point) |

## Install

```bash
git clone https://github.com/Damonbreaker/hiflow-mof.git
cd hiflow-mof
python -m venv .venv && source .venv/bin/activate
pip install -e .
# optional UMA evaluation extras:
# pip install -e ".[uma]"
```

## Download checkpoints (collaborators)

Weights are on the **GitHub Release** (not in git):

```bash
bash scripts/download_checkpoints.sh
# installs into checkpoints/: lrf.pt, ard.pt, recipe_vocab.json, moformer_ssl.pth
```

Release: https://github.com/Damonbreaker/hiflow-mof/releases/tag/v0.1.0

| Asset | Needed for |
|---|---|
| `lrf.pt` + `ard.pt` | recipe generation (Stage 1) |
| `shcf.pt` | SHCF geometry repair (Stage 3) — add Flagship from HPC when available |
| ARC train CSV + PORMake BBs | assembly / novelty (see `data/README.md`) |

If you have the PRAGYA `hydra/singlerun` Flagship tree, package and re-upload with:

```bash
export HYDRA_JOBS=/path/to/hydra
bash scripts/package_flagship_from_hydra.sh --upload
```
## Repository layout

```
hiflow_mof/          # installable Python package
  stage1_lrf/        # LRF + ARD
  stage2_assembly/   # buildability, PORMake, novelty, controls
  stage3_shcf/       # Sequential Halo Chunk Flow + UMA helpers
  common/            # vendored companions (encoder, SBU, chunks, …)
  artifacts/         # figure / showcase helpers
configs/             # Flagship + SHCF YAML hyperparameters
scripts/             # train_lrf / train_shcf / sample / evaluate / reproduce_figures
data/                # place ARC labels, halo caches, PORMake BBs here
checkpoints/         # place downloaded weights here (not shipped)
results/             # tables, showcase CIFs, figures
assets/              # graphical abstract preview
```

## Quickstart (inference)

```bash
bash scripts/download_checkpoints.sh
# also place data/mofid_arc_co2_wc_train.csv and PORMake BBs (see data/README.md)
# optional: export ARC_ZIP=/path/to/ARCMOF_20230516.zip

# Flagship-style draw: N=64, CFG=2.5, 25 ODE steps → assemble → SHCF (if shcf.pt present)
python scripts/sample.py \
  --y-star 2.8 \
  --n-draws 64 --cfg 2.5 --ode-steps 25 \
  --out-dir results/sample_y2p8
```
## Training

```bash
# ARD then LRF (reads configs/stage1_lrf.yaml)
python scripts/train_lrf.py --stage both --pairs data/recipe_pairs_train.csv --device cuda

# SHCF (reads configs/stage3_shcf.yaml: 3.5 Å halo, EMA 0.999, cosine LR)
python scripts/train_shcf.py \
  --halo-cache data/halo_train_co2_wc.pt \
  --out checkpoints/shcf.pt \
  --epochs 150 --device cuda
```

## Evaluation

```bash
python scripts/evaluate.py --task novelty --bridge results/assembly --arc-zip "$ARC_ZIP"
python scripts/evaluate.py --task controls --bridge results/assembly
python scripts/evaluate.py --task strict-novel --bridge results/assembly
python scripts/evaluate.py --task uma --bridge results/assembly
```

## Reproduce Figure 6 (ablation grid)

```bash
python scripts/reproduce_figures.py --which ablation \
  --cif-dir results/showcase_cifs \
  --out-dir results/figures
```

## Reproducibility matrix (headline numbers)

| Item | Numbers | Entry |
|---|---|---|
| Flagship sampling | N=64, CFG=2.5, 25 ODE steps; 99.92% valid; 97.9% buildable; 86.6% de novo | `scripts/sample.py` |
| Strict novel control | n=1,682; MAE 0.658, r=0.525 vs random 0.996 / r=0.004 | `scripts/evaluate.py --task strict-novel` |
| UMA geometry (n=19) | As-Assembled F₀=18 → SHCF (Ours) 11.3; 16/19 wins | `scripts/evaluate.py --task uma` |
| Fig. 6 ablation | As-Assembled / Uncoupled / Rigid-Noise / SHCF (Ours) | `scripts/reproduce_figures.py` |

## Data & checkpoints

See [`data/README.md`](data/README.md) and [`checkpoints/README.md`](checkpoints/README.md).  
PORMake must be importable for assembly. UMA checks need `uma-s-1p2` + ODAC (optional `[uma]` extras).

## Citation

```bibtex
@article{singh2026hiflowmof,
  title   = {Hierarchical Latent-to-Atomic Flow Matching for De Novo Metal--Organic Framework Inverse Design},
  author  = {Singh, Jatin Pratap and Kodamana, Hariprasad and Ramteke, Manojkumar},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {CAPS Lab, Indian Institute of Technology Delhi}
}
```
