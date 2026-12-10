# Environment and Pragya setup

## Required stack

The combined code targets the modern CrystalFlow/FairChem stack:

- Python 3.11;
- PyTorch matching the cluster CUDA driver;
- PyTorch Geometric plus matching `torch_scatter`, `torch_sparse`, etc.;
- `lightning>=2.3`;
- FairChem version validated with UMA s-1p2;
- GEMMI, ASE, Hydra, pymatgen, pyxtal, pathos, p-tqdm, torchdyn.

Pymatgen remains installed for canonical metrics and optional legacy utilities;
the aligned Perov-5 CIF/Niggli path uses GEMMI.

## Pragya

Use the existing validated interpreter:

```bash
PY=$PROJECT_ROOT/miniconda_cdvae_uma/bin/python
$PY -m pip install -e "$PROJECT_ROOT"
```

Configure:

```bash
cp .env.template .env
vi .env
source .env
```

Example UMA variables:

```bash
export UMA_CHECKPOINT=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/Newpipeline/cdvae_crystal_diffusion_vae/cdvae_stepwise/wheels/uma/hf_cache/models/facebook/UMA/checkpoints/uma-s-1p2.pt
export FAIRCHEM_CACHE_DIR=$HOME/~scratch/huggingface/fairchem_cache
export HF_HUB_OFFLINE=1
```

Never leave `/path/to/uma-s-1p2.pt` as a literal placeholder.

## Import check

Torch imports can be slow on a busy login node. Do not interrupt the first
import unless it is clearly stalled.

```bash
$PY - <<'PY'
import torch, gemmi, ase, lightning
import cdvae, diffcsp, aligned_pipeline
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
print("gemmi", gemmi.__version__)
print("imports OK")
PY
```

## Installation order for a new environment

1. Install the CUDA-matched PyTorch build.
2. Install matching PyG binary extensions.
3. Install FairChem and validate UMA checkpoint inference.
4. Install `requirements-modern.txt`.
5. Install this repository editable with `pip install -e .`.

Do not install old CDVAE pins (`torch=1.8`, Lightning 1.3) into the validated
FairChem joint environment. The canonical CDVAE reproduction under
`baselines/cdvae` must use its own environment; see `pragya/README.md`.

## PyTorch 2.6 cache loading

Trusted local scaler and preprocessing caches contain Python/numpy objects, so
load sites explicitly use `weights_only=False`. Do not use this setting for
untrusted downloaded files.
