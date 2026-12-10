# Perov-5 UMA Forward Pass

> Archived standalone cache-generation handoff pack. It is not invoked by the
> active joint pipeline. The active trainer can consume its generated
> `*_uma_l012.pt` artifacts through `UMA_EMBEDDINGS_ROOT`; see
> `../scripts/README.md`.

Standalone package to reproduce **Perov-5 data loading → pymatgen preprocessing → UMA s-1p2 forward pass → [N, 384] node embeddings** per crystal.

Hand off **this folder only**. No parent repository is required.

---

## What this does

```
train.csv  →  pymatgen + Niggli  →  train.pt  →  UMA encode  →  train_uma_l012.pt
```

Each crystal is encoded as a list of per-atom tensors:

| Component | Dim | Description |
|-----------|-----|-------------|
| l=0 | 128 | Scalar irrep channels |
| \|\|l=1\|\| | 128 | Vector irrep norms |
| \|\|l=2\|\| | 128 | Tensor irrep norms |
| **Total** | **384** | `[N_atoms, 384]` per structure |

**Validated settings:** `uma-s-1p2`, task `odac`, UMA graph via FairChem `otf_graph`, frozen UMA backbone.

### Graph construction (two stages)

| Stage | Method | What happens |
|-------|--------|--------------|
| **Preprocessing** (step 1) | `graph_method: none` | No CrystalNN bonds in cached `.pt`; PyG `edge_index` is empty |
| **UMA forward** (steps 2–3) | FairChem **`otf_graph=True`** | UMA builds its own radius/graph inside FairChem from ASE structures |

We do **not** skip graph construction for UMA — we use **FairChem's on-the-fly graph** instead of **CrystalNN** precomputed at cache time.

---

## Validated smoke-test output (PRAGYA, Aug 2026)

```
Environment OK for perov_uma_forward.
device: cuda
batch crystals: 5
  crystal 0: shape=(5, 384) (N=5, D=384)
  ...
trainable encoder params: 0
```

---

## Directory layout

```
perov_uma_forward/
├── README.md                 ← this file
├── requirements.txt          ← pip dependencies
├── bootstrap.py              ← isolates imports to this pack
├── setup_env.sh              ← optional: create ./.venv
├── run.sh                      ← local runner
├── run_smoke_uma.pbs           ← PBS: UMA smoke test (GPU, ~5 crystals)
├── run_forward.pbs             ← PBS: full pipeline (GPU)
├── .env.template               ← copy to .env
├── conf/
│   ├── config.yaml
│   └── data/perov_5.yaml
├── data/perov_5/
│   ├── train.csv               (11,356 crystals)
│   ├── val.csv
│   └── test.csv
├── diffcsp/                    ← preprocessing + CrystDataset
├── cdvae/pl_modules/           ← UMA encoder
├── scripts/
│   ├── check_env.py
│   ├── 01_test_cryst_dataset.py
│   ├── 02_uma_forward.py
│   └── 03_save_uma_embeddings.py
└── outputs/uma_embeddings/perov_5/   ← created by step 3
```

**Generated on first run (not shipped):**

| File | Created by |
|------|------------|
| `data/perov_5/train.pt` | Step 1 |
| `data/perov_5/val.pt`, `test.pt` | Step 1 (val/test) |
| `outputs/uma_embeddings/perov_5/*_uma_l012.pt` | Step 3 |

---

## Prerequisites

| Requirement | Notes |
|-------------|-------|
| Python | 3.10+ (validated on 3.11) |
| GPU | Required for steps 2–3 (CUDA) |
| `uma-s-1p2.pt` | UMA checkpoint file on disk |
| Disk | ~20 MB CSV + ~cache + embedding outputs |

---

## Setup from scratch

### Step A — Get the folder

Unzip or copy `perov_uma_forward/` anywhere. All paths are relative to this folder.

```bash
cd /path/to/perov_uma_forward
chmod +x setup_env.sh run.sh
```

### Step B — Python environment

**Option 1 — Reuse an existing FairChem/UMA conda env (recommended on HPC):**

```bash
export PYTHON_BIN=/path/to/your/miniconda_cdvae_uma/bin/python
$PYTHON_BIN scripts/check_env.py   # will fail until .env is set; imports OK if deps present
```

**Option 2 — Create a local venv in this folder:**

```bash
./setup_env.sh
source .venv/bin/activate

# Install PyTorch for YOUR CUDA first (example — adjust for your cluster):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install torch-geometric
pip install torch-scatter -f https://data.pyg.org/whl/torch-2.6.0+cu124.html

pip install -r requirements.txt
# Install FairChem using your cluster's validated method
```

**Do not use system `python`** on login nodes — it lacks `pandas`, `hydra`, `fairchem`, etc.

### Step C — Configure `.env`

```bash
cp .env.template .env
nano .env   # or vi
```

Required variable:

```bash
export UMA_CHECKPOINT="/absolute/path/to/uma-s-1p2.pt"
```

Optional:

```bash
export FAIRCHEM_CACHE_DIR="/path/to/fairchem_cache"
export HF_HUB_OFFLINE=1
export PYTHON_BIN="/path/to/python"   # if not using ./.venv
```

**Find checkpoint on disk:**

```bash
find ~ -name 'uma-s-1p2.pt' 2>/dev/null
```

**Verify after editing:**

```bash
source .env
test -f "$UMA_CHECKPOINT" && echo "checkpoint OK"
```

> **Note:** `PROJECT_ROOT` is **not** needed — auto-detected from code location.

---

## Running the pipeline

### 0. Check environment

```bash
unset PROJECT_ROOT          # avoid stale shell variable from other projects
export PYTHON_BIN=/path/to/python   # if using external conda env
source .env

./run.sh check
```

Expected:

```
encoder:   .../perov_uma_forward/cdvae/pl_modules/encoder_uma.py
utils:     .../perov_uma_forward/diffcsp/common/utils.py
Environment OK for perov_uma_forward.
```

### 1. Dataset smoke test (CPU OK — login node)

Loads CSV, builds pymatgen cache, prints PyG batch shapes.

```bash
./run.sh 1
```

Expected: `cached crystals: 11356`, sample shapes, `batch size: 2`.

### 2. UMA smoke test (GPU required — a few crystals)

```bash
# On GPU node only — NOT login CPU:
./run.sh 2 --batch-size 5
```

Or via PBS:

```bash
cd /path/to/perov_uma_forward   # must contain .env
qsub -v PYTHON_BIN=/path/to/python run_smoke_uma.pbs
tail -f perov_uma_smoke.log
```

### 3. Full embedding save (GPU required — all splits)

```bash
./run.sh 3 --batch-size 8
# or
qsub -v PYTHON_BIN=/path/to/python run_forward.pbs
```

Output files:

```
outputs/uma_embeddings/perov_5/train_uma_l012.pt   # 11,356 crystals
outputs/uma_embeddings/perov_5/val_uma_l012.pt
outputs/uma_embeddings/perov_5/test_uma_l012.pt
```

Each `.pt` contains:

```python
{
  "node_embeddings": list[Tensor[N_i, 384]],  # one per crystal
  "num_atoms": LongTensor[num_crystals],
  "material_ids": list[str],
  "feature_dim": 384,
  ...
}
```

### Verify embeddings

```bash
python -c "
import torch
d = torch.load('outputs/uma_embeddings/perov_5/train_uma_l012.pt', weights_only=False)
print('crystals:', d['num_crystals'])
print('first shape:', d['node_embeddings'][0].shape)
print('feature_dim:', d['feature_dim'])
"
# Expected: crystals: 11356  first shape: torch.Size([5, 384])  feature_dim: 384
```

---

## Script reference

| Script | Purpose | Device |
|--------|---------|--------|
| `scripts/check_env.py` | Verify deps + pack-local imports | CPU |
| `scripts/01_test_cryst_dataset.py` | CSV → cache → PyG batch | CPU |
| `scripts/02_uma_forward.py` | UMA forward on N crystals | **GPU** |
| `scripts/03_save_uma_embeddings.py` | Save all splits to `.pt` | **GPU** |

| Wrapper | Purpose |
|---------|---------|
| `./run.sh check\|1\|2\|3\|all` | Local execution |
| `run_smoke_uma.pbs` | PBS smoke test (step 2, 5 crystals) |
| `run_forward.pbs` | PBS full pipeline (steps 1–3) |

---

## Key configuration (`conf/data/perov_5.yaml`)

| Setting | Value |
|---------|-------|
| Preprocessing | pymatgen + Niggli reduction |
| Cache graph (`graph_method`) | `none` — no CrystalNN; empty `edge_index` in `.pt` |
| UMA inference graph | FairChem **`otf_graph=True`** (built inside UMA forward) |
| UMA model | `uma-s-1p2` |
| UMA task | `odac` |
| Representation | `l0_l1_l2` → 384-dim per atom |
| Train crystals | 11,356 |

---

## Troubleshooting

| Error | Cause | Fix |
|-------|-------|-----|
| `No module named 'pandas'` / `'hydra'` | Wrong Python | Set `PYTHON_BIN` to full conda env or use `./.venv` |
| `No module named 'hydra'` on login | System python | Use conda python |
| `Found no NVIDIA driver` | Running step 2 on login CPU | Use GPU node or `qsub run_smoke_uma.pbs` |
| `UMA_CHECKPOINT ... not found` | Bad `.env` or not sourced | `source .env`; verify with `test -f "$UMA_CHECKPOINT"` |
| `Cannot find primary config 'config'` | Wrong working directory | `cd perov_uma_forward` |
| `imports must come from this pack only` | Conda `cdvae`/`diffcsp` shadowing | Ensure `bootstrap.py` + `__init__.py` files present; use `./run.sh` |
| `cannot import name 'UMA_CHANNEL_DIM'` | Old external `cdvae` imported | Same as above — bootstrap fixes it |
| Stale `PROJECT_ROOT` warning | Shell env from other project | `unset PROJECT_ROOT` |

---

## Dependencies summary

See **`requirements.txt`** for pip-installable packages.

Install separately (CUDA-specific):

- `torch`, `torchvision`
- `torch-geometric`, `torch-scatter`
- `fairchem` / FairChem UMA stack
- `uma-s-1p2.pt` checkpoint (not pip-installable)

---

## Citation / context

This pack covers **UMA message passing through node-level [N, 384] embeddings** for the Perov-5 dataset. Downstream joint training (CrystalFlow, global heads) is **not** included — only data loading, preprocessing, and UMA encoding.
