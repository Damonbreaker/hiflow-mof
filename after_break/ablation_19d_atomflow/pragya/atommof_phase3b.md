# AtomMOF DiT Phase 3b (external) — gated checklist

This is the **full AtomMOF DiT** climax. It is **not** required to claim the
runnable Ablation-19 story (`bb_flow` = BB+energy → our Stage-3 atom flow).

Upstream AtomMOF needs network assets that PRAGYA often blocks. Do this from a
**PC with GitHub + Hugging Face**, then `scp` onto the cluster.

## 1) Vendor clone (PC)

```bash
PC=.../uma_aligned_pipeline
REMOTE=chz258281@pragya.iitd.ac.in
PIPE_R='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

git clone --depth 1 https://github.com/nayoung10/AtomMOF.git /tmp/AtomMOF
rsync -avP /tmp/AtomMOF/ "$REMOTE:$PIPE_R/after_break/ablation_19d_atomflow/vendor/AtomMOF/"
```

## 2) HF assets (PC → cluster)

```bash
# data (large)
hf download nayoung10/AtomMOF-data --repo-type dataset \
  --include "odac25/**" --local-dir /tmp/AtomMOF-data
# ckpts
hf download nayoung10/AtomMOF-ckpt --include "odac25/*.ckpt" \
  --local-dir /tmp/AtomMOF-ckpt

rsync -avP /tmp/AtomMOF-data/odac25/ \
  "$REMOTE:$PIPE_R/after_break/ablation_19d_atomflow/vendor/AtomMOF/data/odac25/"
rsync -avP /tmp/AtomMOF-ckpt/odac25/ \
  "$REMOTE:$PIPE_R/after_break/ablation_19d_atomflow/vendor/AtomMOF/ckpts/odac25/"
```

## 3) Env on GPU node

Follow `vendor/AtomMOF/README.md` (`uv venv`, torch cu126, `requirements.txt`).
Their stack is fairchem **2.4** + lightning 2.5 — **do not** overwrite `JOINT_PYTHON`.

## 4) Train / finetune / predict

Use their `scripts/odac25_train.sh` and `src/predict.py` with FK/MLIP steering.
Property→framework inverse design still needs a **conditioner adapter** (TBD);
until that lands, treat Phase 3b as an external SI column, not the paper primary.

## Honesty

- AtomMOF task = MOF–**adsorbate** pose from BB graphs.
- Our task = **bare framework** inverse design from query energy.
- Bridging those requires code beyond a PBS wrapper — do not claim DiT
  results without the adapter + GenEval JSON.
