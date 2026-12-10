# Ablation 30 — Dual Encoder + Direct Inverse (v2)

## Was failure from a frozen encoder?

**No.** v1 already used `freeze=False` on both MOFormers. Only the EMA **teacher** is frozen (normal JEPA).  
v1 got `exact_cls ≈ 80%` (trainable CLS works) but `exact_inv ≈ 0.2%` (JEPA→bridge→decode failed) and then NaNs.

## What LEMO / MOFGPT do

| Paper | Trainable? | Role of MOFormer-like encoder |
|-------|------------|-------------------------------|
| **MOFGPT** | **Yes** — GPT generator fully trained / fine-tuned | MOFormer **frozen** only as RL *value* estimator |
| **LEMO Agent** | **Yes** — LLM generates MOFid | Separate Transformers **trained** as property predictors, then frozen during agent loop |
| **MOFormer** | Trainable for property SSL/finetune | Not a generator |

They succeed by **training a generator / supervised map to MOFid tokens**, not by matching neighbour embeddings then hoping a bridge decodes.

## v2 fix (this code)

1. **Direct inverse** (default): trainable `jepa_ctx(neigh) + y → DirectInvMixer → DecodeHeads`  
2. CLS path kept (true MOFid → decode) with short warmup  
3. Legacy JEPA→bridge kept at low weight  
4. NaN skip + tighter grad clip  
5. `--freeze-encoders` only for an ablation (default **off**)

## Pragya

```bash
# laptop
bash after_break/ablation_30_dual_enc_jepa/pragya/sync_to_pragya.sh

# cluster — new tag ablation_30_co2_wc_v2
export PIPELINE_ROOT=$PWD
export ABL30_EPOCHS=40 ABL30_BATCH=96
export ABL30_W_DIRECT=3 ABL30_W_CE=2 ABL30_W_JEPA=0.25 ABL30_CLS_WARMUP=3
FORCE=1 bash after_break/ablation_30_dual_enc_jepa/pragya/submit.sh train_gen
```

Watch `exact_inv` with `path=direct`. Score:

```bash
tail -40 after_break/ablation_30_dual_enc_jepa/logs/train.log
# pred CSV exact_recipe / metal / linker / topo
```
