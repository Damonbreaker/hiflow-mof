# Ablation 19d — AtomMOF-style atom-flow on our property objective

Full pipeline we discussed: **building-block → all-atom flow → energy steer**, adapted to
**inverse design** \(e_{\mathrm{query}}\to\hat M\) on ODAC \(N\le 150\) (bare frameworks).

Upstream stages **19a–c** (overlap / proxy steer / critic rank) stay under
`after_break/ablation_19_atommof_bb/`. This directory is **19d only**.

## AtomMOF vs us (representation)

| | **AtomMOF** ([nayoung10/AtomMOF](https://github.com/nayoung10/AtomMOF)) | **This ablation (19d)** |
|--|--|--|
| Input | Discrete **BB molecular graphs** \(\mathcal{B}=\{\mathcal{G}_i\}\) + **adsorbate** types | MOFid **nodes/linkers** from our ODAC CIFs; **no adsorbate** for inverse-design table |
| Output | All-atom MOF–adsorbate \((R,L)\) | All-atom bare framework \((N,A,F,L)\) |
| Generator | DiT flow matching + BB pairwise attention bias (up to 491M) | (A) **bridge** on our Stage-3 / steer; (B) **AtomMOF code** reconditioned on \(e\) |
| Guidance | FK + MLIP toward **low energy** | Steer / rank toward **query energy** \(e\) (later uptake) |
| Data | ODAC25 **mof+adsorbate** LMDB | Our `data/odac_nle150` + Ablation-7 property cloud |

We do **not** claim AtomMOF already solved property→MOF. We reuse their
**BB→all-atom flow + MLIP steer** ideas on our conditioner.

## Phased plan (run in order)

```text
Phase 0  Clone AtomMOF + optional HF data/ckpts (smoke import)     [optional SI]
Phase 1  MOFid on our ODAC CSVs → bb_index_{train,val,test}.jsonl
Phase 2  BB+energy index (join smiles sets with E, N) for retrieval
Phase 3a Bridge sampler (no DiT): e → energy(+BB) neighbors + proxy steer
Phase 3★ BB-flow climax: same neighbors → Ablation-7 Stage-3 atomistic flow
Phase 3b AtomMOF DiT train/finetune (external; property adapter TBD) [optional]
Phase 4  GenEval on bridge / bb_flow / (later) AtomMOF samples
```

| Phase | Script / job | Needs |
|-------|----------------|-------|
| 0 | `pragya/submit.sh clone` + `atommof_phase3b.md` | GitHub/HF via PC `scp` |
| 1 | `pragya/submit.sh prep` | `mofid` preferred; else composition fallback |
| 2 | `pragya/submit.sh index` (or included in prep) | Ablation-7 cloud; **n must be ≫0** |
| 3a | `pragya/submit.sh bridge` | Phase 1–2 |
| **3★** | **`pragya/submit.sh flow`** | Stage-3 ckpt + good index — **runnable climax** |
| 3b | `pragya/atommof_phase3b.md` | vendor + HF ckpts + their `uv` env |
| 4 | `pragya/submit.sh geneval flow\|bridge` | crystalflow / cdvae_org python |

**ab18 critic is optional**. See **`../ablation_19_RUNBOOK.md`** for the full gated path.

## Outputs

```text
after_break/ablation_19d_atomflow/
  results/
    bb_index_train.jsonl
    bb_index_val.jsonl
    bb_index_test.jsonl
    bb_energy_index.pt
    bridge_k5_q200/eval_gen.pt
  vendor/AtomMOF/          # git clone (not committed)
  logs/
```

## PRAGYA (from pipeline root)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
source pragya/common_env.sh
source after_break/ablation_19d_atomflow/pragya/env.sh

# Rebuild index if n was 0
bash after_break/ablation_19d_atomflow/pragya/submit.sh index

# Phase 3a bridge (optional; already run once)
bash after_break/ablation_19d_atomflow/pragya/submit.sh bridge

# Phase 3★ runnable climax: BB+energy → Stage-3 atom flow
bash after_break/ablation_19d_atomflow/pragya/submit.sh flow
bash after_break/ablation_19d_atomflow/pragya/submit.sh geneval flow

qstat -u "$USER" | grep ab19d
ls -lt after_break/ablation_19d_atomflow/results/
```

Full gated checklist: **`after_break/ablation_19_RUNBOOK.md`**.

## Honesty for the paper

- Bridge (3a) = AtomMOF-**inspired** retrieval+steer, not their DiT.
- **BB-flow (3★)** = BB+energy starts through **our** Stage-3 atomistic flow (the climax we can finish now).
- Full AtomMOF DiT column needs Phase 3b + property conditioning adapter (`pragya/atommof_phase3b.md`).
- 19a already showed energy neighbors have modest chemistry overlap and large \(|\Delta E|\); BB flow + steer is the response.
