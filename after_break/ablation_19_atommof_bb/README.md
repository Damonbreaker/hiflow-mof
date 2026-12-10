# Ablation 19 — AtomMOF-inspired BB path + energy-guided steer + critic rank

## Confidence (honest)

AtomMOF shows **all-atom flow from building-block graphs** works at ODAC-scale cells, and **MLIP steering** improves validity / energy. We are **confident enough to try** a staged ablation that borrows those ideas without reimplementing their 491M DiT on day one.

What we implement now:

| Stage | What | Status |
|-------|------|--------|
| **19a** | Neighbor vs true **overlap** (composition / N / lattice; optional MOFid) | scripts ready |
| **19b** | **Energy-guided steer** from energy-neighbor (fixed N): move structure toward \(e_{\mathrm{query}}\) via critic or UMA — same neighbor, different \(e\) → different endpoint | scripts ready |
| **19c** | **MOFDiff-style rank** among k steered (or flow) candidates by \(\lvert\hat y-e_{\mathrm{query}}\rvert\) | reuse Ablation 18 `rank_by_property_critic.py` |
| **19d** | Full AtomMOF-style path on our objective | **scaffolded** → `../ablation_19d_atomflow/` (MOFid prep + BB+energy bridge + AtomMOF clone) |

Energy is **not** a geometric teacher by itself. Training learns \(f(M)\approx E\); inference uses \(e\) as the **target** for steer/rank. True CIF is never used for selection.

## Why this can work when JEPA failed

JEPA compared **mean-pooled** latents (cosine ≈ 0.987). Here we:

1. Measure whether energy neighbors share **chemistry** (19a).  
2. Steer **geometry / lattice** (and later BBs) with \(\nabla (f(M)-e)^2\) (19b).  
3. Rank honestly with \(\lvert\hat y-e\rvert\) (19c).

If 19a shows low BB/chemistry overlap, retrieval alone cannot recover true; steering + critic become mandatory (still valid inverse design).

## Data flow

```text
e_query
  → PropertyCloud nearest train MOF(s)   [neighbor start]
  → optional steer toward e_query        [19b, fixed N]
  → optional Stage-3 flow (Ablation 7)   [existing]
  → rank k by |ŷ - e_query|              [18 / 19c]
  → GenEval  (no true-CIF pick)
```

## Run (PRAGYA)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"

# 19a — overlap study (test queries vs energy neighbors)
bash after_break/ablation_19_atommof_bb/pragya/submit.sh analyze

# 19b — steer neighbors toward query energy (writes steered eval_gen-like pt)
bash after_break/ablation_19_atommof_bb/pragya/submit.sh steer

# 19c — after Ablation 18 ckpt exists, rank Ablation-7 k5 gens OR steered gens
python after_break/scripts/rank_by_property_critic.py \
  --run-dir $HYDRA_JOBS/singlerun/ablation_18_structure_critic/escn_critic \
  --gen-dir <steered_or_k5_dir> \
  --query-csv $ODAC_DATA_ROOT/test.csv \
  --output-dir <ranked_dir>
```

## Relation to AtomMOF

| AtomMOF | This ablation |
|---------|----------------|
| Input = BB graphs (+ adsorbate) | Start = energy neighbor; later MOFid BBs |
| Output = all-atom R, L | Steer R/L now; atom-flow later |
| FK + MLIP toward low energy | Steer toward **query** energy via critic/UMA |
| ODAC25 MOF–adsorbate poses | ODAC N≤150 bare frameworks + property |

We are **not** claiming AtomMOF already solved inverse design. We claim their all-atom + steer ideas are worth testing on our property→MOF objective.
