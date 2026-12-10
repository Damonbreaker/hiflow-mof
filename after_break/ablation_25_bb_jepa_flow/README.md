# Ablation 25 — BB-JEPA + property-conditioned flow (beats retrieval)

**Status:** design locked for implementation. Builds on Polymer-JEPA
([Digital Discovery 2025](https://pubs.rsc.org/dd/article/5/2/819/889150/Joint-embedding-predictive-architecture-for-self)),
Ablation 21 SBU graphs, Ablation 20 property RetFlow, and the closed-negative
Ablation 24 **atom**-JEPA.

**Goal:** show generated structures beat the retrieved neighbour on a
**non-compositional** \(y\) (uptake / eads / CO₂–H₂O ratio), using
**building-block graphs** (not atoms) so the MPNN sees metals/linkers/topology
directly.

---

## Why this is different from failed Ablation 24

| Ablation 24 (negative) | Ablation 25 (this) |
|---|---|
| Atom / hier nodes | **SBU / building-block nodes** (Ab21 `sbu.py`) |
| Condition mostly on **total energy** | Condition on **adsorption \(y\)** + elevated / noisy \(y\) |
| Neighbour already ≈ target on energy | Force **gap** on \(y\) so predictor must move |
| Latent → \(N\), \(K\), energy heads | Latent → BB-level globals + **all-atom flow** decode |
| Stopped at latent prior vs \(k\)NN | End-to-end **structure** scored by critic / Widom |

---

## Part A — Conditioning protocols that create room to beat retrieval

Property-nearest neighbours **saturate** \(y\) (~93–98% within \(\varepsilon\)).
Energy-nearest leave headroom but \(y\) is not the retrieval key. Use:

### A1. Elevated / shifted target (preferred stress test)

1. Retrieve \(k=5\) neighbours by property \(y\) (or energy if needed for \(N\)).
2. Condition the JEPA predictor **and** the flow on
   \[
   y_{\mathrm{cond}} = y^\star + \delta,\quad
   \delta \sim \mathrm{Uniform}[\delta_{\min},\delta_{\max}]
   \]
   or a fixed elevation \(\delta = c\cdot\mathrm{MAD}(y)\) (e.g. \(c\in\{0.5,1,2\}\)).
3. Score: is \(\hat M\) closer to **true** \(y^\star\) (or to elevated \(y_{\mathrm{cond}}\))
   than the neighbour?  
   - Closer to \(y_{\mathrm{cond}}\) than neighbour → conditioner is read.  
   - Closer to true \(y^\star\) than neighbour on hard queries → useful refinement.

### A2. Sub-target pool sampling (deployment-compatible)

1. Desired \(y^\star\).
2. Pool \(P = \{M : |y(M)-y^\star| \le \tau\}\) (property cloud).
3. Sample \(y_{\mathrm{cond}}\) from the **empirical distribution of \(y\) in \(P\)**
   with \(\mathrm{Var}(y_{\mathrm{cond}}) < \mathrm{Var}_{\mathrm{global}}(y)\)
   (or sample a random pool member’s \(y\) as condition while starting geometry
   from another member).
4. Flow must move geometry under a **nearby but not identical** condition →
   not pure copy.

### A3. Mismatched start (Ablation 20 energy-start)

Keep as control: energy neighbour + condition on \(y^\star\).

**Paper table:** A1 / A2 / A3 × retrieval-only vs RetFlow-BB.

---

## Part B — Architecture (two rows)

```
                    y*  (or y_cond from A1/A2)
                         │
         ┌───────────────┼───────────────┐
         ▼               ▼               ▼
   property cloud   neighbour M_n    true M* (train only)
   pick k=5              │               │
                         ▼               ▼
              ┌──── BB-MPNN_ctx ──┐  ┌── BB-MPNN_tgt (EMA) ──┐
              │  SBU graph of M_n │  │  SBU graph of M*      │
              └────────┬──────────┘  └──────────┬────────────┘
                       │ z_n                    │ z*  (stopgrad / EMA)
                       ▼                        │
              JEPA predictor P_θ(z_n, y_cond,  │
                   pos/BB tokens) ──────────────┘
                       │ ẑ → align to z*   (Polymer-JEPA style MSE)
                       │
         ┌─────────────┼──────────────────────────┐
         ▼             ▼                          ▼
   heads: bag(BB)   lattice (a,b,c,α,β,γ)    optional N / K
   composition      cell volume             eads / uptake
         │
         │  blend: start = M_n geometry + partial globals from heads
         ▼
   Flow-matching transformer (BB-aware or atom decode)
      velocity heads: atom_type / frac_coords / lattice
      condition: ẑ , y_cond , predicted globals
         │
         ▼
      M̂  +  head ŷ(M̂) ≈ y_cond   (consistency)
```

### B1. Graph = building blocks (trainable MPNN)

Reuse / extend Ablation 21:

- Nodes: metal cluster / linker / (guest dropped)
- Edges: bonded SBU pairs + cutoff on centroids
- Backbone: PaiNN or scalar MPNN (**all weights trainable** — not frozen UMA)
- Pool: attention / kind-aware mean → \(z \in \mathbb{R}^d\)

Why BB: Ab23 showed energy neighbours differ in ~66–80% of metals/linkers/topo;
atom JEPA drowned in local noise. Polymer-JEPA masks **motifs**; here the “motif”
is already an SBU.

### B2. JEPA row (Polymer-JEPA analogue)

| Polymer-JEPA | Ablation 25 |
|---|---|
| Context subgraph \(s_x\) | Neighbour BB encoding \(z_n\) |
| Target subgraph \(s_y\) | True MOF encoding \(z^\star\) (EMA teacher) |
| Condition: positional tokens | Condition: **\(y_{\mathrm{cond}}\)** + BB-type / count tokens of neighbour |
| Loss: \(\|P(s_x)-s_y\|_2^2\) | \(\|P_\theta(z_n,y_{\mathrm{cond}})-z^\star\|_2^2\) |

Plus auxiliary heads on \(\hat z\) (and on \(z^\star\) for teacher sanity):

- element bag / metal & linker type histogram  
- lattice parameters  
- \(\log N\), block counts  
- optional: same \(y\) as critic target  

### B3. Flow row (structure generation)

- **Source:** neighbour fractional coords / lattice / atom types (as RetFlow today).
- **Condition:** \(\hat z\), \(y_{\mathrm{cond}}\), and **partial** predicted globals
  (CFG dropout on each channel, like Ab20 `cond_dropout`).
- **Velocity network:** keep UMA-backed RetFlow **or** a lighter transformer on
  atoms with BB tokens concatenated (phase 2). Phase 1: **plug \(\hat z\) + \(y\)
  into existing Stage-3 conditioner** to isolate JEPA gain without rewriting flow.
- **Extra head:** \(ŷ(\hat M)\) trained to match \(y_{\mathrm{cond}}\) (surrogate
  consistency; evaluate with held-out critic).

---

## Success metrics (go / no-go)

| Gate | Metric | Pass |
|---|---|---|
| G0 | BB encoder: centred pool spread vs composition / UMA | BB better on Ab21 diagnostics |
| G1 | JEPA: \(z\)-MSE vs copy and vs \(y\)-only MLP on **novel** pairs | beats both |
| G2 | Heads: lattice / composition MAE better than neighbour-copy | clear margin |
| G3 | **Beats neighbour on \(y\)** (unseen, A1 or A3): `frac_sur > 0.5` | **paper objective** |
| G4 | A2 deployment: hard-subset beats + easy no-harm | as Ab20 property-start |

If G1 fails with BB graphs → stop (same as Ab24). Do **not** scale atom JEPA again.

---

## Phased implementation (ASAP-friendly)

### Phase 0 — data (reuse)

- Ab21 `cg_*.pt` caches + Ab20 `mof_labels_ext.csv`
- Pairs: query ↔ \(k\) property or energy neighbours, family-disjoint
- Write `pairs_{train,val,test}.pt` with \((M_n, M^\star, y^\star, y_{\mathrm{cond}})\)

### Phase 1 — BB-JEPA only (no new flow)  **first GPU week**

- Trainable BB-MPNN ctx + EMA tgt
- Predictor \(P(z_n, y_{\mathrm{cond}})\)
- Heads: lattice, composition bag, \(y\)
- Protocols A1 (elevated) and A3 (energy start)
- Gate G0–G2

### Phase 2 — attach to RetFlow conditioner

- Feed \(\hat z\) (and globals) into Ab20 Stage-3 as extra condition channels
- Gen under A1/A3; score with existing `score_generated.py` / `summarize_beats.py`
- Gate G3

### Phase 3 — BB-native flow velocities (optional)

- Only if Phase 2 passes G3 but atom flow is the bottleneck
- Velocity heads that edit BB placement / linker identity then refine atoms

---

## Relation to current PRAGYA firefight

| Now | Ablation 25 |
|---|---|
| Fix `ABL20_N_TOL=10`, finish H₂O / ratio BEATS | Independent design track |
| If Ab20 G3 already passes | Ab25 becomes “BB upgrade” paper extension |
| If Ab20 G3 fails | Ab25 is the §4 hierarchical path with a clear JEPA+flow recipe |

**Do not** block Ab20 gen/score on Ab25. Run Phase 1 after BEATS files exist or in parallel on a free GPU queue.

---

## File plan (when implementing)

```
after_break/ablation_25_bb_jepa_flow/
  README.md              ← this file
  build_pairs.py         # neighbour pairs + y_cond (A1/A2/A3)
  bb_encoder.py          # wrap/extend ab21 cg_model
  jepa_bb.py             # ctx/tgt/predictor + heads
  train_jepa_bb.py
  attach_retflow_cond.py # Phase 2 conditioner hook
  pragya/{env,submit,*.pbs}.sh
  tests/smoke_ablation25.py
```

---

## One-sentence claim (if gates pass)

*A building-block JEPA, conditioned on an elevated or pool-sampled adsorption
property, maps retrieved MOF neighbours toward the true framework latent; a
property-conditioned flow starting from those neighbours then yields structures
whose predicted uptake beats retrieval-only baselines.*
