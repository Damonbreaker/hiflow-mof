# Ablation 19 — End-to-End RUNBOOK (Crystal-Graph Differentiation + Energy-Gradient Targeting)

**Paper story:**
- **Ablation 7** = energy-neighbor atomistic flow baseline.
- **Ablation 19 (`bb_flow`)** showed element-set BB fallback saturates (`mean_bb_jaccard = 1.0`), picking identical neighbor compositions to `bridge` (`comp_valid = 0.395`), though Stage-3 atom flow improved geometry (`wdist_density`: `1.229 → 0.527`, `struct_valid`: `0.98 → 1.00`).
- **Ablation 19 Climax v2 (`graph_e2e`)** replaces saturated element sets and collapsed mean-pool UMA (`cos ≈ 0.987`) with **MPNN Crystal-Graph Differentiation + Query-Energy Gradient Ascent / Targeting → Stage-3 Atom Flow → Honest UMA Top-1**:
  1. **Crystal-Graph Representation (`crystal_graph_index.pt`)**: Role-resolved UMA `l0_l1_l2` moments (`metal`, `heteroatom`, `organic`, per-channel `std`) + periodic radial-chemical edge histograms (`M-X`, `X-X`, `M-M`) + exact stoichiometry & cell scalars, with MaxMin diverse selection across the same-$N$ energy pool (`pool=48`).
  2. **Validation-Gated Latent Energy Ascent (`graph_energy_ascent.pt`)**: Contrastive crystal-graph compatibility scorer $S_\theta(\psi(G), e_{\text{query}}, N)$ + $K$-step differentiable gradient ascent $z_{t+1} = z_t + \eta_t \nabla_z U_\omega(z_t; \psi(G_{\text{nbr}}), e_{\text{query}}, e_{\text{nbr}}, N)$ trained through frozen Stage-2 heads on `train` and **strictly gated on held-out `val`** (`use_graph_scorer`, `use_latent_ascent` auto-disable if val does not strictly improve).
  3. **Live MPNN Physical Crystal-Graph Targeting (`UMACrystalGraphTargeter`)**: Moves each neighbor crystal graph $G_0 \to G^{\text{target}}$ along live `uma-s-1p2` (`task="odac"`) forces & virial stress via barrier-protected damped Gauss–Newton / Polyak steps on $-\frac{1}{2}(E_{\text{UMA}}(G) - e_{\text{query}})^2$ (monotonic $|E_{\text{UMA}} - e_{\text{query}}|$ and clash-free $d_{\min}$ guaranteed), then re-extracts live `[N, 384]` `l0_l1_l2` UMA node features on $G^{\text{target}}$.
  4. **Stage-3 Atom Flow + Honest UMA Top-1**: Integrates 100-step Stage-3 ODE from $G^{\text{target}} \to \hat{G}$, scores all candidates by $|E_{\text{UMA}}(\hat{G}) - e_{\text{query}}|$ (replacing broken Ab18 `19c`), and writes:
     - `targeted_pre_flow_k5_q200/eval_gen.pt` (`1000` targeted crystal graphs pre-flow)
     - `graph_target_flow_k5_q200/eval_gen.pt` (`1000` targeted + Stage-3 flowed crystals)
     - `graph_target_flow_top1_uma_q200/eval_gen.pt` (`200` honest top-1 per query by $|E_{\text{UMA}} - e_{\text{query}}|$)

---

## A) Sync from PC → PRAGYA

```bash
PC=/media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
REMOTE='chz258281@pragya.iitd.ac.in'
PIPE_R='~/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline'

scp "$PC/after_break/crystal_graph_utils.py" \
    "$PC/after_break/graph_energy_ascent.py" \
    "$PC/after_break/ablation_19_RUNBOOK.md" \
    "$REMOTE:$PIPE_R/after_break/"

scp "$PC/after_break/scripts/build_crystal_graph_index.py" \
    "$PC/after_break/scripts/train_graph_energy_ascent.py" \
    "$PC/after_break/scripts/generate_targeted_graph_flow.py" \
    "$PC/after_break/scripts/compare_ablation19_results.py" \
    "$REMOTE:$PIPE_R/after_break/scripts/"

scp -r "$PC/after_break/ablation_19d_atomflow/pragya" \
    "$REMOTE:$PIPE_R/after_break/ablation_19d_atomflow/"
```

---

## B) Submit End-to-End on PRAGYA (One Command)

```bash
cd "$HOME/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline"
chmod +x after_break/ablation_19d_atomflow/pragya/*.sh

# Submits 1 GPU job (index + val-gated ascent + UMA graph target + Stage-3 flow + UMA top-1)
# chained via PBS depend=afterok into 12h CPU GenEval + comparison table:
bash after_break/ablation_19d_atomflow/pragya/submit.sh graph_e2e
```

---

## C) Monitor & Inspect Results

```bash
qstat -u "$USER" | grep ab19d
tail -f after_break/ablation_19d_atomflow/logs/graph_target_flow.log
# after GPU job completes and GenEval runs:
tail -f after_break/ablation_19d_atomflow/logs/geneval_graph_all.log

# Key JSON artifacts:
cat after_break/ablation_19d_atomflow/results/crystal_graph_diagnostics.json
cat after_break/ablation_19d_atomflow/results/ascent_val_report.json
cat after_break/ablation_19d_atomflow/results/graph_target_flow_k5_q200/graph_target_flow_summary.json
cat after_break/ablation_19d_atomflow/results/ablation19_comparison.json
```

---

## D) Flow drift diagnostics and blend sweep

First `graph_e2e` run (200 queries, k=5) gave a UMA mean error of 13.0 eV for the neighbour, 7.6 eV after targeting, 18.3 eV after the flow and 8.6 eV for the UMA-ranked top-1. The flow moves crystals away from the energy that targeting reached.

```bash
# 1) per-stage table for the finished run (CPU, seconds)
python after_break/scripts/analyze_graph_target_runs.py \
    after_break/ablation_19d_atomflow/results/graph_target_flow_k5_q200

# 2) blend sweep + UMA polish (+ frozen-types pass) and the Ablation-7 baseline, in parallel
bash after_break/ablation_19d_atomflow/pragya/submit.sh diag
```

- `graph_sweep.pbs` reuses `targeted_pre_flow_k5_q200`, so no live targeting. Pass 1 sweeps `ABL19D_SWEEP` (default `1.0:1.0,0.8:1.0,0.6:1.0,0.8:0.8,0.6:0.6`, each `coord/lattice weight : type weight` on the targeted graph; 1.0 keeps it exactly) on the first `ABL19D_SWEEP_QUERIES` queries (default 40). Pass 2 repeats `ABL19D_SWEEP_FROZEN` with `--freeze-types`. `ABL19D_POLISH` (default 6) adds UMA energy-gradient steps on each flowed crystal.
- Outputs: `results/sweep_q40*/graph_target_flow_k5_q40_c<cw>_t<tw>/` (flow), `graph_target_flow_top1_uma_q40_c.._t..` (top-1), `graph_target_flow_polished_*` (after polish), `sweep_summary.json`, and `results/sweep_q40_analysis.txt`.
- Each `queries.json` row now also has `type_change_frac`, `vol_ratio_flow_over_targeted` and `rms_disp_A`. The analysis prints their rank correlation with the energy drift, which tells whether types, cell volume or coordinates cause it.
- `targeted_pre_flow_top1_q*/` is the flow-free best-of-k baseline (targeted graphs only, UMA-ranked).
- `ab7_uma_baseline.pbs` writes `results/ab7_uma_singlepoint_<dir>.json`: the unrelaxed UMA error of the Ablation-7 generations on the same queries.

Reading the sweep:
- If post-flow error at `1.0:1.0` is near the pre-flow error, the 60/40 blend caused the drift. Pick the largest weight that still keeps novelty. Check `graph_cos`/RMS displacement so the output is not just the targeted neighbour.
- If it stays high at `1.0:1.0`, the ODE itself moves crystals off the energy surface. Use the polished numbers, or add energy guidance inside the ODE.
- Compare `mae_uma_top1_eV` and `mae_uma_polished_top1_eV` against the flow-free best-of-k and the Ablation-7 number before any claim.
