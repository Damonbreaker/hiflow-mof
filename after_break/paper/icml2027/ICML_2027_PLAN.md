# ICML 2027 Execution Plan — HiFlow-MOF

**Primary target:** ICML 2027  
**Deadlines:** Abstract **Jan 14, 2027 AoE** · Paper **Jan 22, 2027 AoE**  
**Manuscript:** `after_break/paper/icml2027/main.tex`  
**Constraint:** Do not touch Springer Nature draft except BibTeX sync if needed. Do not overwrite Flagship checkpoints or HardFlow experiment jobs mid-run.

---

## Sprint 1 — Dec 10–12 · Submission-ready draft polish — **COMPLETE**

- Synced HardFlow results to **N=500** JSON (`ablation_hardflow_ab32.json`).
- Fixed all **7 corrupted BibTeX** entries + brace-protected acronyms in `references.bib`.
- Reconciled numerical/text inconsistencies (524 vs 537, Table 2 vs 3, S=25 vs S=20, ASE vs HardFlow floors, RMSD `0.000`, leaked IDs).
- Fixed figure overlaps; regenerated and copied into `icml2027/image/`.
- Enforced **strict ≤8-page** double-blind ICML layout (`\icmlanontrue`).
- Elevated ML narrative (scale barrier / novelty Pareto / anti-reward-hacking).
- Related Work **capability matrix**, Impact Statement, Appendix (S1 + baselines + crystallographic grid + reproducibility note).

## Sprint 2 — Dec 12–14 · Pore / crystal realism audit — **COMPLETE**

- Pure `pymatgen` + `scipy` Monte Carlo audit of the **524 strictly novel** Flagship MOFs vs ARC-MOF ($n{=}500$).
- Metrics: density, He/$\mathrm{CO}_2$ void fractions ($r_p{=}1.20$ / $1.65$\,\AA{}), LCD proxy, atom count, $d_{\min}$.
- Artifact: `icml_baselines/eval_pore_realism.json` + `fig_pore_realism_audit.pdf` (ARC vs Strict Novel only; **dropped** incomplete `shcf` $n{=}9$).
- Integrated into `main.tex` as a short Sec. 3.5 paragraph + Appendix pore figure/table.

## Sprint 3 — Dec 14–18 · Scale UMA paired benchmark — **COMPLETE**

- Scaled paired UMA-s-1p2/ODAC panel to **$n{=}60$** strictly novel MOFs ($240/240$ rows OK).
- Arms: As-Assembled, Uncoupled Chunk Flow, SHCF (Ours), SHCF + HardFlow ($t_{\mathrm{start}}{=}0.50$).
- Headline: $F_0$ $12.34\!\rightarrow\!10.30$\,eV\,\AA$^{-1}$; $37/60$ wins; Wilcoxon $p{=}0.0066$; SHCF+HardFlow preserves $F_0$ and lifts FIRE conv.\ $93.3\%\!\rightarrow\!96.7\%$.
- Artifact: `icml_baselines/uma_scaled_60_summary.json` → primary UMA table (Table 5).
- Leave-one-out $n{=}19$ architectural ablation retained in Sec. 4 (compact table + Fig. 3).

## Sprint 4 — Dec 19 – Jan 8 · Review readiness — **IN PROGRESS**

- Mock-reviewer polish pass applied (Fig. 1/5a/7b/8; Sec. 3.5 HardFlow/FIRE explanations; Appendix A/B FloatBarrier + expanded Table S1 + pore protocol; DOI verify).
- Remaining: full mock ICML review (clarity, novelty, rigor, reproducibility).
- Claim-to-JSON audit (every bold number → artifact path).
- Anonymous public code skeleton: `hiflow-mof` (no author IDs; README + entry points).

## Sprint 5 — Jan 9–22 · Freeze & submit

- **Freeze experiments Dec 20** (no new training after this date except bugfix that does not change claims).
- Abstract submission **Jan 14 AoE**.
- Final PDF **Jan 22 AoE**.

---

## Non-goals (explicit)

- No Weight-Space Programming / RAM claims unless held-out metrics improve.
- No joint lattice–coordinate flow claims.
- No 3D-pore JEPA claims.
- No Springer Nature content work during Sprints 1–5 except optional BibTeX sync.
- Never call the geometric pore audit “Zeo++” (it is `pymatgen`/`scipy` Monte Carlo).
