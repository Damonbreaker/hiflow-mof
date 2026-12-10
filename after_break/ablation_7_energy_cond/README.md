# Ablation 7 — total-energy condition

CrystalFlow expands a scalar property with 50 fixed Gaussian basis functions and concatenates that vector with the structure code. This run does the same with ODAC `energy_total`.

The atom-count head does not read the energy. Total energy and atom count are almost the same signal (correlation about −0.98), so feeding energy into N would repeat the leakage from the earlier energy-conditioned count head.

Stage 2 trains composition and lattice on `[z | 50 Gaussians]` of the target crystal's total energy. The N head and compressor warm-start from ablation-1 Stage 1. The lattice and composition input layers are new (384 → 434) and train from scratch.

Stage 3 keeps the ablation-6 property cloud as the coordinate start. The flow condition is the same 434-vector. During training that energy is the target crystal's energy. At generation it is the query energy you asked for, while z and the starting geometry still come from the retrieved neighbor.

Submit Stage 2 first. Submit Stage 3 only after Stage 2 prints `Ablation-7 Stage 2 done`. Leave the ablation-6 Stage 3 job running.

## Paper evidence (RetFlow tables)

The manuscript in `paper/springer-nature/sn-article.tex` calls this method RetFlow. Its tables are filled from one cluster job:

```bash
bash after_break/ablation_7_energy_cond/pragya/submit.sh paper      # GEN_QUERIES=200, all variants
ONLY="retrieval flow" bash after_break/ablation_7_energy_cond/pragya/submit.sh paper   # subset / resume
```

`paper_eval.pbs` writes `$ABL7_STAGE3_DIR/paper_q200/<variant>/` for `retrieval`, `flow`, `steps20`, `steps5`, `w0`, `w03`, `w10`, `shuffle`, plus `<variant>_top1/` (closest-energy neighbour per query, query-side selection only). Each gets GenEval (SMACT and `--ignore-smact`) and an unrelaxed UMA single-point file; `retrieval` and `flow` also get a UMA relaxation of the closest-energy candidates (`RELAX=0` skips). `real_test/` scores 1,000 real test crystals with the same metrics (`build_real_reference.py`, `REAL_REF=0` skips): the SMACT ceiling and noise floor for the validity table. `paper_summarize_ab7.py` then writes `paper_numbers.json`.

Locally, copy that file next to the paper and run

```bash
cd after_break/paper/springer-nature
python fill_paper_tables.py --tex sn-article.tex --numbers paper_numbers.json
tectonic sn-article.tex
```

Red `TBD` entries in the PDF are the numbers not yet measured. `retrieval` is the baseline that every flow claim must beat. Nothing in this chain ranks candidates with the true test crystal.
