# Ablation comparison: every ablation against Ablation 7

Reference: Ablation 7 (RetFlow). Nothing here is compared with CDVAE or CrystalFlow.

`registry.py` lists every ablation and how it can honestly be compared:

| kind | what | compared how |
|---|---|---|
| flow | produces crystals through the property-cloud generator (ab6, ab7_joint, ab7_pool, ab15/16/17 joint) | same 200 test queries, same metrics, paired difference to Ablation 7 (`pragya/eval_vs_ab7.pbs`) |
| prior | Stage 1/2 only (ab1-5, ab9-14, ab15/16/17 Stage 2) | own validation metrics next to the Ablation 7 Stage 2 run (`status_all.py`); becomes `flow` only if chained into Stage 3 |
| dataset | Ablation 7 on MP-20 (ab7_mp20) or N > 150 (ab8) | own rows with their own retrieval baseline |
| tool | critic / probes (ab18, ab21, ab22) | by what they rank or measure |

## Workflow (on PRAGYA, pipeline root)

```bash
H=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/cdvae_official/uma_aligned_pipeline/hydra/singlerun
# 1. what is finished, resumable, running, never started
python3 after_break/ablation_compare/status_all.py --jobs-root "$H" --qstat \
    --out after_break/ablation_compare/status.json --md after_break/ablation_compare/status.md
# 2. which commands continue the unfinished ones (dry run; --submit runs them)
python3 after_break/ablation_compare/continue_ablations.py --status after_break/ablation_compare/status.json
python3 after_break/ablation_compare/continue_ablations.py --status after_break/ablation_compare/status.json --start-missing
# 3. after the Ablation 7 paper job has finished: score every trained flow ablation like Ablation 7
SMOKE=1 bash after_break/ablation_compare/pragya/submit.sh eval        # 8 queries first (model types untested)
bash after_break/ablation_compare/pragya/submit.sh eval                # 200 queries
```

Result: `<ab7 stage3>/paper_q200/ablation_numbers.json` and `ablation_table.md` (same directory as the
Ablation 7 paper numbers, so retrieval-only and Ablation 7 rows are in the same table).

Notes
* A run is `done` when validation loss has not improved for 50 epochs (the early-stopping patience) or 3000
  epochs were reached; `resumable` runs continue from `last.ckpt` with the same submit command.
* The pool ablation (ab7_pool) was previously scored with the true structure in the pool and an oracle
  selection; `eval_vs_ab7.pbs` re-scores it with the standard query-only inference.
* Joint and trainable-encoder models go through `generate_property_cloud.py --run-dir`, which is generic
  (it loads the model from the run directory) but has not been run on those model types yet: use SMOKE=1.
* ab15_joint needs the fairchem1 dual-stack environment (preflight is built into the job).
