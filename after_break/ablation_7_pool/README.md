# Ablation 7 pool (random energy-pool starts)

Same as ablation 7 / joint, but the flow start is drawn uniformly from a
**same-N energy pool** (default size 50) instead of the single nearest
neighbor. The true crystal is allowed in the pool when it is in the train
cloud (training) or via `--include-true` at generation.

Inference: draw 5 starts from the pool (true may be among them), run the
flow, then `select_closest_candidate.py` keeps the generated crystal
closest to the true structure.

```bash
bash after_break/ablation_7_pool/pragya/submit.sh stage3
bash after_break/ablation_7_pool/pragya/submit.sh joint
# after a done banner:
bash after_break/ablation_7_pool/pragya/submit.sh gen stage3
bash after_break/ablation_7_pool/pragya/submit.sh gen joint
```
