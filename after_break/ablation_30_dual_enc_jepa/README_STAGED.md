# Ab30 STAGED — Goal2 → Goal1 → Finetune (combined goal)

## Curriculum

| Stage | Script | What |
|-------|--------|------|
| **A Goal2** | `train_goal2.py` | true MOFid → encoder → 3 heads (`exact_cls`) |
| **B Goal1** | `train_goal1.py` | neighbour + y → ẑ ≈ z\* JEPA (`val_jepa`) |
| **C Finetune** | `train_finetune_inv.py` | ẑ → bridge → Goal2 heads **init from A, trainable**; Goal1 frozen |
| **Gen** | `generate_staged.py` | kNN neighbours → combined → recipe |

## Laptop → Pragya

```bash
cd /media/user/New/Jatin/phd/uma_aligned_pipeline/uma_aligned_pipeline
export PRAGYA_HOST=chz258281@pragya.iitd.ac.in
export PRAGYA_ROOT=/home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
bash after_break/ablation_30_dual_enc_jepa/pragya/sync_staged.sh
```

## Pragya (one shot)

```bash
cd /home/chemical/phd/chz258281/~scratch/Jatin/Proj1/uma_aligned_pipeline
source /etc/profile.d/pbs.sh 2>/dev/null || true
export PIPELINE_ROOT=$PWD
# needs Ab29 pairs already present
bash after_break/ablation_30_dual_enc_jepa/pragya/submit_staged.sh all
```

## Watch

```bash
qstat -u $USER
tail -f after_break/ablation_30_dual_enc_jepa/logs/goal2.log
tail -f after_break/ablation_30_dual_enc_jepa/logs/goal1.log
tail -f after_break/ablation_30_dual_enc_jepa/logs/finetune.log
# after gen:
# exact_recipe in results/pred_staged_co2_wc.csv
```

## Score

```bash
PY=$JOINT_PYTHON   # or crystalflow/uma python
$PY - <<'PY'
import pandas as pd
df=pd.read_csv("after_break/ablation_30_dual_enc_jepa/results/pred_staged_co2_wc.csv")
print("n",len(df),"exact",df.exact_recipe.mean())
print("metal",df.metal_ok.mean(),"linker",df.linker_ok.mean(),"topo",df.topo_ok.mean())
print(df.pred_mofid.value_counts().head(8))
PY
```
