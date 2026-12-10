# PRAGYA fast path — pick property + dual RetFlow (ASAP)

## What this does

1. **Screen (CPU, ~minutes–1 h)** — derive working capacity / CO₂–H₂O ratio, measure neighbour–true gaps for every candidate \(y\), write `results/screen/RANKING.md`.
2. **Dual RetFlow (GPU)** — train once on the chosen property; generate from **property neighbours** and **energy neighbours** in parallel; write `BEATS_PROPERTY_*.json` and `BEATS_NEIGHBOUR_*.json`.

Do **not** wait on H₂O jobs to finish before submitting **screen** — it is independent.

---

## 0) Sync code + labels to PRAGYA

From your laptop (adjust host/path):

```bash
# from local pipeline root
rsync -avz --relative \
  ./after_break/ablation_20_property_flow/derive_extended_labels.py \
  ./after_break/ablation_20_property_flow/screen_properties.py \
  ./after_break/ablation_20_property_flow/summarize_beats.py \
  ./after_break/ablation_20_property_flow/retrieval_property_baseline.py \
  ./after_break/ablation_20_property_flow/make_property_dataset.py \
  ./after_break/ablation_20_property_flow/pragya/ \
  ./after_break/ablation_20_property_flow/PRAGYA_FAST_PROPERTIES.md \
  USER@pragya:/path/to/uma_aligned_pipeline/

# labels + scan_cache (needed for working capacity)
rsync -avz after_break/ablation_20_property_flow/labels/mof_labels.csv \
  USER@pragya:/path/to/uma_aligned_pipeline/after_break/ablation_20_property_flow/labels/
rsync -avz after_break/ablation_20_property_flow/labels/scan_cache/ \
  USER@pragya:/path/to/uma_aligned_pipeline/after_break/ablation_20_property_flow/labels/scan_cache/
```

If `scan_cache` is already on PRAGYA from an earlier labels build, skip that rsync.

---

## 1) Screen (submit first — no GPU)

On PRAGYA:

```bash
cd /path/to/uma_aligned_pipeline
source /etc/profile.d/pbs.sh

bash after_break/ablation_20_property_flow/pragya/submit.sh screen
# → job ab20_screen
```

When done:

```bash
cat after_break/ablation_20_property_flow/results/screen/RANKING.md
# or
python3 -c "import json;print(json.load(open('after_break/ablation_20_property_flow/results/screen/RANKING.json'))['recommended'])"
```

**Manual CPU equivalent** (login node / interactive):

```bash
source pragya/common_env.sh   # or your JOINT_PYTHON env
export ABL20_ROOT=$PWD/after_break/ablation_20_property_flow

$JOINT_PYTHON -u after_break/ablation_20_property_flow/derive_extended_labels.py \
  --labels $ABL20_ROOT/labels/mof_labels.csv \
  --cache  $ABL20_ROOT/labels/scan_cache \
  --out    $ABL20_ROOT/labels/mof_labels_ext.csv

$JOINT_PYTHON -u after_break/ablation_20_property_flow/screen_properties.py \
  --frames-root data/odac_nle150 \
  --labels $ABL20_ROOT/labels/mof_labels_ext.csv \
  --out-dir $ABL20_ROOT/results/screen \
  --family-disjoint \
  --python "$JOINT_PYTHON"
```

---

## 2) Dual RetFlow on the recommended property

Example if ranking picks `eads_co2_min` (typical next target):

```bash
cd /path/to/uma_aligned_pipeline
source /etc/profile.d/pbs.sh

export ABL20_PROP=eads_co2_min          # or whatever RANKING.md says
export ABL20_FD=1
export ABL20_LABELS=$PWD/after_break/ablation_20_property_flow/labels/mof_labels_ext.csv
# optional if DFT train.pt is not under data/odac_nle150:
# export ABL20_DFT_TRAIN_CACHE=$PWD/data/odac_nle150/train.pt

FORCE=1 bash after_break/ablation_20_property_flow/pragya/submit.sh dual_beats
```

Jobs: `ab20_prep` → `ab20_s2` → `ab20_s3` + `ab20_crit_escn` → parallel `ab20_pstart` + `ab20_estart`.

### If H₂O train already exists and you only want dual gen on H₂O

```bash
export ABL20_PROP=h2o_up_mean ABL20_FD=1
FORCE=1 bash after_break/ablation_20_property_flow/pragya/submit.sh property_start
FORCE=1 bash after_break/ablation_20_property_flow/pragya/submit.sh energy_start
```

(Requires Stage-3 ckpt + critic already finished for that prop.)

---

## 3) Read results

```bash
cat after_break/ablation_20_property_flow/BEATS_PROPERTY_${ABL20_PROP}_fd.json
cat after_break/ablation_20_property_flow/BEATS_NEIGHBOUR_${ABL20_PROP}_fd.json
qstat -u $USER | grep ab20
```

| File | Win condition |
|---|---|
| `BEATS_NEIGHBOUR_*` | `frac_sur_unseen > 0.5` (energy start) |
| `BEATS_PROPERTY_*` | `frac_sur_hard > 0.5` and easy ≳ 0.4 (property start) |

---

## 4) Fast property menu (no new DFT)

| Property | Source | Screen? |
|---|---|---|
| `h2o_up_mean` / `co2_up_*` / `eads_*` | `mof_labels.csv` | yes |
| `co2_wc_5_50` / `co2_up_5k` | `derive` + scan_cache | yes |
| `co2_h2o_log_ratio` | derive from means | yes |
| Henry / Widom | UMA+widom later | not in this screen |

---

## Parallel with current H₂O jobs

Keep `197384–197386` running. Submit **screen** now. When screen recommends a prop ≠ H₂O, submit **dual_beats** for that prop without cancelling H₂O.
