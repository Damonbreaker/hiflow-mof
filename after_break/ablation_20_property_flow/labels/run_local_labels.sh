#!/usr/bin/env bash
# Local label scan (HDD: few workers beat many). Resumable via scan_cache/.
D=/media/user/New/Jatin/fairhcem_dataset_filtered
L="$(cd "$(dirname "$0")" && pwd)"
cd "$L/../../.."
PYTHONPATH=/tmp/pylib exec /home/user/anaconda3/envs/ani/bin/python \
  after_break/ablation_20_property_flow/build_property_labels.py \
  --frames $D/odac25_categories/Nle150/all_frames.csv \
  --gcmc-dir $D/odac25_filtered_train/train/gcmc --gcmc-dir $D/val/gcmc \
  --ads-dir $D/odac25_filtered_train/train/mof_plus_adsorbate --ads-dir $D/val/mof_plus_adsorbate \
  --out "$L/mof_labels.csv" --workers "${WORKERS:-5}"
