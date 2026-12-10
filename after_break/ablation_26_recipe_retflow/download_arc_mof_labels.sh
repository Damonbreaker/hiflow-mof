#!/usr/bin/env bash
# Download LEMO-style ARC-MOF process labels (no full CIF dump).
# Zenodo record: https://zenodo.org/records/16802743
# If curl gets HTTP 403 (common on locked networks), download in a browser
# and place files under data/arc_mof/, then re-run prepare_arc_property_table.py.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$ROOT/data/arc_mof}"
mkdir -p "$OUT"
BASE="https://zenodo.org/records/16802743/files"
UA="Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"
echo "Downloading ARC-MOF adsorption / geometry tables into $OUT"
fail=0
for f in overall_process.csv geometric_properties.csv all_topology_lists.csv \
         post_comb_vsa-CO2.csv post_comb_vsa-N2.csv; do
  if [ -f "$OUT/$f" ]; then
    echo "skip $f (exists)"
  else
    echo "get $f ..."
    if ! curl -L --fail --retry 3 -A "$UA" -o "$OUT/$f" "$BASE/$f?download=1"; then
      echo "FAILED $f — open $BASE/$f?download=1 in a browser and save to $OUT/$f"
      fail=1
      rm -f "$OUT/$f"
    fi
  fi
done
ls -lh "$OUT" || true
if [ "$fail" -ne 0 ]; then
  echo "Partial download. Manual Zenodo fetch required for missing files."
  exit 1
fi
echo "Done. Next: python after_break/ablation_26_recipe_retflow/prepare_arc_property_table.py --arc-dir $OUT"
