#!/usr/bin/env bash
# Copy FairChem ODAC N<=150 CDVAE-style CSVs into this joint pipeline clone.
#
# Default SRC (PC): /home/user/odac_cdvae_data/odac_nle150
# On Pragya, set SRC to wherever those CSVs already live, e.g.:
#   SRC=$HOME/~scratch/Jatin/Proj1/odac25_uma/cdvae_mp20_paper/cdvae_upstream/data/odac_nle150 \
#     bash pragya/install_odac_nle150_joint_data.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="${SRC:-/home/user/odac_cdvae_data/odac_nle150}"
DST="${ROOT}/data/odac_nle150"

for f in train.csv val.csv test.csv; do
  if [[ ! -f "${SRC}/${f}" ]]; then
    echo "ERROR: missing ${SRC}/${f}" >&2
    echo "Build/rsync CSVs first, or set SRC= to that folder." >&2
    exit 1
  fi
done

mkdir -p "${DST}"
cp -v "${SRC}/train.csv" "${SRC}/val.csv" "${SRC}/test.csv" "${DST}/"
[[ -f "${SRC}/meta.json" ]] && cp -v "${SRC}/meta.json" "${DST}/" || true
# Drop cached .pt so preprocess rebuilds for this dataset
rm -f "${DST}"/train.pt "${DST}"/val.pt "${DST}"/test.pt

echo "Installed ODAC N<=150 CSVs → ${DST}"
wc -l "${DST}"/*.csv

echo
echo "Also need UMA caches (joint format: material_ids + node_embeddings):"
echo "  ${ROOT}/outputs/uma_embeddings/odac_nle150/train_uma_l012.pt"
echo "  ${ROOT}/outputs/uma_embeddings/odac_nle150/val_uma_l012.pt"
echo "  ${ROOT}/outputs/uma_embeddings/odac_nle150/test_uma_l012.pt"
