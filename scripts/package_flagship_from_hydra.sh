#!/usr/bin/env bash
# Copy / rename Flagship weights from a local hydra/singlerun tree into checkpoints/,
# then optionally upload them to the GitHub Release.
#
# Usage (on a machine that can see PRAGYA / IITD hydra outputs):
#   export HYDRA_JOBS=/path/to/hydra
#   bash scripts/package_flagship_from_hydra.sh
#   bash scripts/package_flagship_from_hydra.sh --upload   # needs gh auth
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
HYDRA="${HYDRA_JOBS:-${PIPELINE_ROOT:-}/hydra}"
DEST="$ROOT/checkpoints"
TAG="${HIFLOW_RELEASE_TAG:-v0.1.0}"
UPLOAD=0
[[ "${1:-}" == "--upload" ]] && UPLOAD=1

if [[ -z "${HYDRA}" || ! -d "$HYDRA/singlerun" ]]; then
  echo "Set HYDRA_JOBS to the hydra root that contains singlerun/" >&2
  exit 1
fi

A30="$HYDRA/singlerun/ablation_30_co2_wc_staged"
A32="$HYDRA/singlerun/ablation_32_abl_no_strain_prior"

# Prefer the exact Flagship CFM noise + matching AR decoder.
LRF_SRC="${A30}/goal1_cfm_noise.pt"
if [[ -f "${A30}/goal2_ar.pt" ]]; then
  ARD_SRC="${A30}/goal2_ar.pt"
elif [[ -f "${A30}/goal2.pt" ]]; then
  ARD_SRC="${A30}/goal2.pt"
elif [[ -f "${A30}/goal2_mof.pt" ]]; then
  ARD_SRC="${A30}/goal2_mof.pt"
else
  ARD_SRC=""
fi
SHCF_SRC="${A32}/seq_phys_cfm.pt"
VOCAB_SRC=""
for c in "${A30}/vocab_ar.json" "${A30}/vocab.json"; do
  [[ -f "$c" ]] && VOCAB_SRC=$c && break
done
HEAD_SRC="${A30}/recipe_prop_head.pt"

mkdir -p "$DEST"
need() { [[ -f "$1" ]] || { echo "MISSING: $1" >&2; exit 1; }; }
need "$LRF_SRC"
need "$ARD_SRC"
need "$SHCF_SRC"

cp -f "$LRF_SRC" "$DEST/lrf.pt"
cp -f "$ARD_SRC" "$DEST/ard.pt"
cp -f "$SHCF_SRC" "$DEST/shcf.pt"
[[ -n "$VOCAB_SRC" ]] && cp -f "$VOCAB_SRC" "$DEST/recipe_vocab.json"
[[ -f "$HEAD_SRC" ]] && cp -f "$HEAD_SRC" "$DEST/recipe_prop_head.pt"

cd "$DEST"
sha256sum lrf.pt ard.pt shcf.pt ${VOCAB_SRC:+recipe_vocab.json} ${HEAD_SRC:+recipe_prop_head.pt} > SHA256SUMS.flagship
echo "Packaged Flagship weights into $DEST"
ls -lh lrf.pt ard.pt shcf.pt

if [[ "$UPLOAD" -eq 1 ]]; then
  command -v gh >/dev/null || { echo "gh CLI required for --upload" >&2; exit 1; }
  gh release upload "$TAG" \
    "$DEST/lrf.pt" "$DEST/ard.pt" "$DEST/shcf.pt" \
    ${VOCAB_SRC:+"$DEST/recipe_vocab.json"} \
    ${HEAD_SRC:+"$DEST/recipe_prop_head.pt"} \
    "$DEST/SHA256SUMS.flagship" \
    --clobber
  echo "Uploaded to release $TAG"
fi
