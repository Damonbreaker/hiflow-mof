#!/usr/bin/env bash
# Download HiFlow-MOF checkpoint bundle from GitHub Releases into checkpoints/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/checkpoints}"
TAG="${HIFLOW_RELEASE_TAG:-v0.1.0}"
REPO="${HIFLOW_GITHUB_REPO:-Damonbreaker/hiflow-mof}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"

mkdir -p "$DEST"
cd "$DEST"

echo "Downloading checkpoint bundle ${TAG} → $DEST"
if command -v curl >/dev/null 2>&1; then
  curl -L --fail -o hiflow-mof-checkpoints-${TAG}.zip \
    "${BASE}/hiflow-mof-checkpoints-${TAG}.zip"
elif command -v wget >/dev/null 2>&1; then
  wget -O hiflow-mof-checkpoints-${TAG}.zip \
    "${BASE}/hiflow-mof-checkpoints-${TAG}.zip"
else
  echo "Need curl or wget" >&2
  exit 1
fi

unzip -o "hiflow-mof-checkpoints-${TAG}.zip"
rm -f "hiflow-mof-checkpoints-${TAG}.zip"

if [[ -f SHA256SUMS ]]; then
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c SHA256SUMS
  else
    echo "sha256sum not found; skip verify (files extracted)"
  fi
fi

echo
echo "Installed:"
ls -lh lrf.pt ard.pt recipe_vocab.json moformer_ssl.pth 2>/dev/null || true
if [[ ! -f shcf.pt ]]; then
  echo
  echo "NOTE: shcf.pt is not in this bundle yet."
  echo "      Paper Flagship SHCF lives at hydra/singlerun/ablation_32_co2_wc_seq_phys/seq_phys_cfm.pt"
  echo "      After you have it:  cp seq_phys_cfm.pt $DEST/shcf.pt"
fi
echo "Done."
