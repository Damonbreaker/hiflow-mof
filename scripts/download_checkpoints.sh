#!/usr/bin/env bash
# Download Flagship HiFlow-MOF weights from GitHub Releases into checkpoints/.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$ROOT/checkpoints}"
TAG="${HIFLOW_RELEASE_TAG:-v0.1.0}"
REPO="${HIFLOW_GITHUB_REPO:-Damonbreaker/hiflow-mof}"
BASE="https://github.com/${REPO}/releases/download/${TAG}"

ASSETS=(
  lrf.pt
  ard.pt
  shcf.pt
  recipe_vocab.json
  recipe_prop_head.pt
  arc_co2_wc_surrogate.joblib
  SHA256SUMS.flagship
)

mkdir -p "$DEST"
cd "$DEST"

_fetch() {
  local url="$1" out="$2"
  if command -v curl >/dev/null 2>&1; then
    curl -L --fail -o "$out" "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget -O "$out" "$url"
  else
    echo "Need curl or wget" >&2
    exit 1
  fi
}

echo "Downloading Flagship checkpoints (${TAG}) → $DEST"
for f in "${ASSETS[@]}"; do
  echo "  · $f"
  _fetch "${BASE}/${f}" "$f"
done

if command -v sha256sum >/dev/null 2>&1; then
  echo
  echo "Verifying SHA256SUMS.flagship …"
  sha256sum -c SHA256SUMS.flagship
else
  echo "sha256sum not found; skip verify"
fi

echo
echo "Flagship weights installed:"
ls -lh \
  lrf.pt \
  ard.pt \
  shcf.pt \
  recipe_vocab.json \
  recipe_prop_head.pt \
  arc_co2_wc_surrogate.joblib \
  SHA256SUMS.flagship
echo "Done. Paper Flagship bundle ready for scripts/sample.py."
