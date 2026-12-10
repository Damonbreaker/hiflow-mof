#!/usr/bin/env bash
# Offline install of packages commonly missing on Pragya for this pipeline.
# Does NOT upgrade torch / numpy / scipy unless they are absent.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON_BIN:-${PY:-$HOME/~scratch/Jatin/Proj1/cdvae_reproduction/miniconda_cdvae_uma/bin/python}}"
WHEELS="${WHEELS_DIR:-$ROOT/wheels_offline/pragya_missing}"

if [[ ! -x "$PY" ]]; then
  echo "ERROR: python not executable: $PY" >&2
  exit 1
fi
if [[ ! -d "$WHEELS" ]]; then
  echo "ERROR: wheel dir missing: $WHEELS" >&2
  echo "rsync wheels_offline/pragya_missing from your workstation first." >&2
  exit 1
fi

echo "Using python: $PY"
echo "Using wheels: $WHEELS"

# Install by package name when possible; fall back to path for sdists.
install_named() {
  "$PY" -m pip install --no-index --find-links "$WHEELS" \
    --upgrade-strategy only-if-needed "$@"
}

echo "=== core data / materials stack ==="
install_named \
  gemmi \
  scikit-learn threadpoolctl joblib \
  pathos dill ppft pox multiprocess \
  monty networkx palettable plotly sympy tabulate uncertainties \
  orjson lxml requests ruamel.yaml \
  pymatgen-core pymatgen

echo "=== preprocess helpers ==="
install_named p_tqdm || \
  "$PY" -m pip install --no-index --no-deps "$WHEELS"/p_tqdm-*.tar.gz

echo "=== optional symmetry (pyxtal) ==="
install_named \
  ase importlib_metadata zipp vasprun-xml pyocse toml xmltodict psutil \
  typing_extensions pyxtal || true

echo "=== verify ==="
"$PY" "$ROOT/pragya/check_imports.py"
