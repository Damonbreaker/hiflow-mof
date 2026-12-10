#!/usr/bin/env bash
# Copy the writing model and the llama.cpp source to Pragya.
# Pragya has no outbound internet, so both the weights and the source have to
# travel from this machine. The local weights are removed only after the remote
# checksum matches. A failed SSH login leaves the workstation copy in place.
set -euo pipefail

ROOT="/media/user/New/Jatin/models/paper-writer"
MODEL="${ROOT}/Qwen2.5-32B-Instruct-Q4_K_M.gguf"
REMOTE="${PRAGYA_HOST:-chz258281@pragya.iitd.ac.in}"
REMOTE_DIR="${PRAGYA_MODEL_DIR:-~/~scratch/Jatin/models/paper-writer}"
KEY="${PRAGYA_KEY:-/media/user/New/Jatin/sshkey}"

if [[ ! -f "${MODEL}" ]]; then
  echo "Missing ${MODEL}" >&2
  exit 1
fi

SSH=(ssh -o BatchMode=yes -i "${KEY}" -o IdentitiesOnly=yes)
RSYNC=(rsync -a --partial --info=stats2 -e "ssh -o BatchMode=yes -i ${KEY} -o IdentitiesOnly=yes")

echo "Remote directory ${REMOTE}:${REMOTE_DIR}"
"${SSH[@]}" "${REMOTE}" "mkdir -p ${REMOTE_DIR}"

"${RSYNC[@]}" "${MODEL}" "${REMOTE}:${REMOTE_DIR}/"
# Source only. The local build is CPU-only and is not the Pragya binary.
"${RSYNC[@]}" --exclude build --exclude '.git' \
  "${ROOT}/llama.cpp/" "${REMOTE}:${REMOTE_DIR}/llama.cpp/"

LOCAL_SUM=$(sha256sum "${MODEL}" | awk '{print $1}')
REMOTE_SUM=$("${SSH[@]}" "${REMOTE}" "sha256sum ${REMOTE_DIR}/Qwen2.5-32B-Instruct-Q4_K_M.gguf" | awk '{print $1}')
echo "local  ${LOCAL_SUM}"
echo "remote ${REMOTE_SUM}"
if [[ "${LOCAL_SUM}" != "${REMOTE_SUM}" ]]; then
  echo "Checksums differ. Workstation copy kept." >&2
  exit 1
fi

echo "Checksums match. On Pragya, from ${REMOTE_DIR}:"
echo "  cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release"
echo "  cmake --build llama.cpp/build --target llama-server -j"
echo "  ./llama.cpp/build/bin/llama-server -m Qwen2.5-32B-Instruct-Q4_K_M.gguf --host 127.0.0.1 --port 8088 -ngl 99 --jinja"

if [[ "${DELETE_LOCAL_AFTER_VERIFY:-0}" == "1" ]]; then
  rm -f "${MODEL}"
  echo "Removed ${MODEL}"
else
  echo "Workstation copy kept. Re-run with DELETE_LOCAL_AFTER_VERIFY=1 to remove it."
fi
