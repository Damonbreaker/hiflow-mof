#!/usr/bin/env bash
# Local OpenAI-compatible server for the paper-writing model.
# Weights live outside the git repo so they can be copied to Pragya and removed here.
# CPU build: the workstation NVIDIA driver and user-space library do not match,
# so this binary does not use the GPUs. On Pragya, rebuild llama.cpp with CUDA.
set -euo pipefail

ROOT="/media/user/New/Jatin/models/paper-writer"
SERVER="${ROOT}/llama.cpp/build/bin/llama-server"
PORT="${WRITER_PORT:-8088}"
THREADS="${WRITER_THREADS:-16}"
CTX="${WRITER_CTX:-8192}"
# 32b is the default prose model. math checks equations. r1 writes out its steps.
# 72b is the stronger prose model and needs about 50 GB of RAM.
case "${1:-32b}" in
  32b) MODEL="${ROOT}/Qwen2.5-32B-Instruct-Q4_K_M.gguf" ;;
  math) MODEL="${ROOT}/Qwen2.5-Math-7B-Instruct-Q5_K_M.gguf" ;;
  r1) MODEL="${ROOT}/DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf" ;;
  72b)
    MODEL="${ROOT}/Qwen2.5-72B-Instruct-Q4_K_M.gguf"
    CTX="${WRITER_CTX:-4096}"
    ;;
  *)
    echo "Use: serve.sh [32b|math|r1|72b]" >&2
    exit 1
    ;;
esac

if [[ ! -f "${MODEL}" ]]; then
  echo "Missing ${MODEL}" >&2
  echo "The file is the bartowski Q4_K_M quant of Qwen/Qwen2.5-32B-Instruct." >&2
  exit 1
fi
if [[ ! -x "${SERVER}" ]]; then
  echo "Missing ${SERVER}. Build it with:" >&2
  echo "  cmake -S ${ROOT}/llama.cpp -B ${ROOT}/llama.cpp/build -DGGML_CUDA=OFF -DCMAKE_BUILD_TYPE=Release" >&2
  echo "  cmake --build ${ROOT}/llama.cpp/build --target llama-server -j 8" >&2
  exit 1
fi

exec "${SERVER}" \
  -m "${MODEL}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  -c "${CTX}" \
  -np 1 \
  -t "${THREADS}" \
  --jinja
