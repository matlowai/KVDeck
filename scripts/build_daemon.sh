#!/usr/bin/env bash
set -euo pipefail

# Portable 1-command builder for the KVLink llama.cpp reference daemon (`kvlink-daemon`).
# Override paths via environment variables:
#   LLAMA_EXP_DIR    - Root of patched llama.cpp checkout containing include/, ggml/include/, vendor/, build/bin/
#   KVLINK_BUILD_DIR - Output directory for the compiled kvlink-daemon binary

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_EXP_DIR="${LLAMA_EXP_DIR:-/mnt/weights/ai/kv_bricks/llama_exp}"
KVLINK_BUILD_DIR="${KVLINK_BUILD_DIR:-${REPO_ROOT}/build}"
mkdir -p "${KVLINK_BUILD_DIR}"

OUT_BIN="${KVLINK_BUILD_DIR}/kvlink-daemon"
TMP_BIN="${OUT_BIN}.new"

echo "[kvlink] Building kvlink-daemon against ${LLAMA_EXP_DIR} -> ${OUT_BIN}"
g++ -O3 -std=c++17 \
  -I"${LLAMA_EXP_DIR}/include" \
  -I"${LLAMA_EXP_DIR}/ggml/include" \
  -I"${LLAMA_EXP_DIR}/vendor" \
  "${REPO_ROOT}/backends/llama_cpp/daemon/kvlink_daemon.cpp" \
  -L"${LLAMA_EXP_DIR}/build/bin" \
  -Wl,-rpath,"${LLAMA_EXP_DIR}/build/bin" \
  -lllama -lggml -lggml-base \
  -o "${TMP_BIN}"

mv -f "${TMP_BIN}" "${OUT_BIN}"
ls -lh "${OUT_BIN}"
echo "[kvlink] Done! Set KVLINK_DAEMON_BIN=${OUT_BIN} to use with kvlink Python client/server."
