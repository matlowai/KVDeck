#!/usr/bin/env bash
set -euo pipefail

# Portable 1-command builder for the KVLink llama.cpp reference daemon (`kvlink-daemon`).
# Override paths via environment variables:
#   LLAMA_EXP_DIR     - Root of patched llama.cpp checkout containing include/, ggml/include/, vendor/, build/bin/
#   KVLINK_BUILD_DIR  - Output directory for the compiled kvlink-daemon binary
#   KVLINK_ENABLE_CUDA - Optional (0|1, default 0): compile optional CUDA/Blackwell fast-path object
#   KVLINK_CUDA_ARCHS  - Optional CUDA arch list when KVLINK_ENABLE_CUDA=1 (default: "80;89;90;120a")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_EXP_DIR="${LLAMA_EXP_DIR:-${REPO_ROOT}/../llama.cpp}"
KVLINK_BUILD_DIR="${KVLINK_BUILD_DIR:-${REPO_ROOT}/build}"
KVLINK_ENABLE_CUDA="${KVLINK_ENABLE_CUDA:-0}"
KVLINK_CUDA_ARCHS="${KVLINK_CUDA_ARCHS:-80;89;90;120a}"

if [[ ! -f "${LLAMA_EXP_DIR}/include/llama.h" || ! -d "${LLAMA_EXP_DIR}/build/bin" ]]; then
  echo "[kvlink] ERROR: Patched llama.cpp checkout not found at LLAMA_EXP_DIR=${LLAMA_EXP_DIR}" >&2
  echo "[kvlink] Set LLAMA_EXP_DIR=/path/to/patched/llama.cpp (containing include/llama.h and build/bin/libllama.so)." >&2
  exit 1
fi
mkdir -p "${KVLINK_BUILD_DIR}"

OUT_BIN="${KVLINK_BUILD_DIR}/kvlink-daemon"
TMP_BIN="${OUT_BIN}.new"

EXTRA_OBJS=()
EXTRA_LDFLAGS=()
EXTRA_CXXFLAGS=()

if [[ "${KVLINK_ENABLE_CUDA}" == "1" ]]; then
  if command -v nvcc >/dev/null 2>&1; then
    echo "[kvlink] Compiling optional multi-arch CUDA fast-path (archs=${KVLINK_CUDA_ARCHS})"
    GENCODE_FLAGS=()
    IFS=';' read -ra ARCH_LIST <<< "${KVLINK_CUDA_ARCHS}"
    for arch in "${ARCH_LIST[@]}"; do
      arch_clean="${arch// /}"
      [[ -z "${arch_clean}" ]] && continue
      base_arch="${arch_clean%a}"
      GENCODE_FLAGS+=(-gencode "arch=compute_${base_arch},code=sm_${arch_clean}")
    done
    # Also embed PTX for forward compatibility with future NVIDIA GPUs
    GENCODE_FLAGS+=(-gencode "arch=compute_80,code=compute_80")
    CUDA_OBJ="${KVLINK_BUILD_DIR}/kvlink_cuda_fastpath.o"
    nvcc -O3 -std=c++17 -c "${GENCODE_FLAGS[@]}" \
      "${REPO_ROOT}/backends/llama_cpp/cuda/kvlink_cuda_fastpath.cu" \
      -o "${CUDA_OBJ}"
    NVCC_PATH="$(command -v nvcc)"
    CUDA_LIB_DIR="$(cd "$(dirname "${NVCC_PATH}")/.." && pwd)/lib64"
    EXTRA_OBJS+=("${CUDA_OBJ}")
    if [[ -d "${CUDA_LIB_DIR}" ]]; then
      EXTRA_LDFLAGS+=(-L"${CUDA_LIB_DIR}" -Wl,-rpath,"${CUDA_LIB_DIR}")
    fi
    EXTRA_LDFLAGS+=(-lcudart)
    EXTRA_CXXFLAGS+=(-DKVLINK_ENABLE_CUDA=1)
    if [[ ! -f "${LLAMA_EXP_DIR}/src/kvlink_cuda_fastpath.cu" ]]; then
      echo "[kvlink] NOTE: ${LLAMA_EXP_DIR}/src/kvlink_cuda_fastpath.cu not found; libllama.so will use llama.cpp's generic RoPE shift until kvlink_cuda_fastpath.{h,cu} are copied into llama.cpp/src/ and rebuilt with -DGGML_CUDA=ON." >&2
    fi
  else
    echo "[kvlink] WARNING: KVLINK_ENABLE_CUDA=1 requested but nvcc not found; falling back to portable build." >&2
  fi
fi

echo "[kvlink] Building kvlink-daemon against ${LLAMA_EXP_DIR} -> ${OUT_BIN}"
g++ -O3 -std=c++17 \
  "${EXTRA_CXXFLAGS[@]}" \
  -I"${REPO_ROOT}/backends/llama_cpp/engine" \
  -I"${LLAMA_EXP_DIR}/include" \
  -I"${LLAMA_EXP_DIR}/ggml/include" \
  -I"${LLAMA_EXP_DIR}/vendor" \
  "${REPO_ROOT}/backends/llama_cpp/daemon/kvlink_daemon.cpp" \
  "${EXTRA_OBJS[@]}" \
  -L"${LLAMA_EXP_DIR}/build/bin" \
  -Wl,-rpath,"${LLAMA_EXP_DIR}/build/bin" \
  -lllama -lggml -lggml-base \
  "${EXTRA_LDFLAGS[@]}" \
  -o "${TMP_BIN}"

mv -f "${TMP_BIN}" "${OUT_BIN}"
ls -lh "${OUT_BIN}"
echo "[kvlink] Done! Set KVLINK_DAEMON_BIN=${OUT_BIN} to use with kvlink Python client/server."
