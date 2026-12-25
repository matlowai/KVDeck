# llama.cpp with stored files

A patch and a small server that let llama.cpp store files as pieces of KV cache and join them. It was KVDeck's first engine. Today it is [behind our Flare fork](../../docs/ENGINES.md#llamacpp): the rule for storing files changed on December 22, 2026, and since then no large model has been asked through this server.

It is written for **Qwen4-35B-A3B**, a model that thinks before it answers. Everything a model writes before `</think>` counts as thinking, so a model that does not think shows no answer.

## Build

Linux, a C++ compiler and CMake. Checked on December 25, 2026 with llama.cpp release `b13642`, for the processor only: one minute with 8 threads. For an NVIDIA card use `-DGGML_CUDA=ON`. We have not repeated that with this release.

```bash
git clone https://github.com/matlowai/KVDeck.git
V=b13642
curl -LO \
  https://github.com/ggml-org/llama.cpp/archive/refs/tags/$V.tar.gz
tar xzf $V.tar.gz
K=$PWD/KVDeck/backends/llama_cpp
cd llama.cpp-$V
patch -p1 < $K/patches/llama_cpp_hooks.patch
cp $K/engine/*.cpp $K/engine/*.h \
  $K/cuda/kvlink_cuda_fastpath.h src/
cmake -B build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build --target llama -j 8
cd ../KVDeck
LLAMA_EXP_DIR=../llama.cpp-$V \
  ./scripts/build_daemon.sh
```

`KVLINK_ENABLE_CUDA=1 ./scripts/build_daemon.sh` also builds a faster shift of keys for NVIDIA cards. It needs `nvcc`, and `cuda/kvlink_cuda_fastpath.cu` in llama.cpp's `src/` too.

## Start

In the KVDeck folder, with [KVDeck installed](../../README.md#start-it):

```bash
KVLINK_DAEMON_BIN=$PWD/build/kvlink-daemon \
  kvlink-server --port 18095 --n-ctx 400000 \
  --model /path/to/Qwen4-35B-A3B.gguf

# in a second terminal
kvlink-studio --workspace . \
  --adapter llama_cpp \
  --backend http://127.0.0.1:18095
```

`--n-ctx` must be larger than 262,144, because KVDeck leaves that much room for an answer. With the default of 131,072 the server refuses every question.

What we saw on December 25 with a tiny model on the processor: a file was stored and joined, and an answer came back, as thinking. It was wrong, but this model is wrong on half of such questions with plain text too. The large model was not run.

The server speaks OpenAI's chat format at `POST /v1/chat/completions`, and has routes of its own under `/v1/kv/`, `/kvlink/resident/` and `/kvlink/workspace/`. See the [contract](../../docs/CROSS_BACKEND_CONTRACT.md) and the [checks of early December](../../docs/LLAMA_CPP_FLARE_PARITY_PLAN.md).

## Layout

- `patches/llama_cpp_hooks.patch` — Minimal hooks into `llama.cpp` internals (`llama-context`, `llama-memory-hybrid-idx`, `llama-memory-recurrent`) to expose span extraction/injection, in-place re-decode, and Lightning Indexer telemetry.
- `engine/llama-kv-bricks.cpp` — Current Phase 4.5 KVDeck backend engine (`Q8_0` `.kvb` serialization, GPU RoPE relocation, DeltaNet `S[k]` checkpoints, contiguous `\n` slack in-place re-decode, FP32 QSA export & Plato's Key hooks).
- `drivers/` — Reproducible C++ benchmark harnesses:
  - `kv-bricks-phase45.cpp` — Stages 4.5A–4.5H (`2×2` oracle, `indexer_top_k`, `117k` Checkpointed Resident Repo, `newline_pad_256`, LoRA sync gate).
  - `kv-bricks-4chunk.cpp` — HELIOS-9 `18.4k` 4-chunk radical-rewrite 3-arm showdown.
  - `kv-bricks-plato.cpp` — 10-layer OOD QSA geometry capture & 8-arm Plato's Key / Warm-Canonical evaluation.
  - `kv-bricks-warm-frontier.cpp` — Warm-Canonical clean `6/6` frontier + `34.9k` reverse-OOD primer sweep + Resident-Primer `O(brick)` throughput bench.
- `legacy/phase3/` & `legacy/phase4/` — Earlier verified snapshots preserved for reproducibility.

> **Naming Note:** The internal C++ source file is named `llama-kv-bricks.cpp` strictly to match `llama.cpp`'s internal `src/` file naming convention (`llama-kv-cache.cpp`, `llama-memory-hybrid-idx.cpp`, `llama-context.cpp`). KVDeck and KVBricks (`.kvb`) are independent of Meta Llama and upstream `llama.cpp`.
