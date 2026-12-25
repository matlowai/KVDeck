# Contributing to KVDeck

Welcome! KVDeck is dual-licensed under **Apache-2.0 OR MIT** (code) and **CC-BY-4.0** (documentation & figures). Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in KVDeck is dual-licensed under `Apache-2.0 OR MIT`, without any additional terms or conditions.

## Run the tests

```bash
git clone https://github.com/matlowai/KVDeck.git
cd KVDeck
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# small smoke test, standard library only
python3 tests/test_kvlink_unit.py

# one test compares Python with the C++ engine
mkdir -p build
g++ -O2 -std=c++17 -pthread \
  -Ibackends/llama_cpp/engine \
  -Ibackends/llama_cpp/cuda \
  tests/cpp/test_kvlink_llama_cpp.cpp \
  -o build/test_kvlink_llama_cpp

# everything; it takes a while
pytest tests
```

No GPU is needed. Tests that need torch or `pi` are skipped if these are missing. The smoke test takes seconds, the whole suite many minutes.

## Building `kvlink-daemon` (`llama.cpp` Reference Backend)

The whole way, with the patch for llama.cpp: [`backends/llama_cpp/README.md`](backends/llama_cpp/README.md#build).

```bash
export LLAMA_EXP_DIR=/path/to/patched-llama.cpp
export KVLINK_BUILD_DIR=/path/to/build/out
bash scripts/build_daemon.sh
```

Configure runtime paths via environment variables:

```bash
export KVLINK_DAEMON_BIN=/path/to/build/out/kvlink-daemon
export KVLINK_MODEL_PATH=/path/to/Qwen4-35B-A3B-UD-Q6_K_XL.gguf
export KVLINK_GPU_ID=0
```

## High-Impact Open Research & Engineering Tracks ("Help Wanted!")

1. **New Inference Backends (Implementing [`docs/CROSS_BACKEND_CONTRACT.md`](docs/CROSS_BACKEND_CONTRACT.md)):**
   - `SGLang`, `MLX` (Apple Silicon unified memory!), `Ollama` or `inference.rs`. A connector for `vLLM` is in the works. State of every engine: [`docs/ENGINES.md`](docs/ENGINES.md).
2. **Cross-Architecture Validation:**
   - Checking the [engine laws](docs/ENGINE_LAWS_STATUS.md) (Law 10 has fallen), two-sided `BpeValidPagePadder` (zero seam BPE corruption), and Back Join-Table Binder across additional architectures (DeepSeek-V3/MLA, Qwen3 dense, Llama-4, Jamba/Mamba hybrids).
3. **Tier-3 Host-RAM / Optane / TBW-Guarded NVMe Block Paging:**
   - Pairing KVDeck's warm `.kvb` bricks with QSA pooled-indexer demand paging (`64 B/tok` in VRAM) for `1M+`-token workspaces on single consumer GPUs — with strict SSD write-endurance budgets!
4. **Learned `CuratorPolicy` & `ReasoningLoopPolicy` Micro-Models:**
   - Plugging tiny (`1M–2B`) learned policies into the existing `CuratorPolicy` and `ReasoningLoopPolicy` seams to automate mid-stream KV fetch/evict and long-tail doubt-spiral early stopping.

## Benchmark Hygiene Standards

Every benchmark PR targeting thinking/reasoning models MUST:
- Set **`max_tokens` / `--max-new` >= `65536` (`64k`)** (no `2k`/`4k`/`8k`/`16k`/`32k` caps!).
- Report **Cold DB Build (`1×`)** separately from **Warm KVDeck Compose (`ms`)** and **Warm Total PF w/ TTFT (`ms`)**.
- Report **`MeanGen`**, **`MedianGen`**, **`MaxGen`**, **`Cutoffs`**, and real execution Pass@1 (`pytest`) alongside throughput.
- Pass `python3 tests/test_kvlink_unit.py` (and the 5/6-gate math regression barrier before multi-minute sweeps).
