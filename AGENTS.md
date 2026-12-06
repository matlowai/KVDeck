# KVLink — Repo Charter

## Naming & Framing
- **KVLink** is the engine/linker (Resident Patch + Modular Link).
- **KVBricks (`.kvb`)** are the compiled, warm-canonical KV object modules linked by KVLink.
- Inference runtimes are **backends** (`backends/llama_cpp/`, future `backends/basalt/`, `backends/vllm/`). Never brand the core architecture as `llama-kv-bricks` in docs or APIs; reserve `llama-*` strictly for internal `llama.cpp` `src/` integration filenames where required by upstream build conventions.

## Blackforge Hardware & Repo Rules
1. **No heavy artifacts in git or `/mnt/work`:** Compiled `.kvb` bricks, GGUF weights, `llama.cpp` build trees, and large FP32 tensor dumps belong strictly under `/mnt/weights/ai/kv_bricks/` (or `/mnt/weights/ai/kvlink/`).
2. **No `git worktree`** unless Dylan explicitly grants an exception.
3. **Hardware discipline:** Wrap heavy GPU/CPU runs in `slot_broker.py wrap` (`MemoryMax`, `MemorySwapMax=0`, `OMP_NUM_THREADS=8`, `MemAvailable >= 14 GiB`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). Never starve `<think>` models with small `max_tokens` caps (`>= 32k` ceiling).
4. **Verify before claiming:** Every architectural change must ship with JSON telemetry receipts and an Ugly-Twin / stale-canary / noise-floor check.
