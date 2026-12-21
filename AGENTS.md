# KVDeck — Repo Charter

## Naming & Framing
- **KVDeck** is the engine/linker (Resident Patch + Modular Link).
- **KVBricks (`.kvb`)** are the compiled, warm-canonical KV object modules linked by KVDeck.
- Inference runtimes are **backends** (`backends/llama_cpp/`, future `backends/basalt/`, `backends/vllm/`). Never brand the core architecture as `llama-kv-bricks` in docs or APIs; reserve `llama-*` strictly for internal `llama.cpp` `src/` integration filenames where required by upstream build conventions.

## Blackforge Hardware & Repo Rules
1. **No heavy artifacts in git or `/mnt/work`:** Compiled `.kvb` bricks, GGUF weights, `llama.cpp` build trees, and large FP32 tensor dumps belong strictly under `/mnt/weights/ai/kv_bricks/` (or `/mnt/weights/ai/kvlink/`).
2. **No `git worktree`** unless Dylan explicitly grants an exception.
3. **Hardware & `256k` Default Output Ceiling Discipline:** Wrap heavy GPU/CPU runs in `slot_broker.py wrap` (`MemoryMax`, `MemorySwapMax=0`, `OMP_NUM_THREADS=8`, `MemAvailable >= 14 GiB`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`). **HARD STANDING ORDER:** Default `--max-new` / `max_tokens` to **`262144` (`256k`)** for all thinking/reasoning models (with `65536` (`64k`) as the absolute legacy floor; never `4k`/`8k`/`16k`/`32k`), size `n_ctx >= max_prompt_tokens + max_tokens`, and always log `MeanGen`, `MaxGen`, and `Cutoffs` in every benchmark summary.
4. **Verify before claiming:** Every architectural change must ship with JSON telemetry receipts and an Ugly-Twin / stale-canary / noise-floor check.
5. **Real-Contract CPU Fixture & Zero-GPU Pipeline Testing Law (2026-12-20):** Never rely solely on toy mock `torch.Tensor` unit tests when shipping runtime nodes, kernels, overlays, or pipeline stages. Every feature MUST ship lightweight, zero-GPU, zero-weights **real-contract CPU fixtures** (`tests/fixtures/`, `< 2 s` under `CUDA_VISIBLE_DEVICES="" pytest -W error`) that replay exact production runtime wrapper & data contracts (e.g., torch-resident caches, gapped paged positions, overlay/wire payloads, memory-budget/tiling guards, clean non-SM120 CPU fallback, and zero hardcoded `/mnt/weights` private paths in public tests) before any GPU run or push.
