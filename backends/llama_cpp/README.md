# `kvlink-llama` (`llama.cpp` Backend Adapter)

This directory contains the first reference backend for **KVLink**, built as a patch and extension library against `llama.cpp` (targeting `Qwen4-35B-A3B` / `qwen4exp` on Blackwell `sm_120a`).

> **Naming Note:** The internal C++ source file is named `llama-kv-bricks.cpp` strictly to match `llama.cpp`'s internal `src/` file naming convention (`llama-kv-cache.cpp`, `llama-memory-hybrid-idx.cpp`, `llama-context.cpp`). KVLink and KVBricks (`.kvb`) are independent of Meta Llama and upstream `llama.cpp`.

## Layout

- `patches/llama_cpp_hooks.patch` — Minimal hooks into `llama.cpp` internals (`llama-context`, `llama-memory-hybrid-idx`, `llama-memory-recurrent`) to expose span extraction/injection, in-place re-decode, and Lightning Indexer telemetry.
- `engine/llama-kv-bricks.cpp` — Current Phase 4.5 KVLink backend engine (`Q8_0` `.kvb` serialization, GPU RoPE relocation, DeltaNet `S[k]` checkpoints, contiguous `\n` slack in-place re-decode, FP32 QSA export & Plato's Key hooks).
- `drivers/` — Reproducible C++ benchmark harnesses:
  - `kv-bricks-phase45.cpp` — Stages 4.5A–4.5H (`2×2` oracle, `indexer_top_k`, `117k` Checkpointed Resident Repo, `newline_pad_256`, LoRA sync gate).
  - `kv-bricks-4chunk.cpp` — HELIOS-9 `18.4k` 4-chunk radical-rewrite 3-arm showdown.
  - `kv-bricks-plato.cpp` — 10-layer OOD QSA geometry capture & 8-arm Plato's Key / Warm-Canonical evaluation.
  - `kv-bricks-warm-frontier.cpp` — Warm-Canonical clean `6/6` frontier + `34.9k` reverse-OOD primer sweep + Resident-Primer `O(brick)` throughput bench.
- `legacy/phase3/` & `legacy/phase4/` — Earlier verified snapshots preserved for reproducibility.
