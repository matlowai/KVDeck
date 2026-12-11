---
name: Bug Report
about: Report a correctness bug, KL mismatch, segfault, or benchmark hygiene regression
title: "[Bug]: "
labels: ["bug"]
assignees: []
---

## Summary
A concise description of the bug and what you expected to happen.

## Environment
- **Backend:** (`llama.cpp` / `Flare` / `vLLM` / `SGLang` / `MLX` / Python runtime)
- **Model & Quant:** (e.g., `Qwen4-35B-A3B UD-Q6_K_XL`, KV cache quant)
- **Hardware & OS:** (GPU model, VRAM, RAM, OS/CUDA version)
- **KVDeck Commit / Version:** (`git rev-parse --short HEAD`)

## Reproduction Steps
1. Command or minimal script to reproduce
2. Expected vs. actual output

## Telemetry / Receipts (If Inference-Related)
- `max_tokens` ceiling (`>= 65536` for thinking models):
- `MeanGen` / `MaxGen` / `Cutoffs`:
- Any relevant KL / top-1 logit comparison or unit test output (`python3 tests/test_kvlink_unit.py`):
