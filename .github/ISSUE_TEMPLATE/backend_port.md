---
name: Backend Port / Engine Adapter
about: Propose or track a KVLink / KVB2-FP8 adapter for another inference engine or architecture
title: "[Backend]: "
labels: ["backend", "help wanted"]
assignees: []
---

## Target Engine & Model Architecture
- **Inference Engine:** (e.g., `vLLM`, `SGLang`, `MLX`, upstream `llama.cpp`, `TensorRT-LLM`)
- **Model Family / Attention Geometry:** (e.g., DeepSeek MLA+DSA, Llama-3/Gemma dense GQA, Qwen3/4 hybrid DeltaNet+QSA, Mamba-2)

## Contract Surface (`docs/CROSS_BACKEND_CONTRACT.md`)
Which KVLink tiers & endpoints will this adapter implement?
- [ ] Tier-1 L1 Checkpointed Resident Patch (`/kvlink/resident/{open,patch,step}`)
- [ ] Tier-2 Modular `.kvb` / `KVB2-FP8` Compose (`/v1/kv/{extract,mount,patch}`)
- [ ] `BpeValidPagePadder` (zero unmerged `[nl, nl]` pad tokens)
- [ ] GPU sync / CUDA fence before brick snapshots
- [ ] `parse_special = false` on repo files & binders
- [ ] Gate-1 query-side LoRA isolation (`KL = 0.000000` vs base KV)

## Verification Plan
- [ ] 5-gate mathematical regression suite (1-brick identity, 2-brick aligned, 2-brick shifted, CoW patch, manifold isolation)
- [ ] Real coding benchmark (`>= 65,536` ceiling for thinking models, reporting `MeanGen`, `MaxGen`, `Cutoffs`, and `KL`)
