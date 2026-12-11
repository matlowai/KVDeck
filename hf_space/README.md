---
title: KVDeck Studio — Editable KV-Block Memory Playground
emoji: ⚡
colorFrom: emerald
colorTo: slate
sdk: docker
app_port: 7860
---

# KVDeck Studio — Hugging Face Space (Pure PyTorch / Transformers Backend)

Run **KVDeck Studio** on any standard GPU Space (`T4`, `L4`, `A10G`, `ZeroGPU`) or CPU using the
pluggable `TransformersKVAdapter` + `KVArchAdapter` registry (`NoPE`, `RelativeBias`, `RoPE`, `MRoPE`).

## Supported Out-of-the-Box Playground Models

Set Space Variable `KVLINK_MODEL` (default: `allenai/olmicro-2.7b-base`):

- **`allenai/olmicro-2.7b-base`** (`olmicro_nope_gdn` — **NoPE**, zero positional rotation, `~5.4 GB` BF16, fits easily on a T4/L4!)
- **`thinkingmachines/Inkling-2-Mini`** (`inkling2_local_relpos` — learned relative-position biases, zero RoPE key rotation, bounded `1,024`-token local layers)
- **Any standard HF RoPE model** (`Qwen/Qwen2.5-3B-Instruct`, `Qwen/Qwen3-4B`, `meta-llama/Meta-Llama-3-8B-Instruct`, etc. — automatic exact NeoX RoPE K-shift)

## Local Launch

```bash
python3 -m kvlink.studio.server \
  --host 127.0.0.1 --port 8770 \
  --adapter transformers \
  --model allenai/olmicro-2.7b-base \
  --trust-remote-code
```
