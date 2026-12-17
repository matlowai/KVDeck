---
title: KVDeck Studio — Editable KV-Block Memory Playground
emoji: ⚡
colorFrom: emerald
colorTo: slate
sdk: docker
app_port: 7860
---

# KVDeck Studio — Hugging Face Space (Pure PyTorch / Transformers Backend)

Run **KVDeck Studio** on a **`$0` Free HF CPU Basic Space** (`KVLINK_PRESET=auto` → `olmicro-810m-cpu`, zero GPU bill!) or a **dedicated GPU Space (`T4`, `L4`, `A10G`)** using the
pluggable `TransformersKVAdapter` + `KVArchAdapter` registry (`NoPE+GDN`, `Hybrid GDN+QSA`, `RelativeBias`, `RoPE`, `MRoPE`). *(Note: Hugging Face `sdk: docker` Spaces support `$0` Free CPU Basic and dedicated GPUs; ZeroGPU requires `sdk: gradio` with `@spaces.GPU`.)*

## 1-Env-Var Model Presets (100% Pure Apache-2.0)

Set a single Space Variable **`KVLINK_PRESET`** (default: **`auto`** — automatically picks `olmicro-2.7b-gpu` on CUDA GPUs and `olmicro-810m-cpu` on `$0` Free CPU Spaces):

| `KVLINK_PRESET` | Model (Pure Apache-2.0) | Architecture (`KVArchAdapter`) | Approx Size | Hardware Tier |
|---|---|---|---|---|
| **`olmicro-2.7b-gpu`** (alias: `olmicro-2.7b`, `t4`) | `allenai/olmicro-2.7b-base` | `olmicro_nope_gdn` (NoPE + GDN) | `~5.4 GB` BF16 | **Dedicated GPU (`T4` / `L4` / `A10G`)** |
| **`olmicro-810m-cpu`** (alias: `olmicro-810m`, `cpu`) | `allenai/olmicro-810m-base` | `olmicro_nope_gdn` (NoPE + GDN) | `~1.6 GB` | **`$0` Free HF CPU Space** |
| **`olmicro-275m-cpu`** (alias: `olmicro-275m`, `cpu-fast`) | `allenai/olmicro-275m-base` | `olmicro_nope_gdn` (NoPE + GDN) | `~550 MB` | **`$0` Free HF CPU Space** (ultra-fast) |
| **`qwen35-0.8b-cpu`** (alias: `qwen3.5-0.8b`) | `Qwen/Qwen3.5-0.8B` | `qwen35_gdn_imrope` (Hybrid GDN + QSA) | `~1.6 GB` | **`$0` Free HF CPU Space** |
| **`qwen25-0.5b-cpu`** (alias: `qwen2.5-0.5b`) | `Qwen/Qwen2.5-0.5B-Instruct` | `rope_standard` (NeoX RoPE) | `~1.0 GB` | **`$0` Free HF CPU Space** |

> Explicit overrides (`KVLINK_MODEL`, `KVLINK_ARCH`, `KVLINK_DEVICE`, `KVLINK_DTYPE`) remain 100% supported for any custom Hugging Face checkpoint (e.g., `thinkingmachines/Inkling-2-Mini`, `Qwen/Qwen3-4B`, etc.).

## Local Launch

```bash
# List built-in Apache-2.0 presets:
python3 hf_space/launch.py --list-presets

# Launch ultra-fast $0 CPU preset locally:
KVLINK_PRESET=olmicro-275m-cpu PORT=8770 KVLINK_HOST=127.0.0.1 python3 hf_space/launch.py

# Or launch directly via kvlink.studio.server:
python3 -m kvlink.studio.server \
  --host 127.0.0.1 --port 8770 \
  --adapter transformers \
  --model allenai/olmicro-810m-base \
  --arch olmicro_nope_gdn \
  --device cpu --dtype float32 \
  --trust-remote-code
```
