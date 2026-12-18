---
title: KVDeck Studio — Editable KV-Block Memory Playground
emoji: ⚡
colorFrom: emerald
colorTo: slate
sdk: docker
app_port: 7860
---

# KVDeck Studio — Hugging Face Space (Pure PyTorch / Transformers Backend)

[![5M Multi-File](https://img.shields.io/badge/5M_Multi--File-17%2F18_(94.4%25)_%2B_0.867ms_Edit-059669)](https://github.com/matlowai/KVDeck)
[![Triple-Crown B10 D200](https://img.shields.io/badge/Triple--Crown_B10_D200-48%2F48_(100%25)_%C2%B7_120.5x_12B-2563eb)](https://github.com/matlowai/KVDeck)
[![MiniMax-H3 Video](https://img.shields.io/badge/Video_Memory-70.5s_Zero--Decay_%C2%B7_--99.1%25_Ghosts-7c3aed)](https://github.com/matlowai/KVDeck)
[![CH3-v2 QSA](https://img.shields.io/badge/CH3--v2_441KB_QSA-0.000000_KL_%C2%B7_G2%3D%E2%88%9E-d97706)](https://github.com/matlowai/KVDeck)

Run **KVDeck Studio** on a **`$0` Free HF CPU Basic Space** (`KVLINK_PRESET=auto` → `olmicro-810m-cpu`, zero GPU bill!) or a **dedicated GPU Space (`T4`, `L4`, `A10G`)** using the
pluggable `TransformersKVAdapter` + `KVArchAdapter` registry (`NoPE+GDN`, `Hybrid GDN+QSA`, `RelativeBias`, `RoPE`, `MRoPE`). *(Note: Hugging Face `sdk: docker` Spaces support `$0` Free CPU Basic and dedicated GPUs; ZeroGPU requires `sdk: gradio` with `@spaces.GPU`.)*

## Verified KVDeck Highlights (December 2026 · Tables 62e–92)

- **`5,013,504`-Token Reasoning & Live Edits (`4.78×` Beyond `1M` Native):** `17/18` (`94.44%`, `9/9` Chained Multi-Hop, `0.562 ms` blind Stage-1) + **`0.867 ms` live `.kvcore/` `B10` edit @ `5M`** with ZERO `5M` re-prefill (`6/6` `v2` pass, `0/6` bleed, `p = 0.03125`) + Cross-Family 3-Seed `A12c-v3` (`41/54 = 100.0%` Oracle retention across `Qwen4-35B` & `Gemma-4-31B`, `p = 0.00391`).
- **Triple-Crown `.kvcore/` `B10` PI Depth-200 (`605` Events):** **`48/48` (`100.0%`) Strict EM & `0.0%` stale bleed** (`7.05×` `Qwen4-35B`, `23.02×` `Gemma-4-31B` [`80/80` `D=10..200`, `p = 1.65e-24`], **`120.54×`** `Gemma-4-12B` `3,183.5 → 26.4 s`, `p = 3.05e-5`).
- **Persistent Multi-Room Video World Memory (`MiniMax-H3`) & `ComfyUI-MAINodes`:** `70.5 s` 12-clip zero-decay rollout (`SSIM 0.797 → 0.811`), `100%` bidirectional `ADD → DELETE`, **`-99.1%` ghost reduction vs. Full Official `Geiru Best`** (`N = 5`, `p = 0.000081`, `dz = -7.33`), `3.40×` @ `4,096t`, and `Top-8` `1.29×` Selective DiT Dual-Keystone.
- **Audio Immunity & `441 KB` Self-Gating QSA:** `Exp X5-v2` `0.00 pp` loss through `+6 dB` fan noise, click-free `StatefulCausalStreamDecoder` (`+116.6 dB` SNR, `0` clicks) + single-speaker `p302` `10.74 dB` cure (`p = 3.05e-5`, ID `p = 6.28e-7`) + `RT60` reverb (`D10-v3` `93.8%`, `Duplex-JEPA >= 96.26%` Calm `α=0`), and `CH3-v2` `441 KB` QSA `[L15, L19, L23]` (`0.000000` Base-KV KL, `G2 = ∞`, `+56.0 pp`, `0` external hooks).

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
