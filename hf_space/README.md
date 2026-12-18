---
title: KVDeck Studio — Editable KV-Block Memory Playground
emoji: ⚡
colorFrom: emerald
colorTo: slate
sdk: docker
app_port: 7860
---

# KVDeck Studio (`v0.5.4`) — Editable, Composable Context Memory for LLMs

[![5M Multi-File](https://img.shields.io/badge/5M_Multi--File-17%2F18_(94.4%25)_%2B_0.867ms_Edit-059669)](https://github.com/matlowai/KVDeck)
[![Triple-Crown RetconShear D200](https://img.shields.io/badge/Triple--Crown_RetconShear_D200-48%2F48_(100%25)_%C2%B7_120.5x_12B-2563eb)](https://github.com/matlowai/KVDeck)
[![MiniMax-H3 Video](https://img.shields.io/badge/Video_Memory-70.5s_Zero--Decay_%C2%B7_--99.1%25_Ghosts-7c3aed)](https://github.com/matlowai/KVDeck)
[![CH3-v2 QSA](https://img.shields.io/badge/CH3--v2_441KB_QSA-0.000000_KL_%C2%B7_G2%3D%E2%88%9E-d97706)](https://github.com/matlowai/KVDeck)

## What Is KVDeck?

Normal LLM serving engines treat cached context like a **single append-only tape**: if you edit a file in the middle of a long conversation, everything after it goes stale and the GPU has to slowly re-read the whole prompt from scratch.

**KVDeck turns LLM context into editable, swappable memory blocks (`.kvb` bricks)** — more like browser tabs or virtual memory pages than a flat transcript. You can compile files or scenes once, mount them in any order, patch a single file in place without re-reading the rest, **yoink** an unused block out to CPU RAM (the model immediately forgets it), and **DMA-reload** it back later with **zero re-prefill**.

This Space runs **KVDeck Studio** on either a **`$0` Free Hugging Face CPU Basic Space** (`KVLINK_PRESET=auto` → `olmicro-810m-cpu`, zero GPU bill) or a **dedicated GPU Space (`T4`, `L4`, `A10G`)** via pure PyTorch / Hugging Face `transformers` — no custom C++ build required. *(Note: `sdk: docker` Spaces support `$0` Free CPU Basic and dedicated GPUs; ZeroGPU requires `sdk: gradio` with `@spaces.GPU`.)*

> [!NOTE]
> **Alpha / Research Preview — Under Active Proofing:** KVDeck, the **Chimera** voice runtime (`chimerad`), and our **Persistent-World** video memory nodes are **alpha research software**. Every benchmark claim we publish includes paired negative controls (cold baselines, shuffled placebos, zero-prefix checks, and honest `KILL` / `PARTIAL` verdicts), and our CPU unit & course suites are deterministic. At the same time, larger multi-turn coding workloads (such as messy SWE-bench repos at `5M`-token scale), live full-duplex voice, and hardware generalization across community GPUs and CPUs are still undergoing active independent proofing. Treat this Space as a hands-on research lab to test and poke at!

---

## Where We Are · What's Proven · Where We're Going

- **What's Proven Today (Audited With Paired Negative Controls):**
  - **Mid-Bus Edit, Yoink & Zero-Prefill Reload:** Independently compiled `.kvb` bricks behind an immutable `T0` anchor work across **6 model-architecture adapters** (`NoPE+GDN`, `RelativeBias`, `NeoX RoPE`, `IMRoPE`, `MRoPE+QSA`, and `Gemma-4 D/2 Prop-RoPE`) in pure PyTorch/`transformers`, `llama.cpp`, and Flare/Helios.
  - **Long-Horizon Tombstoned Memory (`.kvcore/` `RetconShear` *(B10)*) & `5M`-Token Multi-Hop:** **`48/48` (`100%`) strict exact match & `0%` stale bleed** at proactive-interference Depth-200 (`605` events) across `Qwen4-35B`, `Gemma-4-31B`, and `Gemma-4-12B` (`7.05×–120.54×` wave speedups), plus **`17/18` (`94.4%`)** coupled multi-file reasoning and **`0.867 ms` live mid-session contract edits at `5,013,504` tokens** with zero `5M` re-prefill.
  - **Cross-Modal Voice & Persistent Video World Memory:** Audio KV grafting (`Exp X5-v2`) holds `0.00 pp` relative loss through `+6 dB` fan noise, `CH3-v2` steers untagged prompts with a `441 KB` self-gating QSA adapter at exact `0.000000` Base-KV KL, and `MiniMax-H3` + `ComfyUI-MAINodes` hold `70.5 s` zero-decay multi-room persistence (`-99.1%` ghost reduction vs. official `Geiru Best`).
- **Where We're Going (Active Alpha Proofing):**
  - Stress-testing the **3-Tier `5M` Coding Fallback Ladder** — specifically **Tier 2 (`A12e`)** targeted Working-KV subagent forks + `.kvcore/` `RetconShear` traceback-hop self-repair on messy real-world SWE-bench repositories.
  - Hardening `chimerad` (the 6-organ voice operating model + Studio `chimera_voice` live mic panel) in reverberant real-world rooms.
  - Expanding community GPU/CPU compatibility, independent replications, and reproducible single-command benchmarks.

---

## Dig Deeper

<details>
<summary><strong>1-Env-Var Pure Apache-2.0 Model Presets (<code>KVLINK_PRESET</code>)</strong></summary>

Set a single Space Variable **`KVLINK_PRESET`** (default: **`auto`** — automatically picks `olmicro-2.7b-gpu` on CUDA GPUs and `olmicro-810m-cpu` on `$0` Free CPU Spaces):

| `KVLINK_PRESET` | Model (Pure Apache-2.0) | Architecture (`KVArchAdapter`) | Approx Size | Hardware Tier |
|---|---|---|---|---|
| **`olmicro-2.7b-gpu`** (alias: `olmicro-2.7b`, `t4`) | `allenai/olmicro-2.7b-base` | `olmicro_nope_gdn` (NoPE + GDN) | `~5.4 GB` BF16 | **Dedicated GPU (`T4` / `L4` / `A10G`)** |
| **`olmicro-810m-cpu`** (alias: `olmicro-810m`, `cpu`) | `allenai/olmicro-810m-base` | `olmicro_nope_gdn` (NoPE + GDN) | `~1.6 GB` | **`$0` Free HF CPU Space** |
| **`olmicro-275m-cpu`** (alias: `olmicro-275m`, `cpu-fast`) | `allenai/olmicro-275m-base` | `olmicro_nope_gdn` (NoPE + GDN) | `~550 MB` | **`$0` Free HF CPU Space** (ultra-fast) |
| **`qwen35-0.8b-cpu`** (alias: `qwen3.5-0.8b`) | `Qwen/Qwen3.5-0.8B` | `qwen35_gdn_imrope` (Hybrid GDN + QSA) | `~1.6 GB` | **`$0` Free HF CPU Space** |
| **`qwen25-0.5b-cpu`** (alias: `qwen2.5-0.5b`) | `Qwen/Qwen2.5-0.5B-Instruct` | `rope_standard` (NeoX RoPE) | `~1.0 GB` | **`$0` Free HF CPU Space** |

> Explicit overrides (`KVLINK_MODEL`, `KVLINK_ARCH`, `KVLINK_DEVICE`, `KVLINK_DTYPE`) remain 100% supported for any custom Hugging Face checkpoint (e.g., `thinkingmachines/Inkling-2-Mini`, `Qwen/Qwen3-4B`, etc.).

</details>

<details>
<summary><strong>Verified <code>v0.5.4</code> Research Highlights (Plain-Language Summary)</strong></summary>

- **`5,013,504`-Token Reasoning & Live Edits (`4.78×` Beyond `1M` Native):** `17/18` (`94.44%`, `9/9` chained multi-hop, `0.562 ms` blind Stage-1 routing) + **`0.867 ms` live mid-session `.kvcore/` `RetconShear` *(B10)* contract edit at `5M`** with zero `5M` re-prefill (`6/6` `v2` pass, `0/6` bleed, `p = 0.03125`) + cross-family 3-seed replication (`41/54 = 100.0%` Oracle retention across `Qwen4-35B` & `Gemma-4-31B`, `p = 0.00391`).
- **Triple-Crown `.kvcore/` `RetconShear` *(B10)* Depth-200 (`605` Events):** **`48/48` (`100.0%`) strict exact match & `0.0%` stale bleed** (`7.05×` `Qwen4-35B`, `23.02×` `Gemma-4-31B` [`80/80` across Depths `10..200`, `p = 1.65e-24`], and **`120.54×`** `Gemma-4-12B` `3,183.5 → 26.4 s`, `p = 3.05e-5`).
- **Persistent Multi-Room Video World Memory (`MiniMax-H3`) & `ComfyUI-MAINodes`:** `70.5 s` 12-clip zero-decay rollout (`SSIM 0.797 → 0.811`), `100%` bidirectional `ADD → DELETE`, **`-99.1%` ghost reduction vs. full official `Geiru Best`** (`N = 5` diverse worlds, `p = 0.000081`, `dz = -7.33`), 3-Lane Storyboard Bus (`T0/T1/T2` + `SceneBank` Room-A Yoink/Return), `3.40×` @ `4,096t`, and `Top-8` `1.29×` Selective DiT Dual-Keystone.
- **Chimera 6-Organ Voice, Fan-Noise Immunity & `441 KB` Self-Gating QSA:** `Exp X5-v2` holds `0.00 pp` bridge degradation through `+6 dB` fan noise, click-free `StatefulCausalStreamDecoder` (`+116.6 dB` SNR, `0` clicks) + single-speaker `p302` `10.74 dB` expressive cure (`p = 3.05e-5`) + real-room `RT60` reverb (`D10-v3` `93.8%`, `Duplex-JEPA >= 96.26%` Calm `α = 0`), `441 KB` `CH3-v2` QSA `[L15, L19, L23]` (`0.000000` Base-KV KL, `G2 = ∞`, `+56.0 pp`, `0` external hooks), and `chimerad` + Studio `chimera_voice` live mic runtime (`SpeculativeTurnState` + `<say>` normalizer).

</details>

<details>
<summary><strong>Local Launch &amp; 12-Module Hands-On CPU Course (<code>M00–M11</code>)</strong></summary>

```bash
# List built-in Pure Apache-2.0 presets:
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

- **Learn From First Principles on CPU (`<5s` per lab, zero `torch`):** [KVDeck 12-Module Interactive Course (`M00–M11`)](../docs/course/README.md)
- **Full Repository & Scoreboard:** [`matlowai/KVDeck`](https://github.com/matlowai/KVDeck) · [`docs/SCOREBOARD.md`](../docs/SCOREBOARD.md)

</details>
