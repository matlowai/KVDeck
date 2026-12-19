# Independent Convergence Timeline & Conceptual Attribution

> **Purpose:** Preserve an auditable, timestamped record of **independent parallel convergence** between Project Chimera / `KVDeck` (`PlatoEar`, `PlatoKey`, `Exp X5`) and contemporaneous late-2026 research — alongside explicit **clean-room conceptual attributions** and license firewalls for every external project studied.

---

## 1. Independent Convergence: Frozen-LLM Direct Neural Audio & Cross-Modal Grafting

In December 2026, two independent efforts converged on the same architectural thesis: **grafting continuous sensory/speech organs directly onto a 100%-frozen LLM at `0.00000000` text-path drift rather than fine-tuning monolithic omni weights or relying on cascaded speech-to-text relays**.

### Contemporaneous Reference Anchor
- **Paper:** *Skydive Duo: Bridge, Don't Swallow — A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech* (`arXiv:2612.27098`)
- **arXiv submission timestamp:** `2026-12-16 13:10:35 EST` (`18:10:35 GMT`)
- **arXiv public announcement:** `2026-12-16 20:00 EST` (`datestamp: 2026-12-17`, `01:00 UTC`)
- **First ingested by our local Frontier Radar:** `2026-12-19 08:51 EST` (`13:51 UTC`)

### Verified Project Chimera / `KVDeck` Chronology (Public Git, Private Git & Internal Local)

| Timestamp (`EST`) | Relative to `arXiv:2612.27098` | Visibility / Provenance | Repo / Commit / Artifact | Milestone Recorded |
|---|---|---|---|---|
| **`2026-11-26 00:02–10:25`** | **20 days before submit** | **Internal Local** *(untracked in local `musubi-tuner` checkout)* | `tools/h3_lfm3_graft/cache_graft.py`, `docs/h3_lfm3_graft/PLAN.md`, `tests/test_h3_lfm3_graft.py` | Audio-aware multimodal encoder (`LFM3`) grafted onto frozen `MiniMax-H3` with swap-audio & mute falsification controls (`h3_lfm3_graft`). |
| **`2026-12-05 23:14`** | **11 days before submit** | **PUBLIC GitHub** (`matlowai/KVDeck`, `origin/main`) | `3962776`: `experiments/python/fit_platos_key_kv.py`, `backends/llama_cpp/drivers/kv-bricks-plato.cpp` | First frozen-LLM cross-model KV representation projection (`Plato's Key`). *(Repo created `2026-12-06 04:14Z`.)* |
| **`2026-12-13 23:45`** | **3 days before submit** | **PRIVATE GitHub** (`matlowai/h3-platos-key`, `origin/main`) | `c1da84b`: `docs/ROADMAP.md`, `docs/SYNERGY_AND_LESSONS.md` | Zero-drift LSE-preserving stream mounting into frozen attention + Stage-2 cross-model audio grafting (`H3 Audio -> Wan 2.2`). |
| **`2026-12-14 22:46`** *(pushed `23:54`)* | **~37 hrs before submit** | **PUBLIC GitHub** (`matlowai/h3-audio-explorations`, `origin/main`) | `fbea35c`: `hypotheses/04_finetuning_and_cross_model.md` | Publicly pushed Track-4 *Audio Fine-Tuning & Cross-Model Audio Grafting* + `DeTangle` null-space excision. |
| **`2026-12-16 03:40`** | **9.5 hrs before submit** | **PRIVATE GitHub** (`matlowai/KVDeck-lab-private`, `origin/main`) | `242442c`: `CROSS_MODEL_KV_DEEPSEEK_SYNTHESIS.md` (+ local `Exp X1/X2` `06:09–09:56 EST`) | Frozen-LLM `0.000000` Base-KV KL cross-model KV grafting (`Glue LoRA`) & Platonic bridge architecture. |
| **`2026-12-16 18:55–18:59`** | **~1 hr before arXiv announcement** *(5h45m after submit)* | **PRIVATE GitHub** (`matlowai/KVDeck-lab-private`, `origin/main`) | `7dc897d`: `SYNTHESIS_16MODES_EVENING_20261216.md`, `STUDY_PROTOCOL_COMPOSABLE_CORES_AND_LIVE_AGENT.md` | Pre-registered **`Exp X5`** (zero-shot `Gemma-4-12B` Audio -> audio-free frozen `Gemma-4-31B` KV grafting) right after `Exp X4` (`18:10 EST`, `96.9%` verbatim). |
| **`2026-12-16 19:06–21:37`** | **Started 54 min before arXiv announcement** | **Internal Local** -> **PRIVATE GitHub** (`Dec 17 00:50`, `c88aa7a`) | `day_box0_x5_audio_graft/smoke_test_x5.py` -> `RESULTS_EXP_X5_AUDIO_GRAFT.md` | First live audio-to-frozen-LLM graft proof (`95.83%` C1 spoken verbatim EM into audio-free frozen `31B` at `0.00000000` KL) + `Chimera-Qwen4` spec. |
| **`2026-12-17 00:49`** | **~4.8 hrs after arXiv announcement** | **PUBLIC GitHub** (`matlowai/KVDeck`, `origin/main`) | `8ef8f74` & `f271206` (`docs/course/modules/M00–M11` + `pi-kvdeck`) | First **public** GitHub appearance of `Exp X5` Direct Neural Audio KV grafting. |
| **`2026-12-17 18:26` – `2026-12-19 00:15`** | **1–2 days after arXiv announcement** | **PUBLIC GitHub + PUBLIC Hugging Face** (`MATLOWAI/*`) | `matlowai/KVDeck` (`0d9ae87`, `ff6cb62`, `8d43cdb`) + HF Collection `#3` (`PlatoEar`, `PlatoKey`, `Duplex-JEPA`, `SteerSpeech`) | Public `chimerad` 6-organ voice engine, compiled `flare-h7` audio-embeds seam (`1,177 tok/s`), and open Apache-2.0 Direct Neural Audio organ weights. |

### Architectural Differentiation (Concurrent Work Comparison)
While both efforts independently validated keeping the base LLM 100% frozen for zero text-path drift, the mechanisms differ sharply:
- **`Skydive Duo` (`arXiv:2612.27098`):** Trains `~3.63B` parameters of layer-wise additive QKV `CrossLink` projections across all 64 GDN + attention layers (`53.4 GB` VRAM, `160 ms` first-audio on a 4-stream `120 ms` lockstep circuit).
- **`Project Chimera` / `PlatoEar` (`matlowai/KVDeck`):** Anchors a **`47x` smaller `52–76 MB`** `PlatoEar` bridge cleanly at `Qwen4-35B-A3B`'s natural representation seam (`native_ple_248044`, `0.00000000` Text KL, `1,177 tok/s` compiled `flare-h7`), pairs it with bimodal `3.3–11.6 Hz` adaptive zoom + a **`1.27 MB` `20 ms / 60 ms` music-proof detached `SAD`** (`0/24` unseen `0 dB` FLAC false positives) + **`387 KB` `Duplex-JEPA v5`**, drives **`DUET` norm-adaptive zero-click emotion steering (`2,777 -> 0` clicks)** + **`JELAR`** affective coupling, and solves **Compositional 4-Organ Memory Shock (`PrefixCure`)** under mounted persistent `.kvb` memory bricks.

---

## 2. Clean-Room Conceptual Attributions & License Firewall

`KVDeck` (`matlowai/KVDeck`) is released under **Apache-2.0**. When studying external open-source ecosystems with incompatible copyleft licenses (such as **AGPL-3.0**), our engineering policy is a strict **one-way clean-room firewall**: **zero code, schemas, prompts, or assets are copied, ported, or derived**; only high-level architectural concepts are studied and implemented independently from scratch, with explicit conceptual attribution below.

| External Project / Paper | License | Attribution Scope (Concepts Only — Zero Code Copied) |
|---|---|---|
| **`Pasta-Devs/Marinara-Engine`** | **AGPL-3.0** *(strict clean-room firewall)* | Conceptual inspiration for: (1) 3-stage batched JSON sidecar orchestration (`pre` / `parallel` / `post`) with bounded turn lookback, (2) swipe-anchored committed state snapshots separating mutable turn state from immutable prefix memory, (3) 60-second setup-questionnaire compilation into structured world/persona profiles, and (4) explicit epistemic audience isolation (upgraded in `KVDeck` to per-character `.kvb` memory decks). |
| **`SillyTavern/SillyTavern`** | **AGPL-3.0** *(strict clean-room firewall)* | Empirical failure-mode analysis of sliding-depth prompt injections, offset-0 lorebook splicing, and retroactive `minDepth` regex rewrites that break LLM prefix KV caching — motivating `KVDeck`'s append-only immutable `.kvcore/` prefix assembly. |
| **Mid-Stream Phase-Switched Decoding** *(community discussion, `Robot1me`)* | Concept | Conceptual inspiration for switching `T=0.0` grammar-constrained state decoding to `T=1.0` prose decoding on the same live KV / recurrent state without re-prefill. |
| **Late-2026 Concurrent Research (`arXiv`)** | `CC-BY-4.0` / Research | Explicitly cited as prior/concurrent art across our research portfolio: `Skydive Duo` (`2612.27098`), `HyperQuant` (`2606.23406`), `E8 Lattice Key Quantization` (`2610.15384`), `E8-QAT` (`2610.27699`), `NGQ2` (`2610.21810`), `ReplaySSM` (`2610.13778`), `ZenMargin` (`2611.39144`), `ScaleShift` (`2612.20134`), `Translating Hybrid KV Caches` (`2611.12062`), `Zero Entropy Speculative Decoding` (`2612.25280`), `HybridSpec` (`2611.04055`), `SoloSpec` (`2612.23239`), `Local Orthogonal Atlases` (`2612.09518`), and `DUET` (`2606.00066`). |
