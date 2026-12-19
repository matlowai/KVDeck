# KVDeck Course: From Attention to Composable Minds

> **Systems, Geometry & Scientific Method of Modular KV Memory, Cross-Scale Transport, and Long-Horizon Agentic Cores**

Welcome to the official hands-on course for **KVDeck / KVLink** (`v0.5.4`). Every module follows a deliberate **3-Beat Rhythm**:
1. **Core Text (`modules/M0X_*.md`):** Physical intuition & code first → minimal exact math → real lab receipts (both wins **and** honest kills).
2. **Interactive Permutation Notebook (`notebooks/M0X_*.ipynb`):** Guided problems & systematic parameter permutations that let you *break* naive baselines, sweep the key variables yourself, and verify every mathematical law interactively on CPU (`<5s`, zero GPU / zero `torch` required!).
3. **Go Deeper & Open Rabbit Holes (end of each module):** Deeper mathematical/systems connections and future research threads to explore later — giving you full onboarding without overwhelming the core path.

> [!NOTE]
> **Alpha / Research Preview — Under Active Proofing:** Every interactive CPU lab in this course (`M00–M11`) is deterministic (`<5s` on CPU, zero `torch`) and every empirical receipt we report includes paired negative controls (cold baselines, shuffled placebos, zero-prefix checks, and preserved honest `KILL` / `PARTIAL` verdicts). At the same time, the broader **KVDeck**, **Chimera** voice runtime, and **Persistent-World** video subsystems taught across these modules are **alpha research software** still undergoing independent proofing, multi-turn real-world stress testing (such as messy SWE-bench tasks at `5M–10M`-token scale), and hardware generalization across community GPUs and CPUs. Expect rapid iteration, verify invariants on your own workloads, and treat every frontier track as a live scientific claim to test rather than finished turnkey infrastructure.

- **Master Super-Structure & Gap Audit:** [COURSE_BLUEPRINT.md](COURSE_BLUEPRINT.md)
- **Prerequisites & Primers:** [APPENDIX_MATH_PRIMER.md](APPENDIX_MATH_PRIMER.md) · [APPENDIX_SYSTEMS_AND_HARDWARE.md](APPENDIX_SYSTEMS_AND_HARDWARE.md)

## Interactive Curriculum (`M00–M11` · `<5s` Each on CPU, Zero `torch`)

Run every notebook headlessly on CPU with `pip install -e ".[dev]" && pytest tests/test_course_notebooks.py` (or open any `.ipynb` locally in Jupyter / VS Code):

| # | Lesson (`modules/`) | Interactive CPU Lab (`notebooks/`) | Focus |
| :-: | :--- | :--- | :--- |
| **M00** | [M00: Measurement Hygiene](modules/M00_measurement_hygiene.md) | [M00 Notebook](notebooks/M00_measurement_hygiene.ipynb) | Anti-sandbagging, `256k` output allowance, cold-cache & McNemar hygiene |
| **M01** | [M01: Hybrid Memory](modules/M01_hybrid_memory.md) | [M01 Notebook](notebooks/M01_hybrid_memory.ipynb) | Attention KV vs. GDN fast weights, `KVB2OFFL`, 7-family `KVArchAdapter` registry & `KVPlayground` Mid-Bus Yoink/DMA |
| **M02** | [M02: `.kvb` Composition Geometry](modules/M02_kvb_composition_geometry.md) | [M02 Notebook](notebooks/M02_kvb_composition_geometry.ipynb) | `decay_blend` vs. Löwdin `jepa_gdn_ortho_sym_norm`, `K=8` invariance |
| **M03** | [M03: Boundaries & Hives](modules/M03_boundaries_and_hives.md) | [M03 Notebook](notebooks/M03_boundaries_and_hives.ipynb) | `K=8` Super-Scout Streaming Hives up to `4.52M` tokens, Adaptive-`K` guard |
| **M04** | [M04: Two-Tier SWR Memory](modules/M04_two_tier_swr_memory.md) | [M04 Notebook](notebooks/M04_two_tier_swr_memory.ipynb) | Active-KV `L3` Concept Maps, Chrono Ledgers & `Δ_goodies` delta harvesting |
| **M05** | [M05: JEPA, `SIGReg` & AST-CoW](modules/M05_jepa_sigreg_and_cow.md) | [M05 Notebook](notebooks/M05_jepa_sigreg_and_cow.ipynb) | Dual-channel `L1 IDF + L1.5 SIGReg` routing, `HippocampalIndex`, `FastAST-CoW` |
| **M06** | [M06: Cross-Scale KV Transport & Chimera Voice](modules/M06_cross_scale_kv_transport.md) | [M06 Notebook](notebooks/M06_cross_scale_kv_transport.ipynb) | `CacheBridge` `12B → audio-free 31B`, **`PlatoEar v3/v4` (`51.89 MB`, `10.34%`/`13.48%` WER, `0.0 KL`, `T168/176–178`) + `Option B` `KILL` (`T179`)**, **`Duplex-JEPA v4b` (`437.68 KB`, `0.77 ms`, `0.8932` W/Y, `T173`)**, `SteerSpeech-CH3v3` (`T171`), `JELAR` (`T174`), `B=16/24` codec (`T150`) & live `80 ms` Direct Neural Audio WS (`T165`) *(Alpha)* |
| **M07** | [M07: Agentic Memory & `.kvcore`](modules/M07_agentic_memory_and_kvcores.md) | [M07 Notebook](notebooks/M07_agentic_memory_and_kvcores.ipynb) | Composable `.kvcore/` Souls & 4-Layer Studio Editor, `Protocol B v4` pooled `N=48` honest `KILL` (`T133b`), **4-Family Quadruple-Crown Depth-200 `RetconShear` (`T153`)**, `10M` SWE (`109%` Oracle), `16`-Char `4`-Room RPG (`T151`) & MCP *(Alpha)* |
| **M08** | [M08: Frontier Math Capstones](modules/M08_frontier_math_capstones.md) | [M08 Notebook](notebooks/M08_frontier_math_capstones.ipynb) | `Keystone-KVB`, `5M → 10M` Coding Ladder (`A12c–A12g` + `K-NANO-SWE5M` + `Hippo-v3`), `ComfyUI-MAINodes` **v4** (`SurgicalRetake` vs Fair `Ref2V` `77×`/`71×`, `T172`), **`PlatoKey v2` (`50.3 MB`) + `PlatoKey-VL v2` (`78.8 MB`, `99.5%` CLIP, `100%` `p302`)**, & **`TAEH3` (`9.15 ms`, `771×` Step-4 live eye, `T175`)** *(Alpha)* |
| **M09** | [M09: Low-Level Kernels & Arch](modules/M09_lowlevel_kernels_and_arch.md) | [M09 Notebook](notebooks/M09_lowlevel_kernels_and_arch.ipynb) | SM120 CUDA `compose_gdn_ortho`, `KVB2/KVB3`, 7-family `KVArchAdapter` (`Mistral5` Pure-NoPE GDP `4.17M–5.16M` VRAM proof `T143/149/153`) & **Compiled `flare-h7-chimera-audio` (`bac220a1`, `audio_embeds_spans`, `842–1,194 tok/s`, Gate 9 `5M` `7.47 ms`, `MTP-0` `0.0 KL`, `T167/169/176`)** |
| **M10** | [M10: KV-OS Coherency & TimeMachine](modules/M10_kvos_coherency_and_timemachine.md) | [M10 Notebook](notebooks/M10_kvos_coherency_and_timemachine.ipynb) | `KVOSRuntime`, `kvdeckd`, TimeMachine, `pi-kvdeck`, `LCARSWatchdog`, 4-Layer `.kvcore/` Editor, **`flare_audio_bridge.py` (`8d43cdb`) + `PlatoEar v4` / `Duplex-JEPA v4b` Direct Neural Audio WS (`T165/169/173/178`)** & 4-Family Depth-200 `RetconShear` *(Alpha)* |
| **M11** | [M11: Execution Loops & Harnesses](modules/M11_execution_loops_and_harnesses.md) | [M11 Notebook](notebooks/M11_execution_loops_and_harnesses.ipynb) | `CrossCheck` *(B4/B9)* (`crosscheck.py`), `bwrap` grounding, `5M → 10M` coding ladder (`A12e–A12g` `109%` Oracle) & C8 audit rituals *(Alpha)* |

- **Shared Notebook Helpers:** [notebooks/_common.py](notebooks/_common.py)
- **Starter `.kvcore/` Bundles:** [strict_systems_engineer_starter.kvcore/](cores/strict_systems_engineer_starter.kvcore/) · [exploratory_architect_starter.kvcore/](cores/exploratory_architect_starter.kvcore/)
