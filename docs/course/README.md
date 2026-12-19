# KVDeck Course: From Attention to Composable Minds

> **Systems, Geometry & Scientific Method of Modular KV Memory, Cross-Scale Transport, and Long-Horizon Agentic Cores**

Welcome to the official hands-on course for **KVDeck / KVLink** (`v0.5.6`). Every module follows a deliberate **3-Beat Rhythm**:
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
| **M00** | [M00: Measurement Hygiene](modules/M00_measurement_hygiene.md) | [M00 Notebook](notebooks/M00_measurement_hygiene.ipynb) | Anti-sandbagging, `256k` output allowance, cold-cache & McNemar hygiene, fail-closed unmount law & clean-room attribution ([`CONVERGENCE_AND_ATTRIBUTION.md`](../CONVERGENCE_AND_ATTRIBUTION.md)) |
| **M01** | [M01: Hybrid Memory](modules/M01_hybrid_memory.md) | [M01 Notebook](notebooks/M01_hybrid_memory.ipynb) | Attention KV vs. GDN/SWA fast weights, `KVB2OFFL`, 7-family `KVArchAdapter` registry, Universal Cold Lattice Hybrid Split (`1.92 GiB` `Igor` / `2.79 GiB` `Qwen4` @ `1M`) & `KVPlayground` Yoink/DMA |
| **M02** | [M02: `.kvb` Composition Geometry](modules/M02_kvb_composition_geometry.md) | [M02 Notebook](notebooks/M02_kvb_composition_geometry.ipynb) | `decay_blend` vs. Löwdin `jepa_gdn_ortho_sym_norm`, `K=8` invariance |
| **M03** | [M03: Boundaries & Hives](modules/M03_boundaries_and_hives.md) | [M03 Notebook](notebooks/M03_boundaries_and_hives.ipynb) | `K=8` Super-Scout Streaming Hives up to `4.52M` tokens, Adaptive-`K` guard |
| **M04** | [M04: Two-Tier SWR Memory](modules/M04_two_tier_swr_memory.md) | [M04 Notebook](notebooks/M04_two_tier_swr_memory.ipynb) | Active-KV `L3` Concept Maps, Chrono Ledgers & `Δ_goodies` delta harvesting |
| **M05** | [M05: JEPA, `SIGReg` & AST-CoW](modules/M05_jepa_sigreg_and_cow.md) | [M05 Notebook](notebooks/M05_jepa_sigreg_and_cow.ipynb) | Dual-channel `L1 IDF + L1.5 SIGReg` routing, `HippocampalIndex`, `FastAST-CoW` |
| **M06** | [M06: Cross-Scale KV Transport & Chimera Voice](modules/M06_cross_scale_kv_transport.md) | [M06 Notebook](notebooks/M06_cross_scale_kv_transport.ipynb) | `CacheBridge` `12B → audio-free 31B`, **`PlatoEar v5` (`76.25 MB`, `8.46%` WER, `7.21%` clean, `kids 1.000/1.000`, `760.19 tok/s`, `0.0 KL`) + `Option B` `KILL` + `PrefixCure`**, **`Duplex-JEPA v5` (`20 ms` / `63.8 ms` BI) + `1.265 MB` Detached `SAD` (`0/24` FLAC FP)**, `DUET` zero-click `SteerSpeech-CH3v5b`, real-human `Expresso` `JELAR v4` (`76.04%` PW / `85.42%` pairwise) & `B=16/24` codec *(Alpha)* |
| **M07** | [M07: Agentic Memory & `.kvcore`](modules/M07_agentic_memory_and_kvcores.md) | [M07 Notebook](notebooks/M07_agentic_memory_and_kvcores.ipynb) | Composable `.kvcore/` Souls, clean-room **`Chimera Chat`** batched sidecars & swipe snapshots, `Protocol B v4` pooled `N=48` honest `KILL`, **4-Family Depth-200 `RetconShear`**, Compositional 4-Organ Memory Shock & `PrefixCure`, `10M` SWE (`109%` Oracle) & MCP *(Alpha)* |
| **M08** | [M08: Frontier Math Capstones](modules/M08_frontier_math_capstones.md) | [M08 Notebook](notebooks/M08_frontier_math_capstones.ipynb) | `Keystone-KVB`, `5M → 10M` Coding Ladder, `ComfyUI-MAINodes` **v4** (`SurgicalRetake` `77×`/`71×`), **Arc 2 100% Closed: Nonlinear Pullback `PlatoKey-VL v4` (`84.59 MB`, `p=0.0008` vs Haar shuffle), `N=100` Dual-Gate (`0.9344` AUROC, `25.14 ms`) + Commitment Horizon Step-4 Abort→`R4`, & 3-Brain Triangle Holonomy $F_\triangle$ (`0.8765` subtle drift, `p=4.3e-5`)** *(Alpha)* |
| **M09** | [M09: Low-Level Kernels & Arch](modules/M09_lowlevel_kernels_and_arch.md) | [M09 Notebook](notebooks/M09_lowlevel_kernels_and_arch.ipynb) | SM120 CUDA `compose_gdn_ortho`, `KVB2/KVB3`, 7-family `KVArchAdapter`, compiled `flare-h7-chimera-audio` (`2beb50f7` exact `T=0.0` `MTP-0`), & **Arc 1 100% Closed: Cold Lattice `RHT + E8P-18b` (`1,118–1,138.5 GB/s` > `NVFP4`, PCIe Gen5 `6.81×`/`6.58×`, `128k` RULER `100%` S-NIAH vs `0%` Wrong-Key, & honest `E8 ∩ E2M1` roofline split)** |
| **M10** | [M10: KV-OS Coherency & TimeMachine](modules/M10_kvos_coherency_and_timemachine.md) | [M10 Notebook](notebooks/M10_kvos_coherency_and_timemachine.ipynb) | `KVOSRuntime`, `kvdeckd`, TimeMachine, **`pi`-Killer `v0.8` (`kvdeck pi`/`chat`/`canary`/`pack`, Progressive-Disclosure MCP `97.88%` `T0` savings, `~45–61 ms` inline `KVDeckTUI`, AST-hardened `mcp_batch_py`, modular AAIF `seam_packs`)**, `brick_mount_guard.py` (`seq_len=0`), `Chimera Chat` & `20 ms` Direct Neural Audio WS *(Alpha)* |
| **M11** | [M11: Execution Loops & Harnesses](modules/M11_execution_loops_and_harnesses.md) | [M11 Notebook](notebooks/M11_execution_loops_and_harnesses.ipynb) | `CrossCheck` *(B4/B9)*, `bwrap` grounding, `5M → 10M` coding ladder (`109%` Oracle), **honest `Takens-H1` 0-D fixed-point kill → `< 5 ms` zero-$H_1$ gate (`1.0000` AUROC) → `Igor` (`442 tok/s` `DFlash-2` / `93.2%` `xgrammar`) `2.41 s` rescue cascade & `16/16` blind config red-teamer** *(Alpha)* |

- **Shared Notebook Helpers:** [notebooks/_common.py](notebooks/_common.py)
- **Starter `.kvcore/` Bundles:** [strict_systems_engineer_starter.kvcore/](cores/strict_systems_engineer_starter.kvcore/) · [exploratory_architect_starter.kvcore/](cores/exploratory_architect_starter.kvcore/)
