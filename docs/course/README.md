# KVDeck Course: From Attention to Composable Minds

> **Systems, Geometry & Scientific Method of Modular KV Memory, Cross-Scale Transport, and Long-Horizon Agentic Cores**

Welcome to the official hands-on course for **KVDeck / KVLink**. Every module follows a deliberate **3-Beat Rhythm**:
1. **Core Text (`modules/M0X_*.md`):** Physical intuition & code first → minimal exact math → real lab receipts (both wins **and** honest kills).
2. **Interactive Permutation Notebook (`notebooks/M0X_*.ipynb`):** Guided problems & systematic parameter permutations that let you *break* naive baselines, sweep the key variables yourself, and verify every mathematical law interactively on CPU (`<5s`, zero GPU / zero `torch` required!).
3. **Go Deeper & Open Rabbit Holes (end of each module):** Deeper mathematical/systems connections and future research threads to explore later — giving you full onboarding without overwhelming the core path.

- **Master Super-Structure & Gap Audit:** [COURSE_BLUEPRINT.md](COURSE_BLUEPRINT.md)
- **Prerequisites & Primers:** [APPENDIX_MATH_PRIMER.md](APPENDIX_MATH_PRIMER.md) · [APPENDIX_SYSTEMS_AND_HARDWARE.md](APPENDIX_SYSTEMS_AND_HARDWARE.md)

## Directory Layout

```text
docs/course/
├── README.md                           # Course overview & navigation
├── COURSE_BLUEPRINT.md                 # Master super-structure, dependency graph & gap audit
├── APPENDIX_MATH_PRIMER.md             # 3-page NumPy math primer (Gram, Löwdin, erank, McNemar)
├── APPENDIX_SYSTEMS_AND_HARDWARE.md    # KV page math, arenas, RAM-PLE vs Disk-PLE, MTP-7
├── modules/                            # Core lessons + "Go Deeper" sections (M00–M11)
│   ├── M00_measurement_hygiene.md
│   ├── M01_hybrid_memory.md
│   ├── M02_kvb_composition_geometry.md
│   ├── M03_boundaries_and_hives.md
│   ├── M04_two_tier_swr_memory.md
│   ├── M05_jepa_sigreg_and_cow.md
│   ├── M06_cross_scale_kv_transport.md
│   ├── M07_agentic_memory_and_kvcores.md
│   ├── M08_frontier_math_capstones.md
│   ├── M09_lowlevel_kernels_and_arch.md
│   ├── M10_kvos_coherency_and_timemachine.md
│   └── M11_execution_loops_and_harnesses.md
├── notebooks/                          # Interactive permutation .ipynb labs (M00–M11)
│   ├── _common.py                      # Shared deterministic RNG, formatting & assertion helpers
│   ├── M00_measurement_hygiene.ipynb
│   ├── M01_hybrid_memory.ipynb
│   ├── M02_kvb_composition_geometry.ipynb
│   ├── M03_boundaries_and_hives.ipynb
│   ├── M04_two_tier_swr_memory.ipynb
│   ├── M05_jepa_sigreg_and_cow.ipynb
│   ├── M06_cross_scale_kv_transport.ipynb
│   ├── M07_agentic_memory_and_kvcores.ipynb
│   ├── M08_frontier_math_capstones.ipynb
│   ├── M09_lowlevel_kernels_and_arch.ipynb
│   ├── M10_kvos_coherency_and_timemachine.ipynb
│   └── M11_execution_loops_and_harnesses.ipynb
└── cores/                              # Starter .kvcore/ JSON presets for Module 7 demos
```
