# KVDeck Course: From Attention to Composable Minds

> **Systems, Geometry & Scientific Method of Modular KV Memory, Cross-Scale Transport, and Long-Horizon Agentic Cores**

Welcome to the official hands-on course for **KVDeck / KVLink**. Every module follows a deliberate **3-Beat Rhythm**:
1. **Core Text (`modules/M0X_*.md`):** Physical intuition & code first → minimal exact math → real lab receipts (both wins **and** honest kills).
2. **Interactive Permutation Notebook (`notebooks/M0X_*.ipynb`):** Guided problems & systematic parameter permutations that let you *break* naive baselines, sweep the key variables yourself, and verify every mathematical law interactively on CPU (`<5s`, zero GPU / zero `torch` required!).
3. **Go Deeper & Open Rabbit Holes (end of each module):** Deeper mathematical/systems connections and future research threads to explore later — giving you full onboarding without overwhelming the core path.

> [!NOTE]
> **Alpha / Research Preview — Under Active Proofing:** Every interactive CPU lab in this course (`M00–M13`) is deterministic (`<5s` on CPU, zero `torch`) and every empirical receipt we report includes paired negative controls (cold baselines, shuffled placebos, zero-prefix checks, and preserved honest `KILL` / `PARTIAL` verdicts). At the same time, the broader **KVDeck**, **Chimera** voice runtime, and **Persistent-World** video subsystems taught across these modules are **alpha research software** still undergoing independent proofing, multi-turn real-world stress testing (such as messy SWE-bench tasks at `5M–10M`-token scale), and hardware generalization across community GPUs and CPUs. Expect rapid iteration, verify invariants on your own workloads, and treat every frontier track as a live scientific claim to test rather than finished turnkey infrastructure.

- **Master Super-Structure & Gap Audit:** [COURSE_BLUEPRINT.md](COURSE_BLUEPRINT.md)
- **Prerequisites & Primers:** [APPENDIX_MATH_PRIMER.md](APPENDIX_MATH_PRIMER.md) · [APPENDIX_SYSTEMS_AND_HARDWARE.md](APPENDIX_SYSTEMS_AND_HARDWARE.md)

## Interactive Curriculum (`M00–M13` · `<5s` Each on CPU, Zero `torch`)

Run every notebook headlessly on CPU with `pip install -e ".[dev]" && pytest tests/test_course_notebooks.py` (or open any `.ipynb` locally in Jupyter / VS Code):

| # | Lesson (`modules/`) | Interactive CPU Lab (`notebooks/`) | What it is about |
| :-: | :--- | :--- | :--- |
| **M00** | [M00: Measurement Hygiene](modules/M00_measurement_hygiene.md) | [M00 Notebook](notebooks/M00_measurement_hygiene.ipynb) | How a benchmark can fool you, and what every test needs so that it does not |
| **M01** | [M01: Hybrid Memory](modules/M01_hybrid_memory.md) | [M01 Notebook](notebooks/M01_hybrid_memory.ipynb) | What a stored file contains: the KV cache of the attention layers and the running state of the recurrent ones |
| **M02** | [M02: `.kvb` Composition Geometry](modules/M02_kvb_composition_geometry.md) | [M02 Notebook](notebooks/M02_kvb_composition_geometry.ipynb) | How stored pieces are joined, and why the two kinds of memory need two different ways |
| **M03** | [M03: Boundaries & Hives](modules/M03_boundaries_and_hives.md) | [M03 Notebook](notebooks/M03_boundaries_and_hives.ipynb) | Where to cut a long text into pieces, and when not to cut it at all |
| **M04** | [M04: Two-Tier SWR Memory](modules/M04_two_tier_swr_memory.md) | [M04 Notebook](notebooks/M04_two_tier_swr_memory.ipynb) | What can be kept as a short text and what has to stay as stored memory |
| **M05** | [M05: JEPA, `SIGReg` & AST-CoW](modules/M05_jepa_sigreg_and_cow.md) | [M05 Notebook](notebooks/M05_jepa_sigreg_and_cow.ipynb) | How to find the right piece, and how to tell an edit that matters from one that does not |
| **M06** | [M06: Cross-Scale KV Transport & Chimera Voice](modules/M06_cross_scale_kv_transport.md) | [M06 Notebook](notebooks/M06_cross_scale_kv_transport.ipynb) | Handing the KV cache of one model to another, also for sound |
| **M07** | [M07: Agentic Memory & `.kvcore`](modules/M07_agentic_memory_and_kvcores.md) | [M07 Notebook](notebooks/M07_agentic_memory_and_kvcores.ipynb) | Memory for an agent that works for days: what changes, what stays, and how your own agents use KVDeck |
| **M08** | [M08: Frontier Math Capstones](modules/M08_frontier_math_capstones.md) | [M08 Notebook](notebooks/M08_frontier_math_capstones.ipynb) | Open questions: ideas from mathematics as small tests that can fail |
| **M09** | [M09: Low-Level Kernels & Arch](modules/M09_lowlevel_kernels_and_arch.md) | [M09 Notebook](notebooks/M09_lowlevel_kernels_and_arch.ipynb) | The low level: token borders, the file format for stored pieces, and the kernels on the card |
| **M10** | [M10: KV-OS Coherency & TimeMachine](modules/M10_kvos_coherency_and_timemachine.md) | [M10 Notebook](notebooks/M10_kvos_coherency_and_timemachine.ipynb) | Keeping several agents and their versions of the files in step, and looking back in time |
| **M11** | [M11: Execution Loops & Harnesses](modules/M11_execution_loops_and_harnesses.md) | [M11 Notebook](notebooks/M11_execution_loops_and_harnesses.ipynb) | Coding agents that check their work with real tests, and the mistakes such set-ups make |
| **M12** | [M12: 1M-Token Virtual-Memory KV OS](modules/M12_million_token_virtual_memory_os.md) | CPU Verification Exercises *(in M12 Beat 2)* | Many agents with a million tokens each on one card, by calculation and kernel tests |
| **M13** | [M13: Lockstep Sparse-ROI Video Batching](modules/M13_lockstep_sparse_roi_batching.md) | [M13 Notebook](notebooks/M13_lockstep_sparse_roi_batching.ipynb) | Several versions of one video computed side by side, reading the unchanged parts once |

- **Shared Notebook Helpers:** [notebooks/_common.py](notebooks/_common.py)
- **Starter `.kvcore/` Bundles:** [strict_systems_engineer_starter.kvcore/](cores/strict_systems_engineer_starter.kvcore/) · [exploratory_architect_starter.kvcore/](cores/exploratory_architect_starter.kvcore/)
