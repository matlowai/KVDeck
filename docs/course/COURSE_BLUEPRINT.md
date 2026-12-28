# Course Blueprint & Super-Structure: *From Attention to Composable Minds*

> **Status:** Complete `v0.5.16` Repo-Concept Sync (`2026-12-21`, `CP64+ / T242–T246 / T322–T329 / M13 Lockstep Sparse-ROI Video Batching`, `KVLink @ 6a29295`, `ComfyUI-MAINodes @ ad1392e`, **Alpha / Research Preview — Under Active Proofing**) — All **14 modules (`M00`–`M13`)** + **13 interactive `.ipynb` labs** + `M12` zero-GPU verification suite + 2 primers + 2 starter `.kvcore` bundles are synced through Ritual `#7` Iter `#20`: **New Module `M13` (Lockstep Sparse-ROI Multi-Variation Video Batching & 1-Block Crystal Weight Reuse)** shipping `4` simultaneous `864×480 × 73f` AV video clips (`MiniMax-H3 Alpha v0.5b`, `balanced_w4a8_early_sigma`) in **`54.14 s` vs. `119.22 s` (`2.20× faster` (one setup, see the correction in M13), warm-vs-warm `R-BENCH-001` `ratio=0.942`) inside `11.84 GiB` VRAM** (`Batch-2 = 37.59 s [1.59×] / 10.84 GiB`, `w_i8_reuses = 4,900`, `max_live_kv_blocks = 1`, `outside_bg_max_abs_err = 0.0`, `outside_roi_ssim = 0.9991–0.9997`, `selectivity = 47.7–57.4×`), building on **Capstone `M12` (Million-Token Virtual-Memory KV OS, `T249–T298`)** serving `C=64 @ 1,048,576 (1M)` hybrid `30-GDN / 10-QSA` inside **`1.309 GiB` VRAM (`1,004.3×` vs. `1,288.75 GiB` BF16; `0.4445 GiB` / `2,891.1×` compact)** at **`0.565 ms/agent`**, **5 Empirical KVDeck Agentic Laws (`M07 §7.7`, `T254–T301`)**, and **QSA-Orthogonality Law + `dpo_v16` (`M10 §5.F`)** ([`CONVERGENCE_AND_ATTRIBUTION.md`](../CONVERGENCE_AND_ATTRIBUTION.md)).  
> **Audience:** ML engineers, systems builders, and researchers with a solid baseline (PyTorch, Transformers, attention, basic linear algebra, LoRA) who want to follow, reproduce, and push the frontier of **KVDeck / KVLink**.  
> **Style (3-Beat Module Rhythm):**  
> 1. **Core Text (`modules/M0X_*.md`):** Physical intuition & code first → minimal exact math → real lab receipts (wins **and** honest kills).  
> 2. **Interactive Permutation Notebook (`notebooks/M0X_*.ipynb`):** Guided hands-on problems & systematic parameter permutations (sweeping `K`, order, `λ`, truncation, MSE vs. Fisher-KL, `2×2` `.kvcore` swaps, etc.) that execute cleanly in `<5s` on CPU with zero GPU & zero `torch` required!  
> 3. **Go Deeper & Open Rabbit Holes:** Curated advanced connections, edge cases, and future research threads (plus a 3-question Mini-16-Mode Check) to onboard builders cleanly while planting seeds we can revisit later.

---

## 1. The Super-Structure: Dependency Graph & Recurring Unifying Laws

Rather than 12 disconnected lectures, the entire course is woven around **5 recurring first-principles laws** that reappear at progressively higher layers of the stack:

| Law ID | Unifying Principle | Where It Appears Across the Course |
|---|---|---|
| **L1 · Honest Measurement** | A metric without cold controls, output ceilings, and adversarial placebos lies. | `M00` (foundation) → `M02` (permutation symmetry) → `M05` (length-matched `VoE-CoW`) → `M06` (shuffled+LoRA defensive-gating trap) → `M07` (`2×2` swap & `CSI`) → `M10` (A/A noise-floor calibration) → `M11` (`DWS-30` false-spec seduction & harness anti-sandbagging) |
| **L2 · Curved Geometry > Flat Euclidean** | Softmax & recurrent states live on curved manifolds (hypersphere / Stiefel / Fisher-Rao); Euclidean sums and MSE lose critical low-norm directions. | `M02` (`decay_blend` vs. Löwdin `C^{+/2}`) → `M05` (`IDX_K` cone collapse vs. `SIGReg` isotropy) → `M06` (MSE Ridge `3.1%` EM vs. Fisher-KL `96.9%` EM) → `M08` (Fisher Ridge & Gavish-Donoho shrinkage) → `M09` (`k_descale`-commuting FP8 MRoPE, Gemma-4 `D/2`-stride RoPE & `VReparo` `V`-drift) |
| **L3 · Boundaries & Local-to-Global Gluing** | Arbitrary token cuts create global obstructions; natural boundaries + overlap bridges preserve coherence. | `M01` (RoPE/NoPE & SWA boundaries) → `M03` (doc/turn boundaries, `K=1` vs. `K=4` overlap, streaming hives) → `M08` (Sheaf `H¹` cohomology) → `M09` (two-sided BPE seam legality & `KVB3` 4 KiB sections) → `M10` (content-addressed `WS=(base,δ)` & hotswap regimes) → `M11` (`<patch>` edit delimiters & double-`</think>` lane isolation) |
| **L4 · Declarative vs. Non-Parametric Duality** | Lossy text (`L3`) preserves declarative facts across models & tokenizers; raw tensor state (`L2` `.kvb`) is mandatory for exemplar manifolds & unbroken structure. | `M04` (`L3` Code/MDQA/SDQA parity vs. Many-Shot ICL `-21.9pp`; `Qwen4 → Gemma-4` `3.10×`) → `M05` (Dual-Channel routing) → `M07` (World State vs. Causal History) → `M09` (`DeepSeek-V4.1` Path 3A raw KV kill vs. Path 3B Platonic Engram Cartridge) |
| **L5 · Behavioral Target > Surface Norm** | Neural hidden-state norms react to syntax; only structural equivalence (AST) or downstream predictive divergence (`KL`) captures semantics. | `M05` (`VoE-CoW` kill-switch → `canonical_ast_hash` `1.000` AUROC) → `M06` (forward-KL `Exp X4`) → `M07` (live AST-CoW 50% refresh skip) → `M08` (`Edit-JEPA` & `Sheaf-CoW`) → `M10` (3-hash behavioral digest & dynamic test-footprint memoization) → `M11` (zero-leakage pre-patch repo test suites vs. self-authored probes) |

```mermaid
flowchart TD
    M00["M00: Measurement Hygiene & Anti-Sandbagging"] --> M01["M01: Hybrid Memory (Attention KV vs. GDN Fast Weights)"]
    M01 --> M02["M02: Modular .kvb Composition & Löwdin CUDA Geometry"]
    M01 --> M03["M03: Boundaries, Promoter Headers & 4.5M Streaming Hives"]
    M02 --> M03
    M03 --> M04["M04: Two-Tier Memory Law (Active-KV L3, Residual Δ & Cross-Model)"]
    M01 --> M05["M05: Latent Geometry, JEPA SIGReg, Routing & AST-CoW"]
    M04 --> M05
    M02 --> M06["M06: Cross-Scale & Cross-Modal KV Transport (CacheBridge X1–X5)"]
    M05 --> M06
    M04 --> M07["M07: Long-Horizon Agentic Loops & Composable .kvcore Minds"]
    M05 --> M07
    M06 --> M07
    M02 --> M08["M08: Frontier Math & Open Research Capstones"]
    M05 --> M08
    M06 --> M08
    M07 --> M08
    M01 --> M09["M09: BPE Seams, KVB3, FP8 MRoPE Kernels & Cross-Arch Geometry"]
    M02 --> M09
    M06 --> M09
    M05 --> M10["M10: KV-OS v3 Coherency Kernel, Footprint Memoization & Time-Machine"]
    M07 --> M10
    M00 --> M11["M11: Execution-Grounded Coding Loops, False-Spec Seduction & Harnesses"]
    M07 --> M11
    M10 --> M11
    M09 --> M12["M12: Million-Token Virtual-Memory KV OS (C=64 @ 1M)"]
    M10 --> M12
    M11 --> M12
    M08 --> M13["M13: Lockstep Sparse-ROI Video Batching & 1-Block Crystal Reuse"]
    M09 --> M13
    M12 --> M13
```

---

## 2. Detailed Module-by-Module Scaffold (`M00` – `M13`)

### Module 0 (`M00`) — Measurement Hygiene & The Anti-Sandbagging Contract
- **Prerequisite:** Basic Python + running an LLM API call.
- **Learning Objectives:** Spot silent benchmark sabotage before wasting GPU hours; design paired counterfactual evaluations with valid error bars.
- **First-Principles Topics:**
  1. Why thinking/reasoning models break under `4k/8k/32k` caps (`262,144` allowance, `65,536` floor; mandatory `MeanGen / MaxGen / Cutoffs` telemetry).
  2. Prefix-cache contamination & strict `cached_tokens == 0` cold baselines.
  3. Independent sample units (`N` tasks via cluster bootstrap / exact McNemar, never inflating `N` with repeated seeds).
  4. Adversarial placebos & negative controls (shuffled prefix, length-matched edit pairs, `flat_matched_effort` thinking-length control).
  5. Durable local raw capture (preserving all thinking tokens & token IDs locally without leaking them into grading or synthesis).
- **Lab Receipts (Wins & Kills):**
  - *Caught bugs:* `[:18000]` silent L3 truncation (`+8.64pp` once removed!), `flat_matched_effort` refuting the thinking-length confound (`9/16 → 8/16`), warm-cache rejection in Wave 8.
- **Code Anchors:** `journal_backup/output_policy.py`, `workstreams/canary_c8.py`, `tests/test_audit_sandbag_fixes.py`.
- **10-Min Micro-Lab (`labs/lab00_catch_the_sandbag.py`):** Intentionally run a buggy mock evaluator with 3 planted confounds (truncation, warm cache, seed-inflated `p`-value) and fix all 3 until the audit gate passes.
- **Potential Gap to Watch:** Does a newcomer understand *why* C8 concurrent waves + broker isolation matter for throughput vs. accuracy parity? Add a crisp 1-page sidebar on C8 batching & thermal telemetry hygiene.

---

### Module 1 (`M01`) — Inside Hybrid Memory: Attention KV Caches vs. Gated DeltaNet Fast Weights
- **Prerequisite:** `M00` + standard Transformer self-attention (`Q, K, V`) and RoPE.
- **Learning Objectives:** Understand what physically lives inside a `.kvb` brick on a hybrid GDN + Full-Attention model (`Qwen4-35B-A3B`) vs. SWA + Global-Attention (`Gemma-4-31B`).
- **First-Principles Topics:**
  1. Attention KV caches as **non-parametric episodic tables** (exact token lookup, `O(L)` memory, position-encoded via RoPE/MRoPE vs. position-invariant NoPE tail dimensions).
  2. Gated DeltaNet (GDN) recurrent states $S_t = \alpha_t S_{t-1} + \beta_t k_t (v_t - S_{t-1} k_t)^T$ as **1-step online gradient descent on associative memory** (`O(1)` memory per brick!).
  3. Anatomy of a `.kvb` / `KVB2OFFL` brick: KV pages + recurrent state spans + Block-4 NoPE selector keys (`IDX_K`) + special-token sanitization (`<|...|>`).
  4. Why mounting a `.kvb` brick cuts query prefill `-92.9%` to `-99.8%` with zero accuracy loss on single bricks (`H4` & Wave 9 `K=1`).
- **Lab Receipts:** Live RoPE vs. NoPE `+64`-tok shift invariance (`NoPE cos = 0.9923` vs. `RoPE cos = 0.6913`); `H4` `-92.9%` prefill parity.
- **Code Anchors:** `kvlink/arch/base.py`, `kvlink/studio/adapters.py`, `kvlink/studio/auto_router.py` (`parse_kvb2_offload_bytes`).
- **10-Min Micro-Lab (`labs/lab01_inspect_kvb2_and_gdn.py`):** Toy 2D GDN online-GD simulator in NumPy + decode a synthetic `KVB2OFFL` binary payload and verify RoPE vs. NoPE shift invariance.
- **Potential Gap to Watch:** Learners coming from pure Llama-style Transformers may never have seen linear attention / DeltaNet or `MRoPE` / partial RoPE (`partial_rotary_factor = 0.25` in Gemma-4). Include a visual diagram comparing Llama-3, Qwen4-35B (30 GDN + 10 QSA), and Gemma-4-31B (50 SWA + 10 Global)!

---

### Module 2 (`M02`) — Composing `.kvb` Bricks & The Geometry of Interference
- **Prerequisite:** `M01` + basic SVD / Gram matrices / eigenvalues.
- **Learning Objectives:** Explain why combining `K` independent `.kvb` bricks fails naively, derive `decay_blend` vs. Löwdin `C^{+/2}`, and understand how to fuse it into a `<1 ms` CUDA kernel.
- **First-Principles Topics:**
  1. Multi-brick composition: concatenating MRoPE-repositioned Attention KV pages + merging `K` GDN recurrent matrices $\{S_1, \dots, S_K\}$.
  2. Why `naive_last` and `naive_zero` lose, and why `decay_blend` exhibits an **inverted-U peaking at `K=4`** ($0.65^7 \approx 0.049$ early-brick erasure + Marchenko-Pastur interference bulk!).
  3. **Ordered Gram-Schmidt (`jepa_gdn_ortho_norm`) vs. Order-Invariant Löwdin Symmetric Orthogonalization (`jepa_gdn_ortho_sym_norm`)**: reducing full `[L, H, D, D]` state orthogonalization to a tiny `K × K` per-head FP64 Gram matrix (`G[i,j] = <ΔS_i, ΔS_j>`) + exact Frobenius `norm_preserve` (`normR = 1.0`, fixing `√K` norm blowup!).
  4. **Systems Engineering:** Turning `104–339 ms` PCIe `DtoH/HtoD` round-trips into **`0.62 ms` (`K=4`) / `1.38 ms` (`K=8`)** via 3 zero-spill FP64 SM120 CUDA kernels (`gram → warp Jacobi solve → fused apply`) + `ManifestViewCache` LRU eviction under arena pressure.
  5. **Production `K`-Regime Law:** `K <= 4 → decay_blend` (`74.1%` across `27×2`), `K >= 8 → jepa_gdn_ortho_sym_norm` (`+12.5pp`, `-51.6%` MeanGen, `-79.4%` MaxGen, `4.85 ms` live HTTP!). KVDeck itself uses `decay_blend` for every `K >= 3` since December 28, 2026 (`M02`).
- **Lab Receipts (Wins & Kills):**
  - *Win:* `39×–83×` live HTTP mount speedup; `1.70×` arena LRU stress test (`0` HTTP `507`s); `Olmicro-2.7B` & `Qwen3.5-2B` cross-family validation.
  - *Honest Null:* **MRoPE Relevance Reordering (`day_gpu0_mrope_order`, `354` trials)** — the 4-task probe flip (`2/4 → 4/4`) did NOT generalize (`natural_order 68.5% > asc 64.8%`, `p=0.75`); keep `natural_order`!
- **Code Anchors:** `kvlink/arch/base.py`, `tests/test_jepa_gdn_ortho.py`, `helios/src/kvlink/kvb2_fp8_mrope_shift.cu`, `helios/src/kvlink.rs`, `helios/src/server/runtime/kvlink.rs`.
- **10-Min Micro-Lab (`labs/lab02_gdn_interference_and_lowdin.py`):** Compose `K ∈ {1, 2, 4, 8, 16}` synthetic fast-weight memories with `naive_last`, `decay_blend`, `ortho_norm`, and `sym_norm`; plot recall SNR, permutation KL, and `√K` norm drift.
- **Potential Gap to Watch:** Make sure the exact mathematical equivalence ("orthogonalizing $D \times D$ matrices reduces identically to scalar weights $\alpha_k$ from a $K \times K$ Gram matrix") is derived step-by-step in 6 lines so readers see *why* it runs in `0.62 ms`!

---

### Module 3 (`M03`) — Breaking the 1M-Token Wall: Boundaries, Promoter Headers & Streaming Hives
- **Prerequisite:** `M02`.
- **Learning Objectives:** Design structure-aware brick partitions and bounded-VRAM streaming architectures that scale past `4.5M` tokens without OOMs or KV leaks.
- **First-Principles Topics:**
  1. Why arbitrary `1/4` token cuts break real workloads: MDQA (`4×` worse 2-seed SD), Long-Dialogue (`-12.5pp`), and compact multi-agent JSON logs (`K=4` `50.0%` vs. **`K=1` unsplit `84.4%`**, `p = 0.0034`!).
  2. Structural bricking taxonomy: Doc-Boundary alignment, Turn-Boundary + `512`-tok overlap bridges (`k4_turn_overlap`), Compact Unsplit `K=1` (`<= 96k`), and `64`-tok DNA Promoter Headers (`[Brick i/K | Module/Turns | Scope]`).
  3. **Streaming Evict-and-Scan Hives:** Virtualizing `815k–4.52M` tokens inside `<= 16,384` resident KV pages via wave extraction → parallel C8 Scout scans → strict `/v1/kv/evict` (`kvlink_brick_pages == 0`) → Coordinator synthesis.
  4. **Upgrading `K=4` Scouts → `K=8 sym_norm` Super-Scouts:** Doubling scout width (`128k → 256k`) via `9.4 ms` CUDA `sym_norm` cuts scout calls **`-48.2%` (`589 → 305`)**, total gen tokens **`-25.6%`**, and cutoffs `1 → 0` across **ALL `40/40` (`100%`) LongBench v2 `>786k` docs (`31/40 = 77.5%`, `p = 4.91e-12`, Giant Structured Data `5/5 = 100%`, Flat `0/40` impossible!)**.
- **Lab Receipts:** Complete `40/40` `K=8` vs. `K=4` census; Wave 5 Dialogue `PASS` (`p = 0.0078`); Wave 9 monotonic `K=4 → K=2 → K=1` dose-response (`56% → 87.5% → 100%`).
- **Code Anchors:** `kvlink/studio/auto_router.py`, `day_gpu1_k8_census40/run_k8_census40.py`, `day_gpu0_dialogue_residual/run_dialogue_residual.py`.
- **10-Min Micro-Lab (`labs/lab03_boundary_bricker_and_hive_sim.py`):** Run the blind structural detector (`json_player`, `json_session`, `exemplar_density`, doc-boundary) on mixed documents + simulate a bounded `16,384`-page streaming hive verifying `0` leaked pages.
- **Potential Gap to Watch:** Explicitly teach *Sensor #4* (scout hit-rate & token-per-hit telemetry) so learners know how to diagnose whether a Hive miss came from the **Scouts** (missed evidence) vs. the **Coordinator** (mis-synthesized found evidence)!

---

### Module 4 (`M04`) — The Two-Tier Memory Law: Active-KV `L3` Distillation, Residual Harvesting & Where Text Stops
- **Prerequisite:** `M03`.
- **Learning Objectives:** Know *when* text distillation (`L3`) beats raw KV, *when* it collapses, how to harvest residual deltas (`Δ_goodies`), and how `L3` breaks tokenizer boundaries across model families.
- **First-Principles Topics:**
  1. **Active-KV Sharp-Wave Ripple (SWR) Distillation (`L3`):** Distilling from *mounted `.kvb` bricks* beats flat-prompt summarization by `+18.8pp` (`11/16` vs. `8/16`), compresses repos `9×–42×`, and at **zero truncation** beats Flat on `27×3` Code (`69.14% > 65.43%`), ties Flat on MDQA (`65.6%`) and SDQA (`53.1%`) at `0%` `.kvb` VRAM!
  2. **The Declarative vs. Non-Parametric Boundary:** Why prose `L3` drops `-21.9pp` on Many-Shot ICL and `-21.9pp` on Structured Tables/KGs — and why our `<0.5 ms` `exemplar_density` classifier (`93.8%` recall / `98.8%` spec) routes LICL directly to full `K=4`.
  3. **Chronological Ledgers & Contrastive Residual Delta-Harvesting (`L3_base + Δ_goodies`):** Structuring `L3` as an append-only event-transition ledger rescues `0%`-VRAM dialogue `+18.75pp` (`15/32 → 21/32`); contrastive residual harvesting (`Scout(raw_kv | L3_base)`) patches frozen `L3` cleanly (`+9.38pp`, `0` holds) and generalizes directly to subagent-close harvesting!
  4. **Zero-Shot Cross-Model / Cross-Tokenizer Transfer (`P3 Scale-Up`):** Frozen `Qwen4` `L3` maps compressed `5.0M` Gemma-4 tokens `41.3×` (`81.4×` max, `3.10×` beyond Gemma-4's `256k` window!) — lifting **`Gemma-4-12B` `+30.2pp`** (`37.2% → 67.4%`, `p=0.0044`, `9/11 = 81.8%` & `7/7` Hard on `code_med_11` at `12.3×` speedup!) and **`Gemma-4-31B` `+16.3pp`** (`p=0.0201`).
- **Lab Receipts (Honest Kills):** `K=2` LICL Exemplar-Vault pruning **KILLED** (`19/32` vs. `K=4` `26/32`); `201k–441k` LSDU `L3+Lex2` **KILLED** (`11/16 = L3`).
- **Code Anchors:** `kvlink/studio/agent_gateway.py` (`ContextLifecycleManager`), `day_box0_p3_scaleup/`, `day_gpu0_exemplar_vault/`.
- **10-Min Micro-Lab (`labs/lab04_residual_delta_harvest.py`):** Construct a lossy `L3_base` vs. chronological ledger vs. `L3_base + Δ_goodies` prompt bundle and verify zero-truncation + `262,144` ceiling checks.
- **Potential Gap to Watch:** Include the **Auto-Compressibility Sensor** idea we spotted (measuring brick token entropy / intrinsic rank to decide `L3` vs. `L2` without format heuristics) as a bridge into Module 5!

---

### Module 5 (`M05`) — Latent Geometry, JEPA (`SIGReg`), Dual-Channel Routing & The `VoE-CoW` Kill-Switch
- **Prerequisite:** `M01`, `M04` + basic representation learning / cosine similarity.
- **Learning Objectives:** Diagnose representation collapse in LLM Keys, train & deploy a pure-NumPy `SIGReg` isotropic router, and understand why AST hashing beats neural surprise for intra-file CoW staleness.
- **First-Principles Topics:**
  1. **Anisotropic Cone Collapse in Pretrained Keys:** Real `Qwen4` Block-4 NoPE `IDX_K` has `cos_collapse = +0.7697` and `erank = 19.3%` — making raw cosine routing miscalibrated across domains.
  2. **JEPA & LeJEPA `SIGReg` (`λ=1.0`, `D=128`):** Forcing isotropic Gaussian geometry on the hypersphere cuts collapse **`54.2×` (`0.77 → 0.014`)**, lifts `erank` `4.12×`, equalizes Code vs. Prose margins to `99%`, and runs in **`0.336 ms`** pure NumPy (`256 bytes/brick` FP16)!
  3. **Dual-Channel Confidence-Gated Routing (`L1 Symbol-IDF + L1.5 SIGReg` + Prose Guard):** Why Code loves `df == 1` Symbol-IDF (`72.84%` paper high, `7/7` distractors blocked) while Prose starves (`81.2%` abstain) — and how Dual-Channel routing cuts non-code abstention `75% → 52%`, beats `L3` by **`+7.81pp` (`p = 0.0213`)** and Sensor #2 in **4/4 domains (`4W/0L`, Ch2 `2W/0L`)** at `13.3%` VRAM!
  4. **Prospective Blind Generalization (`Auto-Router v1 → K=1 Fix → v2`):** Teaching the disciplined iterative loop across two strictly disjoint 32-doc holdouts (`64` unseen docs total; `v2` hitting `-1.56pp` vs. Cold Flat, `p=1.0`, all `5/5` mounted branches `0.0pp` exact Flat tie!).
  5. **The `VoE-CoW` Kill-Switch (Critical Scientific Lesson!):** Exact `0.0%` token-diff length-matched edit pairs proved neural state norms (`δ_gdn / δ_sigreg`) fail (`AUROC 0.22–0.58`) because `local_var_rename` moves hidden states `3.1×` MORE than an `off_by_one` bug! Solution: **deterministic `canonical_ast_hash` (`1.000` AUROC, `<1 ms` CPU)** for intra-file CoW, reserving downstream `suffix_logit_kl` (`9.24×` Sem/Cos) strictly for cross-file breaks.
- **Code Anchors:** `kvlink/studio/hippocampal_index.py`, `kvlink/studio/auto_router.py`, `tests/test_hippocampal_index.py`, `qwen4_sigreg_lam1_d128.npz`.
- **10-Min Micro-Lab (`labs/lab05_sigreg_and_ast_cow.py`):** Load `SIGRegProjector` (pure NumPy), measure `cos_collapse` & `erank` before/after, run `route_dual_channel()` on Code vs. Prose vs. Distractor queries, and run `canonical_ast_hash` on cosmetic vs. 1-char semantic Python bugs.
- **Potential Gap to Watch:** Learners often confuse *SIGReg* (isotropic regularizer from LeJEPA) with *InfoNCE* (contrastive alignment). Show the exact 2-row ablation from Wave 7 (`sigreg_lam1_pure` vs. `sigreg_lam1 + InfoNCE`) explaining why you need **both** alignment AND isotropy!

---

### Module 6 (`M06`) — Cross-Scale & Cross-Modal KV Transport (`CacheBridge X1 → X5`: Euclidean vs. Fisher Geometry)
- **Prerequisite:** `M02`, `M05` + LoRA & PyTorch autograd.
- **Learning Objectives:** Transfer KV caches between *different-sized* models (`12B-QAT → 31B-QAT`), avoid defensive-gating mirages, and understand why Fisher-KL geometry shatters the verbatim recall ceiling.
- **First-Principles Topics:**
  1. **DeRoPE Alignment & Quant-Matched Linear Bridge (`X1`):** Un-rotating RoPE (`min_cos = 0.999996`), why quant-matched `12B-QAT → 31B-QAT` beats `12B-BF16` on `10/10` Global layers, and `Sink-Safe Attn-Repair` fixing `15.7×` SWA ESS collapse.
  2. **Receiver-Side `Glue LoRA` & The Defensive-Gating Mirage (`X2`):** Why `3.48 MB` `r=4` `q_proj+o_proj` (never `k/v` → exact **`0.000000` Base-KV KL** when `gate = 0.0`!) hits `0.3465` nats (`Top-5 = 97.2%`) — AND why without `shuffled+LoRA` + counterfactual zero-prefix `ΔKL`, defensive attention suppression fakes `~67%` of the gain!
  3. **Long-Context Boundary & The Verbatim Discovery (`X3 → X4`):**
     - `X3`: Frozen MSE Ridge (`R² = 0.34`) carries distributional topic signal out to `16k` (`16/16` vs. `shuf_r8`, `-5.59` nats NLL), yet gets only **`3.1%`** verbatim symbol recall past SWA!
     - `X4`: Unfreezing the 10 Global linear KV projectors (moving `W_K` by **just `6.6%` RMS** under `31B` forward-KL!) vaults verbatim recall **`3.1% → 96.9% / 90.6% / 90.6%`** (`2k/4k/8k`) — **`87.5%–90.6%` even under Zero-SWA-Leakage Needle-Free SWA vs. `0.0%` shuffled**, while cutting `16k` KL `-19.9%` and always-on native drift `4×`!
  4. **Cross-Modal KV Grafting (`X5`, In-Flight Protocol C):** Can `12B`'s audio-prefilled Global KV give text-only `31B` working ears zero-shot?
- **Code Anchors:** `day_box0_x2_glue/x2_glue_lora.py`, `day_box0_x3_long_ctx/x3_long_ctx.py`, `day_box0_x4_e2e_projector/x4_e2e_projector.py`.
- **10-Min Micro-Lab (`labs/lab06_euclidean_vs_fisher_bridge.py`):** Toy 2-model attention simulator in PyTorch where closed-form MSE Ridge gets high `R²` yet fails exact needle retrieval, while 50 steps of forward-KL backprop moves `W_K` `<10%` RMS and snaps needle EM from `5% → 95%`!
- **Potential Gap to Watch:** Highlight the `transformers 5.12.1` `num_kv_shared_layers == 0` SWA bug fix (`layer_types[:-0] == []`) as a real-world systems lesson on verifying cache immutability (`max_abs_diff == 0.0`) before trusting any KV-manipulation benchmark!

---

### Module 7 (`M07`) — Long-Horizon Agentic Memory & Composable Memory Cores (`.kvcore`)
- **Prerequisite:** `M04`, `M05`, `M06`.
- **Learning Objectives:** Architect real long-running coding agents that neither hallucinate stale edits nor drown in token churn; build, fork, compose, and rigorously benchmark adapting `.kvcore` minds.
- **First-Principles Topics:**
  1. **Two-Plane Agent Architecture:** Separating **Mutable World State** (module-aligned `.kvb` bricks + `<0.8 ms` `canonical_ast_hash` CoW skipping `50%` of refreshes + `~760 ms` single-brick refresh) from **Append-Only Causal History** (2-line `L3_events` deltas + `75%`-fill Wrap & Residual `Δ_goodies` + Subagent-Close Harvesting).
  2. **The `2 → 5 → 10` Context-Reset Scaling Curve:** Why 92% auto-compact decays (`85.9% → 80.7% → 77.7%`), why 75% text reflection loses whole-repo synthesis (`62.5% → 37.5%` at `3.33×` tokens), and why **R3 KVDeck + AST-CoW holds `89.8%` (`+12.1pp` `p=0.0234`, `0/48` stale, `96.9%` detail across 10 resets)**!
  3. **Composable Memory Cores (`.kvcore/`):** The 4-layer SHA-256 content-addressed brain cartridge (`SoulBasis + GrowthPolicy`, `EpisodicHistory`, `WorldMountState`, `ReflexState`), Git-like `fork_core()`, `2×2` `compose_cores()`, and MCP tool integration (`kvlink.studio.mcp_server`, 9 live tools).
  4. **Benchmarking Non-Deterministic Adapting Minds (Protocol A & Protocol B):** Side-by-side `DualCoreSessionRunner`, **Within-Soul Convergence vs. Cross-Soul Divergence (`CSI`)**, Adaptation Slope vs. Stateless `Core_v0`, and **`2×2` Soul-vs-Memory Cross-Swap** causal factorization!
- **Code Anchors:** `kvlink/studio/memory_core.py`, `kvlink/studio/agent_gateway.py`, `kvlink/studio/mcp_server.py`, `kvlink/studio/reflection_engine.py`, `tests/test_memory_core.py`, `tests/test_auto_router_and_gateway.py`.
- **Interactive Notebook (`notebooks/M07_agentic_memory_and_kvcores.ipynb`):** Fork two starter Souls (`strict_systems_engineer` vs. `exploratory_architect`) on a shared mock repo using `DualCoreSessionRunner`, broadcast cosmetic & semantic edits, inspect `diff_cores().convergence_score`, run a `2×2` `compose_cores()` swap, and verify tamper detection (`CoreIntegrityError`).
- **Study Protocol A Live Receipt (`VERDICT=PASS`, Ready for `M07` Fold-In):** `520/520` audited calls (`0` cutoffs, `0` leaked KV pages, `0` duplicate VRAM pages across `11` arms): `strict_s42` **`+18.75pp`** vs. Stateless `Core_v0` (`p=0.031250`), **`+25.78pp`** vs. Shuffled Placebo (`p=0.015625`), `CSI = +0.3477` empirical / `+0.5244` official (`p=0.007812`, `8/8` repos), `2×2` Soul×Memory double dissociation **`Δ_soul(SEI) = +0.606` (`p=0.0000`)**, **Strict Soul × Arch Mem = `96.09%`**, live AST-CoW `16/16` cosmetic skip + `16/16` semantic catch, and `112/112` SHA-256 checkpoints verified (`RESULTS_PROTOCOL_A_KVCORE.md`).
- **Potential Gap to Watch:** Module 7 shows how to connect Claude Code, Codex, agy or Pi with **`kvdeck mcp`**; still missing is a guide to reading `AgentTelemetryLog` (`Seam 3`) so learners immediately dogfood KVDeck in their own daily editor!

---

### Module 8 (`M08`) — Frontier Math & Open Research Capstones
- **Prerequisite:** `M02`, `M05`, `M06`, `M07`.
- **Learning Objectives:** Turn deep mathematical frameworks into disciplined 10-minute falsifiable probes with pre-registered PASS/KILL gates.
- **5 Open Capstone Tracks (Ready for Students, Agents & Contributors):**
  1. **Information Geometry:** *Fisher-Weighted Closed-Form `CacheBridge`* — can 5s Jacobian-weighted Ridge match `Exp X4`'s `90%+` verbatim EM without gradient descent?
  2. **Random Matrix Theory & Free Probability:** *Gavish-Donoho Optimal Singular-Value Shrinkage* on GDN states before Löwdin composition — pushing clean single-state composition from `K=8 → K=16/32`.
  3. **Sheaf Theory (`H¹` Cohomology):** *`Sheaf-CoW` Restriction Mismatch Detector* — flagging cross-file & cross-agent semantic contradictions beyond single-file AST hashes.
  4. **Determinantal Point Processes (DPPs) & Repulsive Attention:** Selecting `K` bricks maximizing $\det(K_S)$ in isotropic `SIGReg` space to attend to *orthogonal, innovative, non-redundant* evidence.
  5. **Action-Conditioned `Edit-JEPA` & `Tree-JEPA`:** Latent edit→test outcome planning in `128`-d `SIGReg` space + hierarchical `256k` super-cluster routing over `4.5M` hives + symplectic / null-space continual updates for `.kvcore` reflexes.
- **10-Min Starter Lab (`notebooks/M08_frontier_math_capstones.ipynb`):** Pure-NumPy side-by-side comparison of greedy top-`k` vs. DPP `det(K_S)` brick selection on clustered embeddings + Gavish-Donoho singular-value shrinkage on `K=16` synthetic GDN states!

---

### Module 9 (`M09`) — Low-Level Brick Engineering: BPE Seam Legality, `KVB3` Integrity, FP8 MRoPE Kernels & Cross-Architecture Geometry
- **Prerequisite:** `M01`, `M02`, `M06`.
- **Learning Objectives:** Eliminate two-sided BPE seam poison, verify 4 KiB-aligned fail-closed `KVB3` bricks, derive `k_descale`-commuting SM120 FP8 MRoPE relocation (Kernels 1–9), and navigate cross-architecture KV traps across `Qwen4`, `Gemma-4`, and `DeepSeek-V4.1-Flash`.
- **First-Principles Topics:**
  1. **Two-Sided BPE Seam Poison (`kvlink/bpe_seam.py`, `docs/BPE_SEAM_AUDIT.md`):** Why naive `[198]*r` (`0.4–1.2%` valid) and `[" "]*r` (`0.0%` valid) trigger `47×` KL spikes and `16.8×` reasoning bloat on `Qwen4` and `sconv W=4` shocks on `Inkling 2 Mini`; why two-sided `encode(decode(u || v || w)) == u || v || w` hits `100.0%` (`22,000/22,000`) across 5 tokenizers.
  2. **4 KiB-Aligned `KVB3` Container (`kvlink/kvb_format.py`):** Superblock `CRC32C` + 5× `BLAKE2b-128` identity tags, `IDX_K`-first zero-seek layout, atomic `tmp → fsync → os.replace` writes, and fail-closed `KvbFormatError` / `KvbIdentityError`.
  3. **SM120 FP8 E4M3FN In-Place MRoPE & Batched Relocation (`kvb2_fp8_mrope_shift.cu` Kernels 1–9):** `k_descale` commutativity ($R(\Delta p)(k_{\text{fp8}} s)/s = R(\Delta p)k_{\text{fp8}}$), dual-warp rotary + `uint4` NoPE zero-requant streaming, and local SWA cyclic ring-buffer stitching (`Kernel 9`).
  4. **Cross-Architecture KV Geometry (`Qwen4` vs. `Gemma-4` vs. `DeepSeek-V4.1-Flash`):** Gemma-4 `D/2`-stride `25%` proportional RoPE (`[0..64) ↔ [256..320)`) + tied `attention_k_eq_v = true`, `VReparo` `K`-vs-`V` drift asymmetry, `peft_v4_nomoe` `Glue DPO` dual to `CacheLink`, and DeepSeek-V4.1-Flash Path 3A raw MLA→GDN **Hard NO-GO** vs. Path 3B `<15 GiB` **Platonic Engram Cartridge** into Qwen4 Layer-2 PLE.
- **Code Anchors:** `kvlink/bpe_seam.py`, `kvlink/kvb_format.py`, `kvlink/arch/gemma4_hybrid.py`, `kvlink/arch/qwen4_gdn_mrope.py`, `helios/src/kvlink/kvb2_fp8_mrope_shift.cu`.
- **Interactive Notebook (`notebooks/M09_lowlevel_kernels_and_arch.ipynb`):** Live `BpeValidPagePadder` 216-case sweep, `KVB3` write/corrupt fail-closed test, FP8 `k_descale` commutativity + Gemma-4 `D/2`-stride vs. NeoX bug demo, and `VReparo` + Engram polysemy gate sweep.

---

### Module 10 (`M10`) — KV-OS v3 Coherency Kernel, Content-Addressed Workspaces & Studio Time-Machine Observability
- **Prerequisite:** `M05`, `M07`.
- **Learning Objectives:** Prevent disk-vs-KV split-brain without `git worktree`, classify code edits via 3-hash behavioral digests, accelerate verification via dynamic test-footprint memoization, route mid-turn hotswaps safely, and inspect live drift & OTel/DAW timelines in Studio.
- **First-Principles Topics:**
  1. **Law #11 & #16 Content-Addressed Workspace Algebra (`kvlink/os_core/workspace_algebra.py`):** Git-plumbing `WS = (base, δ)` via isolated temp `GIT_INDEX_FILE`, ABA-proof `ContentAddressedBrickKey`, Jujutsu-style `/fork` & CRDT `/switch`, and bounded GC roots eliminating `RAM_WARM` leaks (`BUG-24`).
  2. **Law #18 3-Hash Behavioral Digest & Dynamic Test-Footprint Memoizer (`behavioral_digest.py`, `footprint_memoizer.py`):** `D_sig / D_contract / D_body` 4-tier classification + fail-closed non-Python hashing; `sys.monitoring` + `sys.addaudithook` (JSON fixtures!) + transitive module-constant scanning with zero false hits.
  3. **Laws #12–#16 & #18 Coherency Control Plane (`coherency_kernel.py`, `shadow_flywheel_logger.py`):** Wave 1-D Locked 3-Regime Hotswap Matrix (`DEFER_STERILE_COCKPIT` / `SILENT_SWAP` / `CANCEL_RESTART` / `A3_new_notice_sig`), Law #15 declarative notices & safe `t0` manifests, Channel 2 evaporating pheromones (`flag_only=True`, `p_loop` half-life collapse), and A/A noise-floor calibration for `<20 KiB` residual policies.
  4. **Studio Time-Machine & 7-Track OTel/DAW Timeline (`kvlink/studio/time_machine.py`):** Persistent SQLite WAL `TurnFrame` forensics, live `modified_on_disk` unified drift diffs, non-destructive `fork_thread` with harness overrides, `rewind_thread` + `undo_event`, and multi-track OTel spans.
- **Code Anchors:** `kvlink/os_core/workspace_algebra.py`, `kvlink/os_core/behavioral_digest.py`, `kvlink/os_core/footprint_memoizer.py`, `kvlink/os_core/coherency_kernel.py`, `kvlink/os_core/shadow_flywheel_logger.py`, `kvlink/studio/time_machine.py`, `tests/test_kvos3_v3_upgrades.py`, `tests/test_studio_timemachine_mcp_scouts.py`.
- **Interactive Notebook (`notebooks/M10_kvos_coherency_and_timemachine.ipynb`):** Live 3-hash digest sweep, Wave 1-D regime & `p_loop` pheromone decay sweep, real `sys.addaudithook` JSON-fixture memoizer & rollback demo, and A/A noise-floor + `W0` diff + OTel/DAW spans.

---

### Module 11 (`M11`) — Execution-Grounded Coding Loops, False-Spec Seduction & Production Harness Engineering
- **Prerequisite:** `M00`, `M07`, `M10`.
- **Learning Objectives:** Defeat false-spec seduction with zero-leakage pre-patch repo test suites, eliminate edit-envelope parse losses, isolate rare thinking-stream anomalies in C8 waves, and audit serving & agent harnesses against all 14 real sandbagging traps.
- **First-Principles Topics:**
  1. **False-Spec Seduction (`DWS-30` Honest Kill vs. `EXEC-LOOP-16` Recovery):** Why self-authored probes discriminated `23/30` tasks yet *dropped* pass rate (`20/30 → 18/30` raw, breaking `sympy-15599` & `sympy-15875`), while zero-leakage pre-patch repo tests passed both `100%` and repaired `django-15368`/`15382` live.
  2. **Edit-Envelope Fragility & `R4` Deterministic Fallback:** Explicit `<patch>...</patch>` (`15/15 = 100%` parse) vs. bare-path (`31%` parse failures hiding a passing `f2p=1/1, p2p=9/9` repair on `sympy-13031`) + zero-cost `R4` fallback monotonicity.
  3. **C8 Thinking-Stream Resilience (`LESSONS_LEARNED.md`):** Isolating Qwen4 double-`</think>` (`marker_count_2`) to a single held lane while preserving durable raw `.qwen-audit/` capture and delivering `7/8` lanes; lazy per-lane tokenizer instantiation (`~8 GiB` OOM fix on `28 GiB` cgroups); `<|...|>` brick-body sanitization (`mega_06` HTTP `500` fix).
  4. **14 Agentic Harness & Launch Anti-Sandbagging Traps (`config_registry.py`, `coding_tools.py`, `coding_ab.py`):** Recovering `3.96×` decode / `3.08×` E2E speedup (`MTP=7`, `RAM-PLE`, `C8`, `84G`), `format_head_tail()` preserving pytest failure tails, `monitor_entropy=False`, JSON tool schemas, and dual-directory `KVDeck-OS` vs. `Pi` A/B benchmarking.
- **Code Anchors:** `kvlink/studio/config_registry.py`, `kvlink/studio/coding_tools.py`, `kvlink/studio/coding_ab.py`, `kvlink/studio/adapters.py`, `consolidation_20261215/LESSONS_LEARNED.md`, `dws_30/RESULTS.md`, `exec_loop_16/RESULTS.md`.
- **Interactive Notebook (`notebooks/M11_execution_loops_and_harnesses.ipynb`):** False-spec seduction Monte Carlo sweep, `<patch>` vs. bare-path + `R4` fallback stress test, C8 `marker_count_2` isolation & lazy tokenizer RAM budget, and live `kvlink.studio` anti-sandbagging audit!

---

### Module 12 (`M12`) — The Million-Token Virtual-Memory KV OS (`C=64 @ 1M` in `1.31 GiB` VRAM)
- **Prerequisite:** `M01`, `M02`, `M06`, `M09`, `M10`.
- **Learning Objectives:** Virtualize `C=64` concurrent `1M`-token hybrid `30-GDN / 10-QSA` agents from `1,288.75 GiB` BF16 into `1.309 GiB` VRAM (`1,004.3×` actual; `0.4445 GiB` / `2,891.1×` compact) at `0.565 ms/agent` with `[0.0]*63` exact isolation.
- **First-Principles Topics:** Pre-RoPE `E8P-18b` (`q_e8=m/4` FP16 TC exact) + `V-Sink-2` + `s_EM` (`T250/255/259/271/284/290`); `129 KiB` `D2` FPS-16 Landmarks + double-buffered PCIe `V4-TC-Stream` (`T274/277/279`); `512`-tok `Split-LSE Adaptive >= 99.5% Sparse-V` (`T296/298`); `GDN-Monoid-Skip` + `4 KiB` Lazy-Scale CoW + `max(beta)` guard + branchless Triton (`T266/267/281/288/296`); `H4+LogVol` + Centered `CrossCheck [L15,19,23]` + `2×2`-Equiv `H_8 KVBridge` (`T262/264/267/273`); Pre-RoPE Slice-Isolated `Hybrid Adaptive-α_t + E8P-18b` (`T292`).
- **Code Anchors:** `kvlink/kvb_format.py`, `kvlink/prokv_e8p.py`, `kvlink/prokv_e8p_triton.py`, `kvlink/keystone_kvb.py`.

---

### Module 13 (`M13`) — Lockstep Sparse-ROI Multi-Variation Video Batching & 1-Block Crystal Weight Reuse
- **Prerequisite:** `M00`, `M08`, `M09`, `M12`.
- **Learning Objectives:** Eliminate naive `4×` warm serial video generation waste (`119.22 s`) and naive `50`-block KV OOM walls by stepping Base + `K` variations in lockstep one DiT block at a time (`max_live_kv_blocks = 1`), combining Active-Token FFN Packing, isolated asymmetric Sparse-ROI attention `Q_act × [K_bg | K_act_v | K_txt]`, and Design B `Λ16` 1-Block `w_i8` weight reuse.
- **First-Principles Topics:** `H3DiffBranchCache` (`T242–T243`, packed-3D `NestedTensor` & 4D-stereo audio fixes); `T246` Active-Token FFN Packing (`5.10×` FFN / `4.43×` transient VRAM, `0.0` outside drift); `T322/T327` Lockstep 1-Block `(K_bg, V_bg)` Sparse-ROI Streaming (`H3LockstepBlockEngine`, `live_kv_blocks_after = 0`); `T329` Design B `Λ16` 1-Block `w_i8` Reuse (`_LockstepBlockWeightReuseGuard`, `w_i8_reuses = 4,900`); live Penguin Story `864×480 × 73f` warm-vs-warm `R-BENCH-001` shipped ComfyUI proof (`Batch-1 = 29.81 s / 9.94 GiB`, `Batch-2 = 37.59 s [1.59×] / 10.84 GiB`, `Batch-4 = 54.14 s [2.20×] / 11.84 GiB`, `ratio = 0.942`, `outside_roi_ssim = 0.9991–0.9997`, `selectivity = 47.7–57.4×`, `0` frozen frames, `0` audio clips).
- **Code Anchors (`ComfyUI-MAINodes @ ad1392e`):** `h3_lockstep_variation_batch.py`, `h3_diff_branch_alpha.py`, `examples/h3_penguin_story_fast_variations_batch.json`.
- **Interactive Notebook (`notebooks/M13_lockstep_sparse_roi_batching.ipynb`):** 1-block vs. 50-block KV VRAM simulator, Active-Token FFN Packing FLOP & `0.0` outside-ROI test, Sparse-ROI attention equivalence & zero cross-variation bleed probe, and `(K, fork_step, α)` warm-vs-warm scaling sweep reproducing `1.59×` and `2.20×` (one setup, see the correction in M13).

---

## 3. Master Cross-Reference Matrix (Audit View)

| Mod | Primary Law(s) | Core Math Tool | Headline Empirical Proof | Honest Kill / Boundary | Live `KVLink` / `Helios` Code | Runnable Lab |
|---|---|---|---|---|---|---|
| **M00** | L1 | Cluster bootstrap, McNemar, `output_policy`, clean-room firewall | `[:18000]` fix (`+8.64pp`); `8,393+` local audits; fail-closed `seq_len=0` guard; `$0.00` `Igor` Council `12/12` (`0/4` FPR) | `flat_matched_effort` refuted; `Takens-H1` `0.37` kill; `token_refiner` WAY-OOD catch & 22-frame motion vs. single-frame blindness; `ZE` CUDA-fusion gate | `output_policy.py`, `brick_mount_guard.py`, `CONVERGENCE_AND_ATTRIBUTION.md` | `M00.ipynb` |
| **M01** | L3 | RoPE/NoPE, GDN/SWA split, 7-family `KVArchAdapter`, Cold Lattice `E8P` & `NO-RHT` PLE | NoPE cos `0.9923`; `1.92 GiB` `Igor` / `2.79 GiB` `Qwen4` @ `1M`, `100%` S-NIAH `128k`; `NO-RHT` PLE `19.07→5.66 GiB` (`5.06×`, `99.62%` benefit) | Token-injection `<\|...\|>` bug; zero-fill sink law; `NO-RHT` PLE dev/cap tier only (`KL 0.0079`) | `arch/registry.py`, `backends/playground.py`, `brick_mount_guard.py`, `adapters.py` | `M01.ipynb` |
| **M02** | L2, L1 | `K×K` FP64 Gram, MGS, Löwdin `C^{+/2}` | `0.62/1.38 ms` CUDA (`39–83×`); `K=8 +12.5pp` | MRoPE IDF ordering **Causal Null** (`p=0.75`) | `kvb2_fp8_mrope_shift.cu`, `kvlink.rs` | `M02.ipynb` |
| **M03** | L3 | Structural splits, overlap bridges, LRU | `40/40` `>786k` `31/40 (77.5%)`, `-48.2%` scouts | `K=4` breaks compact multi-agent (`3/8 → 16/16`) | `auto_router.py`, `server/runtime/kvlink.rs` | `M03.ipynb` |
| **M04** | L4 | Active-KV SWR, chronological & residual `Δ` | `27×3` L3 `69.1% > Flat`; `Gemma-12B +30.2pp` | `K=2` LICL **KILL**; `201k–441k` LSDU `L3+Lex2` **KILL** | `agent_gateway.py` | `M04.ipynb` |
| **M05** | L2, L5 | `SIGReg` isotropy, Dual-Channel, Python AST | `54.2×` ↓ collapse; `+7.81pp p=0.0213`; `v2 -1.56pp` | Unsupervised `VoE-CoW` **KILL** (`0.22–0.58`) | `hippocampal_index.py`, `auto_router.py` | `M05.ipynb` |
| **M06** | L2, L1, L5 | DeRoPE, Fisher-KL, Stage-1.5 CTC-Manifold, RG zoom, `DUET`, `JELAR`, `PrefixCure R2` | `X4` `96.9%` EM; **`PlatoEar v5 (PrefixCure R2)` (`76.25 MB`, `12/12` `seq_len=0` C2a, `0.0 KL`, `0.0` zoom-gate delta, `8k` OOD pass)**; **Public HF Wave 3 (`deprecated/` archive + root flagships: `20 ms` Detached `SAD`, `SteerSpeech-CH3v5b` `0` clicks, `JELAR v4` `76.04%` PW / `85.42%` pairwise)** | `Option B` QSA-KV `KILL`; joint BGM prosody `KILL`; `4`-organ `seq_len=0` Memory Shock → `PrefixCure R2`; Hard Rule `#8` | `kvlink/chimera/*` (`direct_audio_ws_server.py`, `flare_audio_bridge.py`, `launch_chimera_studio.py`) | `M06.ipynb` |
| **M07** | L4, L5, L1 | CoW + `L3_events`, SHA-256 `.kvcore`, `CSI`, `2×2`, 3-Tier `5M→10M` Ladder | `2→5→10R` (`89.8%`); Protocol A `PASS`; 4-Family D200 `RetconShear` (`64/64`); Compositional 4-Organ `PrefixCure`; clean-room **`Chimera Chat`** batched sidecars & swipe snapshots | `Protocol B v4` pooled `N=48` honest `KILL`; `4`-organ `seq_len=0` shock; AGPL clean-room firewall | `memory_core.py`, `sidecar_pipeline.py`, `state_snapshots.py`, `brick_mount_guard.py`, `server.py` | `M07.ipynb` |
| **M08** | L2, L3, L5 | Fisher-Rao, RMT, Sheaf `H¹`, DPP, `Keystone-KVB`, Pullback $g_c$, Holonomy $F_{\mu\nu} / F_\triangle$, & Epitaxial `E8`/`Λ_16 ∩ E2M1` | `10M` `A12g` `109%` Oracle; `SurgicalRetake` (`77×`/`71×`); **Arc 2 Closed; Epitaxial `E8 ∩ E2M1` SM120 Triton v2 (`21.5 s` / `3.08×–3.32×` > BF16), `16D` $\Lambda_{16} \cap \text{E2M1}$ (`+0.34–0.53 dB`, `<= 61 KB` SMEM DP), & `token_refiner` WAY-OOD Cure (`0.249→0.736` DINO / `0.887` CLIP > `NVFP4`, `Alpha v0.2`)** | GD `KILL`; ungated DPP `KILL`; `E4M3/16` micro-scale `KILL` (`-1.56 dB`); 3-scene `token_refiner` OOD catch & honest 22-frame motion coherence catch | `keystone_kvb.py`, `voe_controller.py`, `ComfyUI-MAINodes` v4 (`aeb0df4`) + local `33f1307` | `M08.ipynb` |
| **M09** | L3, L2, L4 | Two-sided BPE, `KVB3`, FP8 MRoPE, 7-family `KVArchAdapter`, Cold Lattice `RHT+E8P`, `NO-RHT` PLE, Epitaxial `E8`/`Λ_16 ∩ E2M1` SM120 Triton v2 & Lossless `ZE` | `22,000/22,000` BPE; `4.17M–5.16M` Pure-NoPE; `flare-h7-chimera-audio`; **Arc 1 Closed (`1,118–1,138.5 GB/s`, `6.81×`/`6.58×`, `100%` S-NIAH); `NO-RHT` PLE `19.07→5.66 GiB`; Epitaxial SM120 Triton v2 (`21.5 s` / `92.1×` cal, `3.08×–3.32×` > BF16 `W4A4 NVFP4` TCs); `Λ_16` `+0.34–0.53 dB`; WAY-OOD Cure (`Alpha v0.2`); lossless `ZE β=0.25`** | DeepSeek Path 3A **NO-GO**; `Option B` `KILL`; `E4M3/16` micro-scale `KILL`; `NO-RHT` PLE dev/cap tier; `ZE` CUDA-fusion gate; honest 22-frame motion catch | `bpe_seam.py`, `kvb_format.py`, `arch/mistral5_nope_gdp.py`, `brick_mount_guard.py`, `hyperflare-inference` | `M09.ipynb` |
| **M10** | L5, L3, L1 | `WS=(base,δ)`, 3-hash AST, `addaudithook`, `MCPToolExpertRegistry`, AAIF `seam_packs`, `20 ms` WS, Portable Headless REST/SSE/WS | `pi-kvdeck` `14.85 ms` TTFT; **`origin/main` public ship (`b8c4dfd`: Zero-Dep `pip install -e .`, Two-Door onboarding, fail-closed `.kvcore/` visibility, portable backend contracts & Codex multi-UX blueprint)**; `pi`-Killer `v0.8` (`97.88%` MCP, `~45 ms` `KVDeckTUI`); `Chimera Chat` & `20 ms` WS | `flag_only=True`; Hard Rule `#8`; fail-closed `brick_mount_guard.py` (`seq_len=0`) & `state_snapshots.py` visibility; `kvdeck pack doctor` firewall | `os_core/{backend_discovery,boot_canary,mcp_experts,tui,mcp_codemode_sandbox,seam_packs,tool_repair,session_filters}.py`, `chimera/*`, `studio/*` | `M10.ipynb` |
| **M11** | L1, L5, L3 | Pre-patch test oracle, `<patch>` + `R4`, `CrossCheck`, Zero-$H_1$ Gate + `Igor` 4-Role Steering Council & `30`-Sec Pre-Merge Gate | `3.96×` decode; `15/15` `<patch>`; `CrossCheck`; **`< 5 ms` zero-$H_1$ gate (`1.0000` AUROC) → `Igor` `2.41 s` rescue cascade, `16/16` blind red-teamer, `$0.00` `Igor` 4-Role Council (`12/12`, `0/4` FPR, `7–0` blind shutout) & anti-hagiography QA (`84.6%` ROI)** | `DWS-30` false-spec seduction; **honest `Takens-H1` `KILL` (`0.37` AUROC)**; `11.5%` friction denominator & `30`-sec pre-merge diff gate | `config_registry.py`, `crosscheck.py`, `think_loop_guard.py`, `red_teamer.py`, `tool_repair.py`, `coding_ab.py` | `M11.ipynb` |

| **M12** | L1, L2, L3 | `E8P-18b` (`m/4` FP16 TC), `D2` FPS-16, `512`-tok `Split-LSE`, `GDN-Monoid` + `4 KiB` Lazy-Scale CoW, Centered `CrossCheck`, `2×2`-Equiv `H_8 KVBridge` | **`C=64 @ 1M` in `1.309 GiB` (`1,004×`) @ `0.565 ms/ag`**, `[0.0]*63` isolation, `100%` Qwen4 `1M` recall (`40.7 µs`), `72.6%` 0-B GDN heads, `+4.6–9.0 dB` H3 `Adaptive-α_t` | `EmbedKV` `KILL`; inner-loop `64`-tok `tile_lse` & Fixed `8k` Diffuse `KILL`; BF16 RTN / Naive Chunk-Skip GDN stall; raw `relu(-cos_h)` `0.50` AUROC; Post-RoPE & unisolated `TempoKV` | `kvb_format.py`, `prokv_e8p.py`, `prokv_e8p_triton.py`, `keystone_kvb.py` | Beat 2 CPU Exercises |
| **M13** | L1, L3, L5 | `1`-Block `(K_bg, V_bg)` Lockstep, Active-Token FFN Packing, Isolated `Q_act × [K_bg \| K_act_v \| K_txt]`, Design B `Λ16` `w_i8` Reuse | **4 simultaneous `864×480 × 73f` AV clips in `54.14 s` vs `119.22 s` (`2.20×` (one setup, see the correction in M13) warm-vs-warm `R-BENCH-001`) inside `11.84 GiB` VRAM** (`Batch-2 = 1.59× / 10.84 GiB`), `4,900` `w_i8` reuses, `SSIM 0.9991–0.9997`, `selectivity 47.7–57.4×` | Naive `50`-block KV OOM; `torch.where` FFN 100% FLOP waste; packed-3D `NestedTensor` & 4D stereo `(B,32,2,T_a)` traps; cold-start vs warm-start baseline trap | `ComfyUI-MAINodes`: `h3_lockstep_variation_batch.py`, `h3_diff_branch_alpha.py`, `examples/h3_penguin_story_fast_variations_batch.json` | `M13.ipynb` |
---

## 4. Gap Audit Resolution & Landed Course Verification Ledger (`2026-12-16 19:42 EST`)

All **6 initial super-structure gaps** were resolved before/during authoring, and the curriculum has been expanded from `M00–M08` to the complete **12-module (`M00–M11`)** suite covering the entire KVLink / Helios / KV-OS v3 codebase:

1. **Gap 1 — Math Primer (`RESOLVED`):** Landed [`APPENDIX_MATH_PRIMER.md`](APPENDIX_MATH_PRIMER.md) covering Gram matrices, Löwdin `G^{-1/2}`, `erank`, Fisher-KL vs. MSE, and exact McNemar / cluster-bootstrap CIs.
2. **Gap 2 — Hardware & Serving Primer (`RESOLVED`):** Landed [`APPENDIX_SYSTEMS_AND_HARDWARE.md`](APPENDIX_SYSTEMS_AND_HARDWARE.md) covering KV page math (`696,320 B/page`), `16,384`-page streaming hives, `RAM-PLE` vs. `Disk-PLE`, `MTP=7`, and zero-leak eviction.
3. **Gap 3 — `M04 → M05` Auto-Compressibility Bridge (`RESOLVED`):** Wired into `M04`/`M05` and promoted to **Phase 5.5d** (format-agnostic `SIGReg` intrinsic-rank compressibility sensor).
4. **Gap 4 — Research-to-Production Fold-Ins (`RESOLVED FOR v0.5.4 / ALPHA PROOFING ACTIVE`):**
   - **Study Protocol A (`.kvcore`) `VERDICT=PASS`, Protocol B / B v2, Triple-Crown `RetconShear` *(B10)* Depth-200, & 3-Tier `5M` Coding Fallback Ladder:** Folded directly into [`M07`](modules/M07_agentic_memory_and_kvcores.md), [`M08`](modules/M08_frontier_math_capstones.md), [`M10`](modules/M10_kvos_coherency_and_timemachine.md), and [`M11`](modules/M11_execution_loops_and_harnesses.md) (with Tier-2 `A12e` Traceback-Hop Self-Repair explicitly marked as active alpha proofing).
   - **`Exp X5` / `X5-v2`, `CH3-v2` `441 KB` QSA Self-Gate, `p302` Cure, & `kvlink/chimera/` (`chimerad` + Studio `chimera_voice`):** Folded directly into [`M06`](modules/M06_cross_scale_kv_transport.md) and cross-linked from [`M10`](modules/M10_kvos_coherency_and_timemachine.md).
   - **`ComfyUI-MAINodes` 3-Lane Storyboard Bus (`T0/T1/T2`), `KVDeckSceneBank`, `Top-8` `1.29×` Selective DiT Dual-Keystone, & `ContextNoise × KeystoneAttention` (`mask < 0.5`) Interaction:** Folded directly into [`M08`](modules/M08_frontier_math_capstones.md) Track 9.
5. **Gap 5 — Automated Notebook Harness (`RESOLVED & VERIFIED`):** Landed shared [`notebooks/_common.py`](notebooks/_common.py) (`SCALE ∈ {"cpu_fast", "cpu_deep", "cuda_chonk"}`) + [`tests/test_course_notebooks.py`](../../tests/test_course_notebooks.py). Verified across **all 12 notebooks (`M00–M11`)**: **`4/4 OK` in `4.025s`** (`nbformat v4`, syntax, 1:1 module-lesson pairing, isolated `cpu_fast` execution `<10s` per notebook, `"torch" not in sys.modules`).
6. **Gap 6 — 3-Beat Rhythm & Mini-16-Mode Self-Checks (`RESOLVED`):** Every module `M00–M11` ends with Go Deeper rabbit holes + 3-question Counterfactual / Adversarial / Inversion checks.

---

## 5. Landed Modules & Notebooks Inventory (`M00–M12` Complete)

| Track | Landed Modules (`docs/course/modules/`) | Landed Interactive Notebooks (`docs/course/notebooks/`) | Verification Status |
|---|---|---|---|
| **Foundations & Primers** | `APPENDIX_MATH_PRIMER.md`, `APPENDIX_SYSTEMS_AND_HARDWARE.md`, `M00_measurement_hygiene.md`, `M01_hybrid_memory.md` | `_common.py`, `M00_measurement_hygiene.ipynb`, `M01_hybrid_memory.ipynb` | Verified (`cpu_fast`, `0` torch) |
| **Composition & Hives** | `M02_kvb_composition_geometry.md`, `M03_boundaries_and_hives.md` | `M02_kvb_composition_geometry.ipynb`, `M03_boundaries_and_hives.ipynb` | Verified (`cpu_fast`, `0` torch) |
| **Two-Tier & Latent Geometry** | `M04_two_tier_swr_memory.md`, `M05_jepa_sigreg_and_cow.md` | `M04_two_tier_swr_memory.ipynb`, `M05_jepa_sigreg_and_cow.ipynb` | Verified (`cpu_fast`, `0` torch) |
| **Cross-Scale & `.kvcore` Minds** | `M06_cross_scale_kv_transport.md`, `M07_agentic_memory_and_kvcores.md`, `cores/*` (2 SHA-256 starter bundles) | `M06_cross_scale_kv_transport.ipynb`, `M07_agentic_memory_and_kvcores.ipynb` | Verified (`Protocol A PASS` ready for `M07` fold-in) |
| **Frontier Math Capstones** | `M08_frontier_math_capstones.md` | `M08_frontier_math_capstones.ipynb` | Verified (`cpu_fast`, `0` torch) |
| **Repo-Discovery Expansion (`M09–M11`, Landed `2026-12-16`)** | `M09_lowlevel_kernels_and_arch.md`, `M10_kvos_coherency_and_timemachine.md`, `M11_execution_loops_and_harnesses.md` | `M09_lowlevel_kernels_and_arch.ipynb`, `M10_kvos_coherency_and_timemachine.ipynb`, `M11_execution_loops_and_harnesses.ipynb` | Verified via `tests/test_course_notebooks.py` (**`4/4 OK` in `4.025s`**, all `12/12` notebooks green) |
| **Million-Token Virtual-Memory OS Capstone (`M12`, `v0.5.15`)** | `M12_million_token_virtual_memory_os.md` | Beat 2 Zero-GPU CPU Verification Exercises | Staged & verified (`T249–T301`, `0` broken links, `0` private paths) |
