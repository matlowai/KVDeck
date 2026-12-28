# Module 3 (`M03`) — Breaking the 1M-Token Wall: Boundaries, Promoter Headers & Streaming Hives

> **Navigation:** [← M02: Composition Geometry](M02_kvb_composition_geometry.md) · [Course Index](../README.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md) · [Interactive Notebook (`M03`)](../notebooks/M03_boundaries_and_hives.ipynb) · [M04: Two-Tier SWR Memory →](M04_two_tier_swr_memory.md)  
> **Prerequisites:** `M01` (KV pages) and `M02` (`decay_blend` vs. `K=8` CUDA `jepa_gdn_ortho_sym_norm`).  
> **Unifying Laws in Action:** **L3 · Boundaries & Local-to-Global Gluing** & **L1 · Honest Measurement**.

---

## Beat 1 · Core Text: Intuition, Code, Exact Math & Lab Receipts

### 1. Why Arbitrary `1/4` Token Splits Break Real Workloads

In `M02` we mastered *how* to compose $K$ bricks once they exist. Now we confront the harder upstream question: **where should you cut a document into bricks—and when should you refuse to cut it at all?**

When a brick is prefilled independently, tokens in Brick $k$ cannot attend to tokens in Brick $k-1$ during extraction (their cross-brick attention only wakes up at *query* time). If you slice a corpus blindly at arbitrary `1/4` token boundaries (`L/4, 2L/4, 3L/4`), you sever local causal dependencies right through the middle of sentences, dialogue exchanges, JSON objects, and multi-agent state updates—creating **local-to-global gluing obstructions** (Law L3):

| Workload | What Arbitrary `1/4` Cuts Break | Verified Lab Receipt | Structural Fix |
|---|---|---|---|
| **Multi-Document QA (MDQA)** | Slices mid-document, detaching claims from their source header & citations | **`4×` worse 2-seed SD** vs. doc-aligned bricks | **Doc-Boundary Alignment** (`doc_boundary`) |
| **Long Multi-Turn Dialogue** | Cuts mid-exchange between `User:` setup and `Assistant:` resolution | **`-12.5pp`** drop under blind cuts | **Turn-Boundary + `512`-tok Overlap Bridge** (`k4_turn_overlap`, Wave 5 `PASS`, `p = 0.0078`) |
| **Compact Multi-Agent JSON (`<= 96k` tok)** | Splits `player_data` / round transitions across 4 isolated bricks, destroying cross-player causal state | **Wave 8 `HONEST_BOUNDARY_KILL`:** `K=4` collapsed to **`3/8`** with `77k`-tok reasoning loops (`5/8` of all holdout losses!) | **Surgical `K=1` Unsplit (`k1_unsplit_agent`):** Wave 9 jumped `K=4` **`50.0% (16/32)` → `K=1` `84.38% (27/32)`** (`+34.38pp`, `p = 0.0034`, `16/16` Part A, `-99.76%` prefill, MeanGen `38,515 → 2,184`!) |

Wave 9 also confirmed a clean **monotonic dose-response** on multi-agent logs as we removed artificial cuts:
$$K=4 \;(56.2\%) \;\longrightarrow\; K=2 \;(87.5\%) \;\longrightarrow\; K=1 \;(100.0\%\text{ on Part A}).$$
The lesson is physical, not heuristic: **if a tightly coupled state machine fits comfortably in one brick (`<= 96k` tokens), splitting it adds zero memory savings and pure causal damage.**

---

### 2. Structural Bricking Taxonomy, Blind Routing & DNA Promoter Headers

All five structural strategies are implemented in **`100%` domain-label-blind**, `< 1 ms` CPU code inside [`kvlink/studio/auto_router.py`](../../../kvlink/studio/auto_router.py) (`AutoRouterV2.classify_document_blind()`). To guarantee $O(1)$ classification latency even on `4.5M`-token repositories, `classify_exemplar_density()` inspects a bounded 12 KB 3-window sample (`head / middle / tail` via `_sample_windows(text, win=4096)`), while `detect_turn_boundary_units()` locates structural spans (`json_session_boundary` → `json_player_boundary` → `regex_speaker_turn_boundary` → `blank_line_paragraph_boundary` → `newline_boundary`).

```mermaid
flowchart TD
    In["Raw Document + est_tokens<br/>(0 domain labels, <1 ms CPU)"] --> G1{"est_tokens > 786,432?"}
    G1 -- Yes --> B1["Branch 1: k8_superscout_hive<br/>K=8, sym_norm*, cap=16,384 pages"]
    G1 -- No --> G2{"json_player_boundary<br/>AND <= 96,000 tok?"}
    G2 -- Yes --> B2["Branch 2: k1_unsplit_agent<br/>K=1, decay_blend, 0 seams"]
    G2 -- No --> G3{"Dialogue JSON or<br/>>= 8 speaker turns?"}
    G3 -- Yes --> B3["Branch 3: k4_turn_overlap<br/>K=4, decay_blend, 512-tok bridge"]
    G3 -- No --> G4{"exemplar_density >= 12.0?<br/>(93.8% recall / 98.8% spec)"}
    G4 -- Yes --> B4["Branch 4: k4_exemplar<br/>K=4, decay_blend"]
    G4 -- No --> B5["Branch 5: l3_dual_channel<br/>L3 uncapped + Dual-Channel<br/>(+ v2 Prose Guard if code_rate < 1.0)"]
```

\* As it was measured. Without a threshold of your own (`compose_mode_k_threshold`) KVDeck's plan names `decay_blend` here since December 28, 2026; see `M02`.

#### Why `AutoRouterV2` Succeeded on Strictly Unseen Holdouts
Across two strictly disjoint 32-document blind holdouts (`64` unseen documents total), adding the `k1_unsplit_agent` branch and the v2 Prose Guard (`code_rate < 1.0` → stricter Ch1 IDF `rare_hits >= 3, margin >= 1.50`) lifted prospective blind accuracy to **`-1.56pp` vs. Cold Flat (`p = 1.0`)**, with **all `5/5` mounted branches tying Cold Flat at exact `0.0pp` delta and `-93.4%` prefill**!

#### `64`-Token DNA Promoter Headers (`[Brick i/K | Module/Turns | Scope]`)
When a corpus *must* be bricked (`K=4` or `K=8`), each brick still faces a subtle orientation problem: isolated inside its own prefill pass, the model does not know whether it is reading Shard `3/142` (`src/kvlink/router.py`) or Shard `118/142` (`tests/test_router.py`). Prepending a compact **`64`-token DNA Promoter Header**—analogous to a biological promoter upstream of a gene—anchors attention sinks and gives every brick global coordinates (`Brick i/K`, file/module/turn span, corpus title) for `< 0.2%` token overhead (`64 / 32,768`).

---

### 3. Streaming Evict-and-Scan Hives: Virtualizing `4.52M` Tokens Inside `16,384` Pages

Single-shot mounting works up to the GPU's resident KV page budget. On `Qwen4-35B-A3B` (`64` tokens/page), our hard serving ceiling is **`DEFAULT_SUPER_SCOUT_PEAK_PAGES_CAP = 16,384` resident KV pages**:

$$\text{Max Resident Tokens} = 16,384\text{ pages} \times 64\text{ tok/page} = 1,048,576\text{ tokens } (1\text{ MiTok}).$$

A `4.52M`-token repository (`~70,625` KV pages) is **`4.31×` larger than the entire VRAM KV arena**—making Flat single-context inference physically impossible (`0/40` on LongBench v2 `>786k`). How do we scan it cleanly with zero OOMs and zero KV leaks?

**The Streaming Evict-and-Scan Hive Architecture:**
1. **Partition into `32k`-tok bricks** (`500` pages/brick) with DNA Promoter Headers.
2. **Group into Bounded Waves** whose resident bricks fit strictly inside `<= 16,384` KV pages (e.g., up to `32` bricks = `16,000` pages per wave).
3. **Parallel `C8` Scout Scans:** Each Scout mounts `K` bricks (`K=4` → `128k` tok window; **`K=8` Super-Scout** → `256k` tok window!) and emits structured evidence plus a `RELEVANT: yes | partial | no` tag.
4. **Hard Wave Eviction Barrier:** Between waves, call `/v1/kv/evict` on every brick in the wave and **assert `kvlink_brick_pages == 0`** before extracting the next wave. Peak resident pages stay bounded at `<= 16,384` regardless of whether the corpus is `1M`, `4.52M`, or `50M` tokens!
5. **Coordinator Synthesis:** Drop `RELEVANT: no` clusters, apply Adaptive Hierarchical Coordinator Compression if the assembled evidence exceeds `60k` tokens, and synthesize the final answer.

```mermaid
flowchart LR
    Repo["4.52M-tok Repo<br/>(~142 bricks, 71k pages)"] --> W["Wave Extractor<br/>(<= 16,384 resident pages)"]
    W --> S["Parallel C8 K=8 Super-Scouts<br/>(256k window, 9.39 ms CUDA sym_norm)"]
    S --> Ev["Strict /v1/kv/evict<br/>Assert kvlink_brick_pages == 0"]
    Ev -. "Next Wave" .-> W
    S --> S4["Sensor #4 Telemetry & Filter<br/>(drop RELEVANT: no; compress >60k)"]
    S4 --> Coord["Coordinator Synthesis<br/>(Final Answer)"]
```

#### Upgrading `K=4` Scouts → `K=8 sym_norm` Super-Scouts (Exhaustive `40/40` Census!)

Before `M02`'s `1.38 ms` SM120 CUDA Löwdin kernel existed, Hive Scouts were capped at `K=4` (`128k` tokens) because `K=8` `decay_blend` erased Brick 1 (`0.65^7 = 4.9%`). Unlocking `K=8 jepa_gdn_ortho_sym_norm` doubled every Scout's field of view (`128k → 256k` tokens at **`9.385 ms`** live HTTP mount, warm `1.426 ms`, `n = 233`)—and we ran the **100% exhaustive census of ALL `40/40` LongBench v2 documents `> 786k` tokens (`815k–4.52M` tok)** (`day_gpu1_k8_census40/run_k8_census40.py`):

| Metric (`40/40` Exhaustive `>786k` Census) | Flat Single-Context | `K=4` Hive (`128k` Scouts) | **`K=8 sym_norm` Super-Scout Hive (`256k`)** | Delta (`K=8` vs. `K=4`) |
|---|---|---|---|---|
| **Accuracy (`N = 40`)** | `0/40` (OOM / Impossible) | `31/40` (`77.5%`) | **`31/40` (`77.5%`, `p = 4.91e-12`)** | Exact parity (`+3/-3`) |
| **Giant Structured Data (LSDU)** | `0/5` | — | **`5/5` (`100.0%`)** | Full coverage |
| **Total Scout Calls** | — | `589` | **`305`** | **`-48.2%` calls** |
| **Total Generated Tokens** | — | `1,060,173` | **`788,413`** | **`-25.6%` compute** |
| **Output Ceiling Cutoffs** | — | `1` | **`0`** | Clean termination |
| **Peak Resident Pages / Leaks** | OOM | `<= 16,384` / `0` | **`<= 16,384` / `0`** | Hard VRAM invariant |

#### Wave 8 Multi-Seed Scaling, Adaptive-`K` GDN Entanglement Guard & Cognitive Friction
- **2-Seed Exhaustive `40/40 × 2 = 80`-Trial Census (`Table 26`):** Across both seeds on all `40` `>786k` documents (`Flat = 0/80`), **`K=8 jepa_gdn_ortho_sym_norm`** scored **`60/80` (`75.00% ± 3.54%`, cluster perm `p = 5e-6`)** vs. `K=4 decay_blend` **`56/80` (`70.00% ± 10.61%`)** — cutting cross-seed variance **`3×`**, scout calls **`-48.2%` (`1,178 → 610`)**, and total generated tokens **`-23.7%`** (`9.25 ms` cold SM120 CUDA mount, `0` cutoffs, `0` leaks). Extreme **`K = 16`** (`524k`-tok views, `24.74 ms` cold / `1.35 ms` warm) works as a call-compression mode on giant repos (`11/16 = 68.8%`, `-73.2%` scout calls) **but over-fragments short `26k–169k` repos** (`18/32` vs. `19/32`), locking `K=8` as the Hive Pareto optimum.
- **Adaptive-`K` GDN Entanglement Guard (`kvlink/studio/hippocampal_index.py::recommend_hive_scout_width`):** Wave 8 uncovered one crisp failure mode: on `nchive_15_mdqa` (heterogeneous unrelated documents concatenated into one stream), `K=8` regressed `2/2 → 0/2` due to cross-document GDN entanglement. `recommend_hive_scout_width()` guards against this automatically: it keeps **`K=8 sym_norm`** on coherent corpora (Code, Structured Data, LICL) and steps down to **`K=4 decay_blend` (doc-aligned)** whenever inter-brick cosine coherence drops below **`0.22`**.
- **Cognitive Friction Feedback Loop:** When scout or agent waves exhibit rising `tokens_per_correct_or_passed_step` (`compute_cognitive_friction()` in [M10 §5.B](M10_kvos_coherency_and_timemachine.md)), `LCARSWatchdog` emits `"step_down_k"` or `"trigger_dpp_gated"` directly into the router before reasoning spirals burn budget.

---

### 4. Sensor #4 Diagnostics: Attributing Hive Misses (Scout vs. Coordinator)

When a 12-scout Hive gets a question wrong, **never guess why.** Our production Hive runner (`day_gpu0_dom6_noncode_hive/run_dom6_noncode_hive.py`) logs **Sensor #4** per task before calling the Coordinator:

```python
sensor4 = {
    "total_scouts": len(sc_list),
    "relevant_yes": rel_counts["yes"],
    "relevant_partial": rel_counts["partial"],
    "relevant_no": rel_counts["no"],
    "relevant_count": rel_hits,                                 # yes + partial
    "relevant_rate": rel_hits / max(1, len(sc_list)),
    "scout_gen_tokens": sc_gen,
    "tokens_per_relevant_hit": sc_gen / max(1, rel_hits),
}
```

Use this 3-row diagnostic table to localize *where* a Hive broke:

| Sensor #4 Signature | Root Cause | Concrete Engineering Fix |
|---|---|---|
| **`relevant_count == 0`** (or gold-bearing cluster tagged `RELEVANT: no`) | **Scout Miss (Recall Failure):** Evidence never reached the Coordinator | Check if a bad boundary cut split the fact; widen Scouts `K=4 → K=8 sym_norm`; add Promoter Headers or `512`-tok overlap |
| **`relevant_count >= 1`** (gold evidence is present in `kept_blocks`), yet wrong answer | **Coordinator Miss (Synthesis Failure):** Evidence surfaced, but Coordinator got drowned or mis-aggregated | Omit `RELEVANT: no` clusters; trigger Adaptive Hierarchical Coordinator Compression when `raw_tok > 60k`; inspect conflicting scout claims |
| **High `relevant_rate` (`> 0.7`) & high `tokens_per_relevant_hit`** | **Noise-Flood / Over-Triggering:** Scouts are crying wolf on generic phrasing | Tighten Scout relevance prompt rubric; add domain-aware negative examples (`RELEVANT: no` unless exact claim/entity present) |

> **SM120 Long-Context & Branching Silicon Laws (`Tables 219ao–219ax` & `Table 232 / 232b / 242a-v2`):** Real-silicon SM120 falsifier sweeps locked five complementary long-context primitives alongside Streaming Hives: (1) **`Table 232 / 232b / 242a-v2` Real SM120 `@triton.jit` `PRO-KV` + `E8P-18b A3_folded` (`KVLink @ 2de837d`)** uses `48`-bit Pure-FP32 Dekker FMA (dodging 5090 `1:64` FP64 stall) to hit **`4.20×` on Igor zero-trig NoPE (`103–127 µs`)** and **`3.49×` on Qwen4 `25%`-Partial-RoPE** (`2.23×–2.55×` @ `262k`, `R_ws = 1.008–1.018`), cuts key MSE **`12.0×`** (`+7.16 dB` SQNR across 28 layers) and softmax error **`2.16×`**, and lifts worst-case `128k` needle by **`+0.0921`**; (2) **`AscMLA + ConvRot H_512` (`3.15×` L2 knee @ `262k`) + `PRO-KV`** cuts sparse-outlier error **`-57.6%`** at `1.024×` latency; (3) **`TreeWY` (`PROMOTE`)** guarantees **`0.0` GDN branch leak** at **`131.3×` state cut** for tree-structured scout rollouts; (4) **`Long-Context Drafting W=2048`** fits SM120 L2 for **`83.6×` @ `400k`**; and (5) **`Sparse-Prefix-Caching`**, **`Windowed-MTP`**, and **`AngelSpec-EDR`** all cleared SM120 reality gates (confirming SM120 `cc=12.0` has NO `sm_100` `tcgen05` TMEM, gated via CUDA-graph `R_ws` metrology — see [M09 §4.6](M09_lowlevel_kernels_and_arch.md)).

---

## Beat 2 · Hands-On Interactive Permutation Notebook

Open and run **[`notebooks/M03_boundaries_and_hives.ipynb`](../notebooks/M03_boundaries_and_hives.ipynb)** (`< 5s` on CPU in default `SCALE="cpu_fast"`, zero GPU & zero `torch`; supports `SCALE="cpu_deep"` and `SCALE="cuda_chonk"`). You will execute 3 guided permutation experiments:

1. **Arbitrary `1/4` Cuts vs. Structural Boundary Splits:** Permute `arbitrary_quarter`, `doc_boundary`, `turn_boundary + 512 overlap`, and `k1_unsplit` across synthetic Multi-Doc, Multi-Turn Dialogue, and 4-Player Multi-Agent JSON logs—measuring exact cross-boundary fact breakage rates.
2. **Live `AutoRouterV2.classify_document_blind()` Sweep:** Run the *real* production classifier from `kvlink.studio.auto_router` across all 5 blind document archetypes while permuting `est_tokens ∈ {40k, 120k, 850k}` to observe live branch transitions (`k1_unsplit_agent` → `k4_turn_overlap` → `k8_superscout_hive`) and v2 Prose Guard activation.
3. **Bounded `16,384`-Page Streaming Hive Simulator + Sensor #4 Diagnosis:** Simulate a `4.52M`-token repository (`71,000` KV pages) across scout widths `K ∈ {2, 4, 8}` — verifying **`>= 48%` scout-call reduction** at `K=8`, **`peak_pages <= 16,384`**, **`0` leaked pages**, and automated **Scout Miss vs. Coordinator Miss** classification via Sensor #4.

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Connections & Research Threads

1. **`Tree-JEPA` Hierarchical Routing Over `4.5M+` Hives (`M05` & `M08` Preview):**  
   Even with `K=8` Super-Scouts cutting calls by `-48.2%`, a Streaming Hive still scans every wave linearly ($O(N)$ in corpus size). By projecting each `256k` Super-Scout cluster's Block-4 NoPE `IDX_K` centroids through an isotropic `SIGReg` projector (`M05`), a hierarchical tree index (`Tree-JEPA`) can route queries to the top-$m$ super-clusters in $O(\log N)$—skipping 80%+ of cold waves on `10M+`-token archives!
2. **Sheaf $H^1$ Cohomology as Formal Boundary Obstruction (`M08` Preview):**  
   Why did `512`-tok overlap bridges fix multi-turn dialogue (`p = 0.0078`) while failing on compact 4-player JSON logs (`K=4` `50%` → `K=1` `84.4%`)? In sheaf-theoretic terms, dialogue has *1D Markov-like local overlaps* whose gluing cocycle vanishes once adjacent turns overlap, whereas multi-agent JSON logs have *long-range global cycles* across players—a non-trivial first cohomology obstruction $H^1 \neq 0$ that only disappears when the covering is trivial (`K=1`).
3. **Dynamic Overlap Sizing:**  
   `DEFAULT_TURN_OVERLAP_TOKENS = 512` is a strong empirical constant, but codebases with 1,500-token functions or legal contracts with 200-token clauses have very different attention decay lengths. Computing local mutual information or symbol cross-reference span at candidate cut points allows adaptive overlap widths (`0` at clean module boundaries, `512–1024` across dense stateful turns).

### Mini-16-Mode Self-Check

1. **Counterfactual:** Suppose your GPU has only `24 GiB` VRAM and can hold a maximum of `4,096` resident KV pages (`262k` tokens total) instead of `16,384`. Can you still run a `K=8` (`256k`-tok) Super-Scout Streaming Hive on a `4.52M`-token repo, and what happens to `C8` wave concurrency vs. single-scout streaming?
2. **Adversarial / Broken Near-Match:** A `70k`-token multi-agent log uses the JSON key `"agent_turns": [...]` instead of `"player_data": [...]` and formats each turn as a compact JSON object without `"User:"` prefixes. Trace [`kvlink/studio/auto_router.py`](../../../kvlink/studio/auto_router.py) line by line: which branch of `AutoRouterV2` does it hit, and how would you generalize structural detection without overfitting to key names?
3. **Inversion (How Could This Fake Success?):** In a Streaming Hive benchmark on `4.5M`-token codebases, `K=8` beats `K=4` by `+8pp` and uses `-48%` fewer scout calls—*but* Sensor #4 reveals that `K=4`'s Coordinator prompt averaged `95k` raw tokens (uncapped, with all `RELEVANT: no` clusters included!) while `K=8`'s averaged `46k`. Did `K=8` win because wider scouts read better, or because `K=4` drowned its Coordinator? How do you isolate the two?
