# The KVDeck Engineering Journey: From Broken Concatenation to a Relational Attention Database

> **This is the early December 2026 record.** We leave it as it was written. The later story, in which Law #10 falls and we learn why our tests had missed it, is in [Our journey so far](journey/README.md). The state of each law is in [Engine laws: what still stands](ENGINE_LAWS_STATUS.md).
>
> **Archival Lab Chronicle (`2026-12-06`):** This document preserves the chronological discovery narrative of the original **9 Empirical Engine Laws** and early `Qwen4-35B-A3B` ablations. For **Law #10 (`Immutable T0 Anchor == Extraction Primer`)**, `KVB3` `22.75 GB/s` cold storage, `0.947 ms` `sm_120a` CUDA K-shift (`f16` KV), multi-architecture validation (`Qwen3.8-27B`, `Inkling 2 Mini`, `Olmicro 2.7B`, `Llama-3`, `Gemma 4`), and `KV-OS v2`, see [`README.md`](../README.md), [`ROADMAP.md`](../ROADMAP.md), and [`docs/SCOREBOARD.md`](SCOREBOARD.md).
>
> **Purpose:** Chronological, evidence-bound research narrative of how **KVDeck** (Split-Plane Workspace Engine + L1 Checkpointed Resident Patch + Warm-Canonical `.kvb` KVBricks) was discovered, debugged, stress-tested, and proven on `Qwen4-35B-A3B` (`40` layers: `30` Gated DeltaNet + `10` QSA `kpool=4` Sparse Attention, `2× RTX PRO 6000 Blackwell 96 GiB`) — preserving every dead end, Ugly-Twin failure autopsy, and mechanistic law for future arXiv papers and technical writeups.

---

## 1. The Starting Premise: Breaking the Append-Only Turn Tape

Traditional LLM coding agents treat context as a monolithic, append-only transcript (`[turn 1, old file v1, turn 2, diff, turn 3, full file v2...]`). Every edit invalidates the KV prefix from the edited file onward, forcing `O(N)` full re-prefill, bloating VRAM with dead file versions, and poisoning attention with stale values.

**KVDeck's core hypothesis:** Treat LLM working memory as a **Relational Attention Database** separated into two independent planes:
1. **Compiled Code & Reference Plane (`T1/T2`):** Either **L1 Checkpointed Resident Memory** (in-place DeltaNet-checkpointed file slots with contiguous `\n` slack) or **Warm-Canonical `.kvb` KVBricks** (compiled independently in `O(brick)` against a shared `>= 512t` primer, relocated via GPU RoPE, and assembled in `< 5 ms`).
2. **Ephemeral Reasoning & Join-Table Plane (`S2/S3`):** A thin, causally-fresh tail containing active conversation state, `[STALE]` conflict flags, `[RULED_OUT_DEAD_ENDS]`, and a compact **AST-Symbol + Cross-File Import Back Join-Table Binder** that fuses cross-file relationships into the model's recurrent state right before `<think>` begins.

---

## 2. The Nine Empirical KVDeck Engine Laws (Earned the Hard Way)

Every single law below emerged from a real failure mode we caught by insisting on **default-ON full raw `<think>` trace capture**, **hard `>= 65,536` (`64k`) output ceilings** (no truncated `2k–16k` benchmarks hiding reasoning loops!), **official `Qwen4-35B-A3B` Thinking Mode sampling** (`temp=1.0, top_p=0.95, top_k=20, pres_pen=0.0`), and **Ugly-Twin verification**.

### Law #1 — Clear the `>= 512`-Token Warm-Manifold Floor (`T0`)
- **Failure observed:** Extracting `.kvb` bricks from `pos = 0` trapped Qwen4's deep QSA Lightning Indexer layers (`L35–L39`) in the cold attention-sink basin (`cos = 0.496, CKA = 0.281`), bloating SWE-bench thinking to `19,040` tokens (`129.1 s`) and 11-brick `Ciphey` to `6,458` tokens.
- **Fix:** Compile every `.kvb` brick against a resident `>= 512t` in-domain primer (Brick 0) and keep Brick 0 live at `pos = 0..plen` (`delta = 0` on Brick 0 & Brick 1, pure positive RoPE shifts on Bricks `2..N`). Never pad a live visible Brick 0 with off-domain neutral prose.

### Law #2 — Whole-File / Cohesive Package Bricks > Sub-File AST Splits
- **Failure observed:** Because `30/40` layers (`75%`) of Qwen4 are Gated DeltaNet (`32` V-heads × `128×128` recurrent `S` + `conv1d k=4`), splitting a single Python file mid-AST severed intra-file `S` across class/method definitions — inflating SWE-bench `MeanGen` `+86%` (`13,297 → 24,720`).
- **Fix:** Keep files whole (and pack small sibling files in the same directory into cohesive `4k–8k`-token package bricks — **Hypothesis H6**). Use AST parsing for the structural maps, Salsa early cutoff, and Back Join-Table, *not* for fragmenting DeltaNet state.

### Law #3 — Back Join-Table Binder + `[STALE]` Flags Are Load-Bearing (**Hypothesis H2**)
- **Failure observed:** Without a Back Binder, `NAIVE_LAST` enters `<think>` with all `30` Gated DeltaNet layers remembering only `File N`. On SWE-bench, omitting the Back Binder added `+3,783` thinking tokens (`+26.2 s`).
- **Breakthrough (`H2` Rich AST+Import Join-Table):** Replacing a bare filename list with a compact `~300–600t` `file → class[methods], def(), CONST | imports` Join-Table at the tail forces QSA `top_k = 2048` to pre-fetch symbol anchors across *every* mounted brick into DeltaNet `S` in `~60–100 ms` before `<think>` emits token #1.
  - On GPU 0 (`sympy` 5/12): `arm4r_richbinder_lastS` went **`5/5` (`100%`) real `pytest` Pass@1** (vs Native `4/5`), generated **`-1,251` fewer thinking tokens than Native**, hit `KL = 0.0226`, and beat Native **`1.17×` on full end-to-end wall clock** (and on `10`-brick `django-17087`, solved it in `2,152` tok vs Native's `17,625` = **`8.2×` faster full E2E**, `KL = 0.0009`!).

### Law #4 — `Schema-in-Tail` (Never Put Active Output Contracts Only at `pos = 0`)
- **Failure observed:** Placing strict JSON / tool output schemas only at `pos = 0` caused output format drift after `40k–128k` tokens of code.
- **Fix:** Keep active output format instructions in `S3` / Back Binder right before the user turn (using positive phrasing — never pink-elephant prohibitions like `"DO NOT EMIT <tool_call>"` which primed Qwen4's `<tool_call>` token in Stage 5C!).

### Law #5 — `min_brick_tokens = 256` (Route Micro-Files to the Causally-Fresh `S2` Inline Tail)
- **Failure observed:** Tiny mutable entities (`< 256` tokens) compiled as standalone `.kvb` bricks or `+256` `\n`-padded L1 slots created tiny signal islands skipped by Qwen4's sparse attention indexer — causing `4/6` misses in Stage 4A and `1/3` in Stage 12 v1.
- **Fix:** Automatically route `< 256`-token files into the causally-fresh `S2` Inline Tail (`0 ms` on-disk edit latency, `0` newline-void islands, `100%` `seq_cp` cache hits on static bricks) — lifting Stage 4A from **`4/6 → 6/6` (1-shot every wave, `7.0×` faster wall, `12.9×` less context growth, `0` leaks)**.

### Law #6 — Never Freeze Mutable Symbol Maps in Immutable `T0`
- **Failure observed:** In Stage 4B, L1 Resident Patch initially missed `q09`/`q10` (`8/10`) because a newly added function & deleted canary weren't reflected in the frozen `T0` map inside `system_text`.
- **Fix:** Mount `__repo_map__` as patchable **Slot 0** (`+256` slack, `~95 ms` patch), auto-rebuilt on every `resident_patch` and transparent `slot_overflow` compaction — immediately jumping Stage 4B to **`10/10` (`100%`), `83.0×` query prefill, `2.52×` faster wall, `1.50×` shorter `MeanGen` than Native (`290.9` vs `437.3`)**!

### Law #7 — Single-File Threshold Guard (`min_files >= 2`) (**Hypothesis H5**)
- **Failure observed:** On `F = 1` single-file SWE-bench tasks (`django-17084`, `sympy-24562`) where there are zero brick seams and nothing to map across files, prepending a `1,057`-tok Brick 0 skeleton + multi-file Join-Table added prompt noise (`django-17084` jumped `16.7k → 48.2k` on GPU 0; `sympy-24562` hit `52.8k` in Stage 10).
- **Fix:** Skip Slot-0 `__repo_map__` and multi-file Back Join-Table whenever `n_files < 2` (`kvlink/join_table.py`, `kvlink/server.py`, `exp22`) — immediately slashing `sympy-24562` **`6.35×` (`52,822 → 8,317` tok)** while passing `pytest`.

### Law #8 — Earned-Signal "Open-Tab Last" Ordering (ZERO Oracle!)
- **Failure observed:** In Stage 13B, 2 multi-file django tasks (`django-17029`, `django-16938`) hit `search_mismatch` on verbatim 15-line `SEARCH` blocks when the edited file sat far earlier in context than the last DeltaNet state.
- **Fix (`rank_files_by_prompt_overlap` in `kvlink/join_table.py`):** Rank mounted files purely by lexical/symbol overlap with the active user prompt or IDE open tabs (zero peeking at gold labels!) and mount the hottest 1–2 files **last** right before the Back Join-Table so all 30 Gated DeltaNet layers enter `<think>` causally warm on the exact file under the cursor.
- **Proof (Stage 15A & 15B):** On the 4 failed Stage 13B edge cases, Turn-1 verbatim apply jumped **`2/4 (50%) → 4/4 (100%!!)`**, flipping `django-17029` straight to **`PASS=1` in `890` tokens (`8.9 s`, shorter than Native `1,005` tok!)**. Across a full `12/12` SWE-bench re-run (Stage 15B), Law #8 reproduced **`8/12` (`66.7%`)**, lifted apply `10/12 → 11/12`, cut `MedianGen` **`1.72×`** (`16,930 → 9,823`), and cut `Pass MeanGen` **`-28%`** (`13,200 → 9,514`)!

### Law #9 — Referential Integrity & Balanced Brick-0 / Anti-Contradiction Guard (Plus `H4` `DECAY_BLEND`!)
- **Failure observed:** Unbalanced Brick-0 maps that truncated late files or emitted stale/phantom paths contradicting the actual mounted brick set caused subtle `+0.02` NLL doubt-spinning, while `NAIVE_LAST` on Modular `.kvb` discarded `S_1..S_{N-1}` and `NAIVE_ZERO` discarded all `S`.
- **Breakthrough (`a8ecbdc` + `39b195b`):** Enforcing strict referential integrity + round-robin balanced tight `~550–680t` Brick 0 + **`H4` normalized `DECAY_BLEND` (`γ = 0.65`)** across Gated DeltaNet `S` unlocked **TWO all-time SWE-bench Verified breakthroughs:**
  1. **Modular `.kvb` (`arm4d_v2_k4_law7_decayS`):** Tied Gold Native's all-time high **`9/12` (`75%`, `6/6` `sympy` sweep, `12/12` apply, `0/12` cutoffs)** with **`-761` fewer thinking tokens than Native (`15,715` vs `16,476`)**, **`44.2×` assembly / `23.3×` TTFT**, and **beat Native on BOTH Mean (`1.08×`: `103.6 s` vs `111.9 s`) AND Median (`1.22×`: `74.4 s` vs `91.1 s`) full end-to-end wall clock!!**
  2. **Cross-Engine Flare SM120 Proof (`WARMIND-Qwen4-35B-A3B-DUO v2`, `NVFP4 + MXFP8 + FP8 PLE + DFlash2`, `533 tok/s` avg / `804 tok/s` peak):** Applying KVDeck Laws #7/#8/#9 lifted stock `WARMIND v2` from `8/12` (`3` cutoffs, `23.7k` MeanGen) to **`9/12` (`75%`, `6/6` `sympy`, `11/12` apply, `1/12` cutoffs, `-29%` MeanGen)** at **`38.0 s` mean (`2.95×` faster than `llama.cpp` Gold!) and `27.3 s` median (`3.33×` faster!) full end-to-end wall clock** — *before* even plugging in `backends/flare/` `.kvb` mounting! See [`FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md`](FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md). *(Flare wrote these answers with draft tokens (DFlash2). We found no sign that llama.cpp did, so the times and tokens per second compare two set-ups, not two engines (noted December 24, 2026).)*

---

## 3. Four Critical Low-Level Catches That Changed Everything

### Catch A — The 1-Line `llama_synchronize(writer_ctx)` Blackwell CUDA Stream Race
- **Symptom:** Stage 4B Modular `.kvb` collapsed to `4/10` (`811.4 s`, `MeanGen = 8,053`, `1` `64k` cutoff) while single-brick compilation worked fine.
- **Forensic proof (`diag_writer_bleed.py`):** Byte-diffing two `12.03 MB` `.kvb` bricks extracted back-to-back vs fresh showed **`0 / 351,424` diff bytes on layers `L3..L27`**, while **`L31, L35, L39` had `345k / 351k` diff bytes**! `llama_decode` returned asynchronously before Blackwell finished computing the top-3 QSA layers, so `llama_kv_brick_snapshot_live_range` silently copied the *previous* file's `L31..L39` tensors into the next `.kvb` brick!
- **Fix & Impact:** Adding `llama_synchronize(writer_ctx)` made sequential `.kvb` extraction **100% bit-exact SHA-256 across all 12.03 MB** and skyrocketed Stage 4B Modular `.kvb` from **`4/10 (811.4 s, MeanGen = 8,053) → 9/10 (56.0 s, 7/7 strict file provenance, MeanGen = 572.9, 0 cutoffs, 1.78× faster wall than Native)`**!

### Catch B — `kpool = 4` Block-Phase Alignment (**Hypothesis H3**)
- **Mechanism (`qwen4exp.cpp:851–866`):** QSA's Lightning Indexer pools raw keys into **4-token blocks (`kpool = 4`)** (`mean(4 raw keys) → RMSNorm → RoPE`). Unaligned brick lengths (`1033`, `3417`) shifted every downstream brick's `pos % 4` phase and blended the tail of `File k` with `### FILE:` of `File k+1` inside the same pooled indexer key!
- **Causal Proof (Stage 13A — `Ciphey` `44F` + `reactpy` `39F`, `20Q`):**
  - Turning on ONLY `while (toks.size() % 4 != 0) toks.push_back(nl_tok);` (`0 ms` runtime cost!) cut `MeanGen` **`2.38×`** (`3,579 → 1,506`), cut `MaxGen` **`5.38×`** (`24,841 → 4,614`), and sped up total wall clock **`2.33×`** (`706.8 s → 302.9 s`; **`3.40×`** on `reactpy` alone!).
  - Combining **`H3` (`kpool=4`) + `H2` (Rich Join-Table) + `H6` (Cohesive `15B`/`13B` Packing)** hit **`20/20` (`100%` exact func · `19/20` strict — beating Native on `reactpy`!)**, **`0/20` cutoffs**, **`MeanGen = 726.6` (`4.93×` shorter)**, **`MaxGen = 1,903` (`13.05×` lower)**, and **`164.6 s` total wall (`4.29×` faster than `M0`)**!

### Catch C — `parse_special = false` on Repository Source Files (Control-Token Injection Guard)
- **Symptom:** Mounting KVDeck's own `kvlink/server.py` (which contains literal `<|im_end|>`, `<|im_start|>assistant`, `<think>` strings in Python code!) caused `tokenize_text(..., parse_special=true)` to emit live ChatML control tokens mid-repository, prematurely closing the system turn and hiding `watcher.py`.
- **Fix:** Split `tokenize_text` in `kvlink_daemon.cpp` so `parse_special = false` is ALWAYS enforced on repository file slots, `.kvb` bricks, and binder text, reserving `parse_special = true` strictly for chat-template boundaries and the loop-breaker nudge.

### Catch D — Dylan's Live `<think>` Loop-Breaker (Stage 8 & 8B)
- **Insight:** Reasoning models trapped in repetitive `<think>` loops often *still hold the exact answer in KV memory* — they're just stuck in a local decoding basin.
- **Controlled 36-Trial Proof (Stage 8):** Injecting a natural meta-cognitive nudge (`"Wait a minute — I'm stuck in a loop..."`) + `</think>` lifted exact answer recovery **`4.0×` (`2/9 → 8/9`)**, eliminated `64k` cutoffs (`2 → 0`), and collapsed total wall time **`183.5×` (`1,284.4 s → 7.0 s`)**! Pairing the nudge with our `36.9 MiB` No-MoE `dpo_v4_nomoe` LoRA turned all `4/4` non-JSON uncertain turns into explicit `<tool_call><function=read_file>` verification calls instead of hallucinated guesses (direct Phase 8 validation!).
- **Live C++ Daemon Integration (Stage 8B):** Wired a feature-flagged 10-token ngram `×4` detector directly into `generate_toks()` in `kvlink_daemon.cpp` (`loop_breaker_mode = "off" | "soft_nudge" | "nudge_close_think"`, default `"off"`): **`4/4` normal queries PASS (`0` false positives)** and **`4/4` trapped `65,536`-tok loop seeds rescued automatically at token `48`** in **`677–698 ms` (`~930×` faster than a `10.5 min` cutoff!)**.

---

## 4. Proven Two-Tier Production Architecture & Complete External Trifecta

| Tier / Use Case | Engine Mechanism | Headline Verified Results (`Qwen4-35B-A3B`, Hard `>= 64k` Floor) |
| :--- | :--- | :--- |
| **Tier 1: Active Live Workspace (`<= 128k+` tok)** | **L1 Checkpointed Resident Patch + Law #6 Slot-0 Map + Law #7/#8/#9 + `H2` Rich Join-Table + Transparent Auto-Compaction** | - **External RepoQA (`40Q`, up to `117.5k`):** **`39/40` (`97.5%` strict)**, `0` cutoffs, **`536.9` MeanGen** (`1.40×` shorter than Native), **`476k tok/s` (`65.4×`; `118×` on `psf/black`)**<br>- **External LongBench v2 Code (`12Q`, up to `116.6k`):** **`9/12` tie (`6/7` Hard beats Native `5/7`!)**, `0` cutoffs, **`1.34×` shorter MeanGen**, **`648k tok/s` (`93.5×`; peak `1.18M`)**, **`1.21×` faster total wall even cold**<br>- **External SWE-bench Verified (`12` `sympy`/`django`):** **`8/12` (`66.7%`) ×2 consecutive full sweeps (`6/6` `sympy` sweep ×2, `11/12` apply)**, `0` cutoffs, **`9,823` MedianGen (`1.72×` shorter!)**, **`9,514` Pass MeanGen**, **`237k tok/s` (`30.9×`)**<br>- **`128.4k` Live Python+C++ Monorepo (`+` GROW/SHRINK + LoRA):** **`6/6` (`100%`)**, **`135.2×` prefill**, **`2.55×` wall**, **`1.03×` Native MeanGen**, Gate-1 bit-exact |
| **Tier 2: Virtual-Memory Overflow (`> 128k`), Cross-Repo RAG & `O(1)` Multi-Branch Forking** | **KVDeck v0.4 Modular `.kvb` (`llama_synchronize` + `parse_special=false` + `H3` `kpool=4` + `H2` Rich Join-Table + `H4` `DECAY_BLEND` `γ=0.65` + `H6` Cohesive Packing + Laws #5/#7/#9)** | - **External SWE-bench Verified (`arm4d_v2` `DECAY_BLEND`):** **`9/12` (`75%` ALL-TIME TIE w/ Native! `6/6` `sympy`, `12/12` apply, `0/12` cutoffs)**, **`44.2×` asm / `23.3×` TTFT**, **`1.08×` mean (`103.6 s`) & `1.22×` median (`74.4 s`) FASTER FULL E2E WALL!**<br>- **Stage 14 (`40/40Q` Full External RepoQA up to `111.1k`):** **`40/40` (`100.0%` exact · `39/40` strict — BEATS Gold Native `39/40`!)**, **`0/40` cutoffs**, **`MeanGen = 1,027.1` (`2.25×` shorter than Native `2,312`!)**, **`MaxGen = 6,538` (`10.0×` lower!)**, **`22.4×` e2e prefill (`244k tok/s` on `111k` `black`!)**<br>- **Stage 3 v2 (`124k` Paged `24k`):** **`3/3` 1-shot `pytest`**, **`2.65×` faster wall**, **`4.6×` less VRAM**<br>- **Stage 5B (`O(1)` Branch Fork):** **`62.0 ms` branch switch**, `0` shared re-prefills, `0` cross-branch leaks |
| **Next-Gen Backend (`backends/flare/`)** | **KVDeck × Flare SM120 (`WARMIND v2` `NVFP4+MXFP8+FP8 PLE+DFlash2`, `KVB2-FP8` split-precision `.kvb`, `88×` smaller `GDNRecords` rollback)** | - **Flare Phase 0 SWE-bench (`12` real bugs, Laws #7/#8/#9):** **`9/12` (`75%`, `6/6` `sympy`, `11/12` apply)**, **`533 tok/s` avg (`804 tok/s` peak!)**, **`38.0 s` mean (`2.95×` faster!) · `27.3 s` median (`3.33×` faster!) full E2E wall vs `llama.cpp` Gold** (before even mounting `.kvb`!) |

*Flare wrote these answers with draft tokens (DFlash2). We found no sign that llama.cpp did, so the times and tokens per second compare two set-ups, not two engines (noted December 24, 2026).*

---

## 5. Next Frontiers on the Paper & Systems Roadmap
1. **`KVDeck × Flare` Production Backend (`backends/flare/` — Phase 1 DONE `e03015e`, Phase 2 Building Live!):**
   - **Phase 1 DONE (`e03015e`, `35 MB` Helios Rust binary):** Landed `selene` rolling 24h SSD TBW daily cap (`--prefix-cache-disk-max-write-gb-per-day`), per-step $H_{top20}$ logit entropy monitor, Online `<think>` Loop-Breaker, CoW L1 `clone_with_replaced_pages`, and `Worker::rebase_with_prefix` / `rewind_dead_branch` — plus standalone `kvlink_flare_adapter` (`20/20` unit tests PASS) and a **0-spill SM120 `kvb2_fp8_mrope_shift.cubin` (`62 KiB`)** supporting `KVB2-FP8` split-precision MRoPE shift & `DECAY_BLEND` (`γ=0.65`)!
   - **Phase 2 IN PROGRESS (`kvlink-phase2`):** Wiring GPU-to-GPU VRAM warm `.kvb` compose (`~2–5 ms` target on `6.98M` live FP8 KV cache, bypassing host offload slabs) + `/v1/kv/{extract,mount,patch}` + DFlash2 2-step post-patch ring refresh. See [`FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md`](FLARE_BACKEND_AND_CROSS_POLLINATION_BLUEPRINT.md).
2. **Sync `H4` (`DECAY_BLEND` `γ=0.65`) + Law #9 Balanced Brick-0 Into `kvlink_daemon.cpp`:** Bring GPU 0's `9/12` (`75%`, `12/12` apply, `1.08×/1.22×` E2E) `DECAY_BLEND` modular composition straight into KVDeck's reference `llama.cpp` daemon.
3. **Tiny `~37 MiB` No-MoE "KVDeck-Native Glue" DPO LoRA (`kvlink_glue_dpo_v1_nomoe.gguf`, Zero-Base-KV-Pollution via Gate 1):** Mined **`48` real contrastive pairs (`41` zero-leakage OOD `no_swebench` pairs, `mean_chosen=2,540` vs `mean_rejected=6,271` = `2.47×` shorter!)** from our `440`-episode raw `<think>` corpus (`experiments/results/kvlink_glue_dpo_v1_manifest.json`) — ready for a `~3.5-min` Blackwell Unsloth DPO run + OOD SWE-bench A/B test!
4. **Tier-3 Architecture Synthesis — QSA Host-RAM / Optane / Gen5 NVMe Block Paging (`inference.rs` × `Selene` × KVDeck):**
   - Independent Rust engine [`inference.rs`](https://github.com/christopherthompson81/inference.rs) (u/TheActualStudy) demonstrated that Qwen4's QSA sparse indexer only needs **`64 B/token` per QSA layer (`640 B/tok` across 10 QSA layers = `640 MB` per `1M` tokens)** in VRAM (1 pooled BF16 key per 4-token block) and achieves a high VRAM hot-block cache hit rate during decode (working cleanly with speculative drafters like DFlash 2 / Native 2B MTP!).
   - **KVDeck solves `inference.rs`'s `31.6-minute` 983K prefill wall:** Storing pre-compiled, **`H3` (`len % 4 == 0`) 4-token page-aligned `.kvb` / KVB3 bricks** on **Intel Optane / Gen5 NVMe** means `1,000,000` tokens need only **`640 MB` VRAM** for pooled indexer keys + `10.88–14.1 GB` cold on storage — gated behind real QSA selection trace replay to ensure decode-time misses stay within a `<= 10%` step-time stall budget.
   - **Storage Tier Tradeoffs & Mandatory SSD Write-Endurance Warning:**

     | Storage Tier | Random Latency (`10` misses/tok) | Online Decode Impact (`100 tok/s`) | Write Endurance (TBW) | Recommended KVDeck Role |
     | :--- | :---: | :---: | :---: | :--- |
     | **Pinned Host RAM (`DDR5`)** | `~0.1 µs` (`PCIe` DMA `~0.02 ms`) | `-3% to -5%` | Infinite | Live session KV & hot mutable workspace bricks |
     | **Intel Optane (`905P` / `P5800X`)** | `~10 µs` (`~0.1 ms` total) | `~-5% to -8%` | `10–100 DWPD` (`14k–100k+ TBW`) | Direct online QSA demand paging (`1M–10M` tok, `0 GB` host RAM) |
     | **Consumer NVMe SSD (`TLC/QLC`)** | `~60–120 µs` (`~0.6–1.2 ms`) | `~-10% to -15%` | **WARNING (`300–600 TBW`)** | **Read-mostly immutable/commit-tagged `.kvb` cache ONLY!** |
     | **Spinning HDD (`7200 RPM`)** | `~8–12 ms` seek (`~80–120 ms`!) | **~`10×` slower (`~8–12 tok/s`)** | Infinite | **Cold sequential `.kvb` archive ONLY** (`~0.3–0.5 s` sequential stream to RAM on repo open) |

   - **MANDATORY SSD WRITE-ENDURANCE GUARDRAIL:** Reads cause zero NAND wear, *but* flushing `50 MB` `.kvb` bricks on rapid agent edits (`20 edits/min`) writes **`~1.4 TB/day`**, exhausting a `600 TBW` consumer TLC SSD in ~14 months (or QLC in ~6 months). KVDeck MUST always issue a clear **SSD write-endurance warning** when NVMe caching is enabled on consumer NAND, keep rapid mutable edits strictly in VRAM/RAM (`tmpfs`), and persist ONLY immutable/commit-pinned `.kvb` bricks to SSD/HDD!
3. **Speculative Shadow Golden Prefill + `~320 ms` Mid-Decode Rebase *(Experimental Roadmap — Needs Controlled A/B)*:**
   - **Hypothesis:** KVDeck starts decoding in `~100 ms` (`70–80%` of turns finish fast and cancel any shadow work). If an internal early-warning signal trips mid-`<think>` (`gen_tokens >= 2,000` with no `</think>`, rising logit entropy, diffuse QSA `idx_hits` scatter across 10+ bricks, or self-doubt n-grams), a parallel background Gold Prefill (either full repo on GPU 0/worker, or a **`~1.0 s` Targeted 2-Brick Local Gold Stitch** on the top-2 `idx_hits` files!) can be swapped in cleanly via a **`~320 ms` Mid-Decode Rebase** (`re-decoding` the `~2,500` `<think>` tokens onto the Golden prefix so all `40` layers — `30` DeltaNet + `10` QSA — snap to 100% golden state without losing progress).
4. **Mid-Turn Self-Editing KV Cache — Inline `<think>` Tool-Calls & Dead-Branch Rewind *(Experimental Roadmap — Needs Controlled A/B)*:**
   - Building directly on Stage 8B's live C++ mid-`<think>` token injection (`generate_toks()` in `kvlink_daemon.cpp`) and `llama_kv_bricks_end_inplace_redecode`:
     - **Inline `<think>` Fetch/Patch (`<kv_fetch>` / `<kv_patch>`):** Pause mid-`<think>` for `~15–50 ms` to mount a cold `.kvb` brick from Optane/NVMe, pull an exact file window (e.g. `compiler.py:as_sql`), or apply a live `resident_patch`, then resume `<think>` seamlessly without ending the turn or re-prefilling the repo.
     - **Dead-Branch `<think>` Rewind ("Forget Bad Hypothesis"):** Physically rewind `cur_pos` + DeltaNet `S` back to a periodic `<think>` checkpoint, inject a compact 20-token `[RULED_OUT: <reason>]` summary, and continue decoding — physically erasing dead-end `<think>` KV so it can no longer distract attention.
5. **Tiny `~37 MiB` No-MoE "KVDeck-Native Agent" LoRA (Gate-1 Zero-Base-KV-Pollution):** Train a query-side No-MoE adapter on our `309+`-episode raw `<think>` corpus to eliminate contradictory-glue doubt-spinning and steer uncertainty directly into `50 ms` warm-KV `read_file` / `run_tests` tool calls.
6. **Decode-Side Multiplier (`H6` Native 2B MTP / DFlash 2):** Enabling Qwen4's native `nextn_predict_layers = 1` speculative head (`~1.5–1.6×` raw decode tok/s) on top of KVDeck's `25×–135×` prefill & `1.3×–4.9×` thinking-token compression.
7. **Architecture #2 (Champagne Gate #4 — DeepSeek V4.1):** Prove KVDeck's Split-Plane & Join-Table laws generalize cleanly across a second non-Qwen hybrid/sparse architecture.
8. **Phase 8 Mechanistic Steering & Plato's Key Weight Diagnostics:** Using our raw `<think>` corpus + `dpo_v4_nomoe` LoRA probes to study cross-model representation alignment (`Plato's Key`) for targeted weight-level interventions on tool-use hesitation and loop escape.
