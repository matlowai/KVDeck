# Module 11 (`M11`) — Execution-Grounded Coding Loops, False-Spec Seduction & Production Harness Engineering

> **Navigation:** [← M10: KV-OS v3 Coherency & Time-Machine](M10_kvos_coherency_and_timemachine.md) · [Course Index](../README.md) · [Math Primer](../APPENDIX_MATH_PRIMER.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md) · [Interactive Notebook (`M11`)](../notebooks/M11_execution_loops_and_harnesses.ipynb)  
> **Prerequisites:** `M00` (Measurement Hygiene), `M07` (Agentic Loops), `M10` (KV-OS v3 Coherency).  
> **Unifying Laws in Action:** **L1 · Honest Measurement**, **L5 · Behavioral Target > Surface Norm**, and **L3 · Boundaries & Local-to-Global Gluing**.

---

## Learning Objectives

By the end of this module you will be able to:
1. Diagnose and prevent **false-spec seduction** — understanding why self-authored differential probes (`DWS-30`) *degraded* accuracy despite discriminating `23/30` tasks, while **zero-leakage pre-patch repository test suites (`EXEC-LOOP-16`)** eliminated it cleanly.
2. Design **fragility-proof edit contracts (`<patch>...</patch>` vs. bare-path formats)** paired with deterministic **`R4` strict fallback** so formatting quirks never discard passing repairs.
3. Engineer resilient **C8 reasoning-model waves** — isolating Qwen4 double-`</think>` (`248069`) rehearsals to single lanes, instantiating audit tokenizers lazily per lane, and sanitizing `<|...|>` tokens in brick bodies only.
4. Catch and eliminate the **14 real agentic harness & launch sandbags** (`3.96×` decode speedup via `config_registry.py`, head+tail output clipping, tool parameter schemas, and clean dual-directory A/B benchmarking in `kvlink/studio/coding_ab.py`).

---

## Beat 1 · Core Text: Ground Truth Beats Clever Synthesis (Hard-Won Coding-Loop Receipts)

Even with perfect `.kvb3` bricks (`M01–M09`) and an airtight coherency kernel (`M10`), a real coding agent can lose **10–30 percentage points** in the last mile — the loop between model reasoning, patch extraction, sandbox execution, and serving infrastructure. Everything in this module comes directly from audited C8 runs on `blackforge` (`consolidation_20261215/LESSONS_LEARNED.md`, `dws_30/RESULTS.md`, `exec_loop_16/RESULTS.md`, and `kvlink/studio/`).

---

### 1. False-Spec Seduction: The `DWS-30` Honest Kill vs. `EXEC-LOOP-16` Recovery

A seductive idea in coding agents is **Differential Witness Synthesis (DWS)**: when you have 5 candidate patches, ask the model to write a standalone Python witness script that separates the candidates, execute it in an isolated no-network Docker sandbox, and let the consolidator pick the winner.

We ran the exact paired experiment (**`DWS-30`**, `30` `panel30` SWE-bench tasks, `92` isolated Docker probe runs in `63.14s`, `0` hidden tests, `max_tokens = 262,144`, `0` cutoffs):

| Arm (`30` Paired `panel30` Issues) | Raw Pass | Strict-Fallback Pass | Strict Valid | Cutoffs | MeanGen | MaxGen |
|---|---:|---:|---:|---:|---:|---:|
| **Matched Original Baseline (`orig_ctrl`)** | **20/30 (`66.7%`)** | **22/30 (`73.3%`)** | `26/30` | `0` | `10,657.7` | `40,852` |
| **DWS Stage-3 (Self-Authored Witness Probes)** | **18/30 (`60.0%`)** | **21/30 (`70.0%`)** | `25/30` | `0` | `8,920.7` | `30,948` |

**Look at the paradox:**
- On surface proxy metrics, the probes looked *great*: `26/30` syntax-valid, **`23/30` discriminating** (`Base` vs. candidates or candidate vs. candidate), and `13/21` discriminating among multi-valid candidates!
- Yet **end-to-end accuracy DROPPED (`+2 / -4` raw, `+1 / -2` fallback)** — specifically breaking two ambiguous math/API tasks (`sympy__sympy-15599` and `sympy__sympy-15875`) that the baseline **passed**!

**The Mechanism — False-Spec Seduction:** When an issue specification is subtly ambiguous, the model's self-authored probe encodes its *own wrong assumption* about edge-case semantics. Running that probe inside Docker returns a crisp, authoritative exit code (`rc=0` vs. `rc=1`) that **seduces** the consolidator into rejecting a genuinely correct candidate in favor of a patch that satisfies the wrong self-authored spec!

#### The Fix: Zero-Leakage Pre-Patch Repository Test Suites (`EXEC-LOOP-16`)

In **`EXEC-LOOP-16`** (the hardest `16`-task cohort: all `6` `no_observed_win` + `4` `miss` + `6` `protect`, `0` hidden tests), we replaced self-authored witness specs with **pre-existing repository unit tests** already sitting in the pre-patch checkout (`sympy/core/tests/test_expr.py`, `test_assumptions.py`, `test_arit.py`, Django `expressions` / `queries`), executed in rootless no-network Docker (`85.51s` for all 16 tasks):

- **False-Spec Seduction Eliminated:** Both **`sympy__sympy-15599` (`f2p=1/1, p2p=80/80`)** and **`sympy__sympy-15875` (`f2p=1/1, p2p=80/80`)** passed **`100%`** in Round 1 AND Round 2!
- **Real Live Regression Repairs:** Repo tests caught real Round-1 failures on **`django__django-15368`** and **`django__django-15382`** (`expressions:rc=1`) and guided Round 2 to clean passing patches (`f2p=1/1, p2p=29/29` and `f2p=1/1, p2p=154/154`)!

> **Law L5 Engineering Rule:** A self-authored probe can *only* confirm internal consistency with the model's current belief; **only an external ground-truth oracle (existing repo tests, type checkers, compilers) breaks confirmation bias.**

---

### 2. Edit-Envelope Fragility (`<patch>` vs. Bare-Path) & Deterministic `R4` Fallback

Look closely at what went wrong in `EXEC-LOOP-16` Round 2 (`exec_loop_16/RESULTS.md`) — it is one of the highest-ROI lessons in the entire repository:

| Round | Edit Envelope Format | Strict Parse Valid | Parse Failure Rate | Hidden Cost |
|---|---|---:|---:|---|
| **Round 1** | Explicit **`<patch>...</patch>`** XML delimiters | **`15/15` (`100%`)** *(1 undelivered)* | **`0.0%`** | Zero valid repairs lost to formatting |
| **Round 2** | Bare-path prose-free `FORMAT` (`path/from/repository.py`) | **`11/16` (`68.8%`)** | **`31.2%` (`5/16`)** | Echoed `path/from/repository.py`, leading backticks, or fence wrappers — **hiding a passing `f2p=1/1, p2p=9/9` repair on `no_observed_win` task `sympy__sympy-13031`!** |

**Two Rules That Save 10–30% Pass Rate at Zero GPU Cost:**
1. **Always wrap structured edits in explicit, unmistakable delimiters (`<patch>...</patch>`):** Never rely on "output ONLY a bare path with zero prose or backticks" — thinking models routinely wrap code in markdown fences or echo placeholder paths from the prompt.
2. **Always pair iterative refinement with Deterministic Strict Fallback (`R4`):** Across our consolidation studies, `original + first-valid fallback` (`13/20`) beat every static prompt-engineering arm at `0` GPU cost, and in `EXEC-LOOP-16`, Round 2 + Round-1 valid fallback immediately recovered `7/16 → 8/16` by rejecting invalid/unapplied Round-2 envelopes automatically!

---

### 3. Thinking-Stream Resilience & C8 Concurrency Engineering

Running **C8 concurrent waves** on `WARMIND-Qwen4-35B-A3B-DUO` (`262,144` output allowance, `19.1 GiB` RAM-PLE) surfaces three subtle systems failure modes that never appear in toy C1 scripts (`LESSONS_LEARNED.md §2–§3`):

1. **Qwen4 Double-`</think>` (`248069`) Rehearsal Isolation:** Occasionally Qwen4 emits `</think>` twice while rehearsing its answer structure (`marker_count == 2`).
   - *Wrong reaction:* Crash the whole C8 wave or silently strip one `</think>` before saving.
   - *Right reaction:* Retain the **complete raw response + token IDs durably** in `.qwen-audit/`, mark **ONLY that single ticket** `delivered=False` (`hold_reason="marker_count_2"`), and let the other 7 concurrent C8 lanes finish cleanly!
2. **Lazy Per-Lane Tokenizer Instantiation (`~8 GiB` OOM Trap):** Eagerly constructing `80` `LocalQwenAudit` objects at batch start loads `80` HuggingFace tokenizers (`~100 MiB` each = `~8 GiB` RAM) on top of `19.1 GiB` RAM-PLE — immediately OOM-killing a `28 GiB` cgroup *before Ticket 1 even starts*! Instantiate tokenizers **lazily per active C8 lane** (max `8` in RAM = `~0.8 GiB`) and budget `--ram-gb 32`.
3. **Special-Token Body Sanitization (`kvlink/studio/adapters.py::_sanitize_brick_body_text_with_count`):** Real ML codebases contain literal `<|vision_start|>`, `<|image_pad|>`, and `<|im_end|>` strings in tests and docs. Passing them raw into `/v1/kv/extract` triggers Flare `HTTP 500` (`mega_06`). Always neutralize `<|...|>` inside `body_text` **ONLY** — never inside `system_prompt` chat framing!

---

### 4. The 14 Real Agentic Harness & Launch Anti-Sandbagging Traps

Before trusting any inherited launch script or coding harness, audit against the exact regressions we uncovered and fixed in the `KVDeck` repo (`LESSONS_LEARNED.md §1`):

#### A. Flare Launch Flags — Single Source of Truth (`kvlink/studio/config_registry.py`)

External scripts quietly peeled back Blackforge's native defaults, costing **`3.96×` decode throughput and `3.08×` end-to-end wall time**:

| Parameter | Sandbagged Value | Production (`blackforge_flare_c8_fast`) | Measured Impact |
|---|---|---|---|
| `--mtp-draft-tokens` | `0` (disabled!) | **`7`** (adaptive) | `>2.5×` decode speedup (`100%` `.qwen-audit` SHA-256 parity) |
| `--embedding-table-storage` | `disk` | **`ram`** (`19.07 GiB` PLE) | C8 decode **`3,246 → 4,225 t/s` (`+30%`)**, leaves `~37 GiB` free RAM (`>14 GiB` floor) |
| `--max-concurrency` | `2` | **`8`** | Full Blackwell C8 utilization (`0` serialization bottleneck) |
| `--memory-limit` | `64G` | **`84G`** | Unlocks `16,384+` KV page arena headroom on 96 GiB card |
| `max_tokens` (per turn) | `4k / 16k / 64k` | **`262,144` (`256k`)** | Enforced via `enforce_thinking_max_tokens()` (hard legacy floor `65,536`) |

#### B. Core Harness & Dual-Directory A/B Hygiene (`coding_tools.py`, `coding_ab.py`)

| Trap Found in Audit | Why It Hurts Silently | Production Fix in `KVLink` |
|---|---|---|
| **Head-only tool output clipping** | Truncates the bottom of `pytest` / `rustc` stdout — destroying the actual `AssertionError` traceback! | **`format_head_tail()`** (`35%` head + `65%` tail in `kvlink/studio/coding_tools.py`) |
| **Missing JSON tool parameter schemas** | Models guess arg names (`file_path` vs. `path`), spiking malformed tool calls | End-to-end schema verification for all builtin tools (`agent_loop.py`) |
| **Unconditional top-20 logprobs (`monitor_entropy=True`)** | Adds **`2–4×` prefill/decode overhead** on every single turn | Keep `monitor_entropy=False` by default (opt-in diagnostic preset only) |
| **Locks held across HTTP & double SHA-256 per `bash()`** | Blocks `/health` behind 64k SSE streams; burns CPU hashing untouched files | Release locks before network I/O; stat-only `(mtime_ns, size)` rescan |
| **A/B trial contamination & secret hygiene** | Asymmetric nudges, duplicate prompts, or unredacted `api_key` fields in public status endpoints bias or leak credentials | **`kvlink/studio/coding_ab.py`**: standalone plain-copy dual-directory workbench (`KVDeck-OS` vs. `Pi --mode rpc`, zero `git worktree`, standardized `DIAGNOSTIC_TAGS`, redacted `api_key` in status) |

---

### 5. Checkpoint 8 Update · `CrossCheck` *(B4/B9)* Clean-Room Anti-Sycophancy & The 4 Codified Lab Rituals

Checkpoint 8 closed the verification loop by discovering two quantitative verifier failure modes in **`CrossCheck` *(Study B4/B9)*** and codifying them alongside `DWS-30`, `Exp E1`, and `Protocol B v2` (`22.92%`, `FastASTCoWGuard` `10.9×` speedup) into **`kvlink/os_core/crosscheck.py`** and four permanent Lab Rituals:

#### A. `CrossCheck` *(Study B4/B9)* Findings (`kvlink/os_core/crosscheck.py`)
1. **Writer-Reasoning Sycophancy (`+9.26 pp`):** Passing the author's `<think>...</think>`, `reasoning_content`, or narrative justification into a reviewer inflates false approvals by **`+9.26 pp`**. **`strip_writer_reasoning()`** hard-strips all thinking tags, reasoning fields, and writer justification prose before any verifier sees the candidate diff.
2. **Diff-Anchor Spec Amnesia → Spec-Sandwiching + `TRN Spec-Lock`:** Long diffs push the acceptance spec out of local attention focus. **`build_sandwiched_crosscheck_prompt()`** pins the acceptance spec BEFORE the diff, repeats a crisp Spec-Alignment Checklist AFTER the diff, recommends **`KeystoneKVBConfig(balance=2.0, anchor_slice_name="issue_spec")`** (`roycho87/geiru_context_suite` pie-preserving anchor lineage), and scores 4 calibrated `0–25` dimensions (`spec_alignment`, `root_cause_fix`, `edge_cases`, `no_regression`) + verdict (`parse_crosscheck_rubric()`).
3. **Position-Bias Cancellation:** **`build_pairwise_tournament_pairs()`** + **`rank_pairwise_tournament()`** run every candidate pair in both `(A, B)` and `(B, A)` orders, neutralizing position-bias splits automatically and emitting a 100% deterministic tie-free ranking.
4. **SentencePiece Chain-Rule Logit Grading & `K = 3` Self-Consistency (`B9` / `B9-v2`, Tables 46 & 49):** On `Gemma-4`'s SentencePiece tokenizer, 2-digit scores split across two tokens (`20 → ['2', '0']`), breaking naive 1-token logit grading and letting `B4-v2`'s `66.8%` diff-length bias distort scores. Computing the exact conditional chain-rule `log P(d0 d1)` + `_is_ascii_digits` cut score ties **`-93.26%`**, restored **`48.66%` length-neutrality**, and held **`100%` placebo rejection**. Layering **`K = 3` prefix-cached self-consistency** set our all-time verifier record (**`AUROC = 0.6935`, `p = 0.0020`**) and broke `< 38%` `FAIL FPR` (`37.04%`), while documenting two hard serving boundaries: **(a)** C8 batching has a **`78.31%` non-batch-invariant `JCR` ceiling even at `T = 0.0`**, and **(b)** **lossy middle-KV eviction destroys verifier calibration (`AUROC -0.121`)** — never run lossy KV pruning on verifier lanes!
5. **`CrossCheck` Trigger-Gating Law at `10M` Tokens (`A12g-SWE-10M`, Table 130):** On 3-seed `10M`-token SWE-Bench Verified coding (`N = 36`), clean-room blind `CrossCheck` *(B4/B9)* achieved **`11/36 (30.56%) = 100.00%` Oracle Retention** (`p_2s = 9.766e-4` vs. blind/shuf; `2/3` wins on discordant R1-vs-R2 pairs), while exposing one crisp operational boundary matching Law L5 (`§1` above): **gate ONLY noisy self-generated `<repro>` triggers with blind `CrossCheck` — NEVER let a model verifier override a repair grounded in deterministic `visible_pre_tests` (`psf__requests-6028 s101`)!**

#### B. The 4 Codified Lab Rituals
| Ritual | Name | Hard Operational Rule | Live Code / Evidence Anchor |
|---|---|---|---|
| **Ritual #1** | **Ceiling & C8 Audit Discipline** | Minimum C8 concurrency, `max_tokens = 262,144` (`256k` default / `65,536` floor), durable raw + token-ID `.qwen-audit/` capture, `MeanGen / MaxGen / Cutoffs` telemetry, zero invented GPU temp cutoffs. | `config_registry.py`, `adapters.py`, `lcars_watchdog.py` |
| **Ritual #2** | **Adversarial Controls & Honest Kill-Switches** | Every run pairs treatment with matched cold/shuffled/zero controls (`Exp E1` honest `.kvb` kill-switch win, `Exp X5` shuffled control, `Protocol W3/W3b`, `Protocol B v2`) and preserves strict pre-registered `KILL` / `PARTIAL` verdicts verbatim. | `keystone_kvb.py`, `M06–M10` |
| **Ritual #3** | **Execution-Grounded Verification (`EXEC-LOOP`)** | Ground patch selection in zero-leakage pre-patch repo test suites (`EXEC-LOOP-16`) + `<patch>...</patch>` envelopes + `R4` strict fallback rather than self-authored witness probes (`DWS-30` false-spec seduction). | `agent_loop.py`, `footprint_memoizer.py`, `coding_ab.py` |
| **Ritual #4** | **Clean-Room Anti-Sycophancy `CrossCheck`** | Hard-strip writer `<think>` / `reasoning_content` (`strip_writer_reasoning`), Spec-Sandwich the diff with `KeystoneKVBConfig(balance=2.0, anchor_slice_name="issue_spec")`, and counterbalance `(A, B)` / `(B, A)` pairwise comparisons before shipping. | `kvlink/os_core/crosscheck.py` |

#### C. Scaling Execution-Grounded Coding to `5M → 10M` Tokens: The 3-Tier Coding Fallback Ladder

> [!NOTE]
> **Alpha / Research Preview Caveat:** While `EXEC-LOOP-16`, `CrossCheck` (`crosscheck.py`), Triple-Crown `A12c-v3` (`52/72 = 98.11%` Oracle), `A12d-5M` (`17/18 = 94.44%` + `0.867 ms` `RetconShear` *(B10)* live edit), `A12e-SWE-5M` (`5/12 = 125.0%` Oracle), and **3-Seed `10M` SWE-Bench Verified (`A12f` `10/36 = 90.91%` → `A12g` `12/36 = 109.09%` Oracle, Tables 123 & 130)** are verified on paired audited suites with `0` cutoffs and `0` leaked KV pages, generalizing `10M`-token execution-grounded coding across larger multi-repo cohorts remains an **active alpha frontier**.

When execution-grounded coding loops (`EXEC-LOOP` + `CrossCheck` via `crosscheck.py`) run inside a `2M–10M+`-token repository, KVDeck chains three progressively broader retrieval-and-repair tiers (cross-linked with [M07 §7.5](M07_agentic_memory_and_kvcores.md) and [M08 Track 8](M08_frontier_math_capstones.md)):
1. **Tier 1 — Blind `5M` Stage-1 Neural MMU → Contiguous `.kvb` Working-Set Promotion (`A12c` / `A12d`):** Sub-millisecond (`0.562 ms`) Stage-1 routing + `Hop-2` expansion promotes the coupled 3–4-file working set straight into contiguous `.kvb` VRAM slabs (`17/18 = 94.44%`, `9/9` chained multi-hop, `0/108` cutoffs; Triple-Crown `52/72 = 98.11%` Oracle across `Qwen4-35B` + `Gemma-4-31B/12B`).
2. **Tier 2 — Stage-1.5 Focus Filter + Working-KV Subagent Fork + Selective `.kvcore/` `RetconShear` *(B10)* Self-Repair (`A12e-5M` → `A12f/A12g-10M` 3-Seed, Tables 96, 123 & 130):** When a zero-leakage sandbox test (`EXEC-LOOP`) fails with a traceback pointing into an unmounted file, the loop forks a lightweight working-KV subagent over the traceback-linked files (`0.027–0.034 ms` traceback-hop), harvests `Δ_subagent`, and writes selective edit-only `.kvcore/` `RetconShear` tombstones (`5.54–5.71 ms` — NEVER pruning active un-edited reads per `Protocol B v3/v4` Tables 80 & 133!).
   - **`5M` Proof (`A12e-SWE-5M`, Table 96):** `5,013,504` tok (`153 × 32k` bricks / `12` repos, `70/70` C8 calls, `0` cutoffs) hit **`5/12 (41.67%) = 125.0%` Oracle** (`p_1s = 0.03125` vs. `0/12` blind/shuf).
   - **`10M` 3-Seed Scale-Up (`A12f-SWE-10M`, Table 123):** Across **`10,027,008` real tokens (`9.56×` beyond `1M` native, `306 × 32k` bricks / `3,105` files / `24` repos, `N = 36` paired tasks across Seeds `[42, 101, 202]`, `209/209` audited C8 calls @ `1,601.7 tok/s`, `0/209` cutoffs, `0` leaks)**, blind Stage-1 MMU took **`3.481 ms`** (**`0%` recall loss `5M → 10M`**) and hit **`10/36 (27.78%) = 90.91%` Oracle Retention** (**`p_2s = 0.00195`** vs. `0/36` blind/shuf).
   - **`10M` Stage-1.5 Focus Filter + `RetconShear` / `CrossCheck` (`A12g-SWE-10M`, Table 130, `102/102` C8 calls, `0/102` cutoffs):** Pruning `K = 6` (`33.6k` tok) via a **`1.021 ms` Focus Filter** to **`11.3k` tok (`-66.3%`, `885.0×` compression @ `100%` recall parity)** eliminated working-set dilution and vaulted `RetconShear` *(B10)* to **`12/36 (33.33%) = 109.09%` Oracle Retention** (**`4/12` on every seed**, **`36/36` patch-applied**, **`4` B10 rescues / `0` regressions**, **`p_2s = 4.883e-4`** vs. `0/36` blind/shuf), while blind **`CrossCheck` *(B4/B9)*** hit **`11/36 (30.56%) = 100.0%` Oracle** (`p_2s = 9.766e-4`) and locked the trigger-gating rule in §5.A above!
3. **Tier 3 — `Hippo-v3` Scattered `8×2k` Micro-Bricks + `L3` Concept Map:** When relevant clues are scattered across dozens of distant files or VRAM working-set slots are saturated, `Hippo-v3` (`margin_mode="top_m_vs_median"` + Löwdin `jepa_gdn_ortho_sym_norm`, `65.62%` Prospective v2 vs. `62.50%` Dense-RAG at `-86.89%` query prefill) + `0%`-VRAM `L3` Concept Maps provide a bounded-memory fallback.

#### D. Reasoning Control: Honest `Takens-H1` Persistent-Homology Kill & The `< 5 ms → 2.41 s` `Igor` Rescue Cascade + Blind Red-Teamer
Stopping silent `<think>` spirals **without** violating our `262,144` (`65,536` floor) output-allowance law yielded a textbook falsification and a live production cascade (`Tables 187 & 202`, [`kvlink/os_core/think_loop_guard.py`](../../../kvlink/os_core/think_loop_guard.py), [`kvlink/os_core/red_teamer.py`](../../../kvlink/os_core/red_teamer.py)):

1. **Honest `Takens-H1` Persistent-Homology `KILL` (0-D Fixed-Point Collapse vs. PCA Horseshoes, `Table 187`, `446` Real Traces):** Exact $\mathbb{F}_2$ Ripser cohomology confirmed that Takens delay ($k = 4$) unfolds synthetic 2-cycles (`6.5×`) and centroid drift suppresses synthetic helices (`352×`). **Yet on real `256k`-budget `<think>` spirals, short-period degenerate loops collapse the chunk cloud to a 0-D fixed point ($r_{\text{enc}} \to 0, H_1 \to 0$) while productive reasoning traces curved PCA horseshoes** — inverting `Takens-H1` **below chance (`0.3675–0.4412` AUROC)**, losing decisively to our `5.25 KiB` `v1` MLP (`0.9751` vs. `0.7673`, `p = 5.95e-10`), and adding **`+0.0000` ensemble lift (`p = 1.000`)** at `1,000×–10,000×` higher CPU cost!
2. **`< 5 ms` Zero-$H_1$ CPU Gate → `2.41 s` `Igor` Two-Stage Rescue Cascade (`Tables 187 & 202`):** Stripping $H_1$ left a logprob-free `< 5 ms` (`4.69 ms`/trace) **`rep8 + rec_diag_max + centroid_drift`** CPU gate achieving **`1.0000` AUROC (`8/8` TP, `0/67` FP, `Fisher p = 5.93e-11`) `229k` tokens before cutoff**! Cascading flagged traces into local **`Igor` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`: `399.85` mean / `442.58 tok/s` peak C1, `93.2%` `xgrammar` `json_schema` speed retention)** runs a structured non-destructive loop rescue in **`2.41 s` mean wall (`C1 low`, `0.9974` AUROC, `8/8` actionable rescues, `0` cutoffs)**!
3. **Blinded Pre-Launch Config Red-Teamer (`/check`, `red_teamer.py`, `Table 202 Part B`):** Running `Igor low`-effort as a clean-room blinded pre-launch config/diff red-teamer hit **`16/16 (100.0%)` (`8/8` exact trap pinpoints, `0/8 = 0.0%` FPR, `F1 = 1.0000`, `Fisher p = 0.000155`)** — beating `high`-effort (`15/16`, `12.5%` FPR) at **`3.8×` faster wall time** (`511.9 ms` live `/check` in `kvdeck chat`, paired with `tool_repair.py` edit-format & schema repair).
4. **Public `origin/main` Packaging & Portable Backend Verification (`b8c4dfd`):** Fresh empty-venv dogfooding against `pi 1.9.0` on live `Igor` (`3/3` coding pass) + two read-only Codex architecture/UX audits hardened **zero-dependency `pip install -e .`** onboarding (Two-Door [`README.md`](../../../README.md)), fail-closed `.kvcore/` `epistemic_visibility` (`state_snapshots.py`), resilient `OpenAIFallbackAdapter` streaming/model contracts (`adapters.py`), `api_key` redaction (`coding_ab.py`) + `run_swarm_fanout(..., model=...)` forwarding (`kernel.py`), and a clean portable headless REST/SSE/WS v1 blueprint separating future multi-UX frontends from legacy `studio/`! *(For `Igor`'s exact lossless `ZE β = 0.25` speculative decoding draft-lift breakthrough and its honest eager-Python CUDA-fusion gate, see [M09 §4.6](M09_lowlevel_kernels_and_arch.md).)*
5. **Self-Improving `$0.00` Local 4-Role Steering Council (`Steering-Bench v1+v2` `24/24 = 100%`), 2-Tier Anti-Collapse Recursive Policy Flywheel & `Prong B` Quantitative Orchestration Audit:** Turning hard-won lab skepticism into a reproducible agentic verification OS produced three quantitative meta-research laws:
   - **4-Role Steering Council (`Steering-Bench v1+v2` `24/24` `100.0%`, `p = 1.360e-6` + `5` Consecutive Real Prospective P0 Saves):** Running our generalized **4-Role Council** (`Falsifier-QA`, `First-Principles-Analogist`, `Product-Taste-Honesty`, `Tempo-Conductor`) on `$0.00` local `Igor` (`Muse-Glimmer-1.5-30B-NVFP4`, `C8` `448–464 tok/s`, strict `xgrammar` JSON schema, `0` cutoffs) hit `12/12` (`0/4` FPR, `7–0` blind dual-order shutout `p = 0.01562`) on retrospective `Steering-Bench v1`. On brand-new disjoint out-of-sample **`Steering-Bench v2`** (exact matched 4-call compute, `96/96` audited calls, `Cutoffs = 0`), role diversity lifted recall on the hardest `1/N_elem` Rayleigh dilution trap (`3/4` Council vs. `2/4` Generic), while the single clean false alarm exposed Chair aggregation asymmetry (`any_ge1` 1-of-4 P1 veto). Upgrading `synthesize_chair_verdict` to **`p0_veto_or_ge2` + unanimous `PIVOT` preservation** moved combined **`Steering-Bench v1 + v2` (`N = 24`: `16` traps + `8` clean) to `24/24 (100.0%, 0/8 FPR, Fisher p = 1.360e-6)`**, backed by **`5` consecutive real prospective pre-launch P0 saves** (RadixCache audio hash collision & Stage-2 zero-ckpt VRAM overrun `74.94 > 74.00 GiB`, `zoom_gate` silence-rate bug, `UnitRMS = 1.0` AST blow-up, Rayleigh `1/N_elem` dilution, and ComfyUI high-VRAM `uint8` LoRA patching + SM120 arity/reg-spill catches)!
   - **2-Tier Anti-Collapse Recursive Policy Flywheel (`policy_flywheel/`) & ArXiv-to-Flywheel Skeptical Consensus (`13/13 -W error`):** Closes the loop from live defects and cached research digests back into Council rules without prompt bloat or benchmark collapse: (i) **Tier 1 Watermarked Harvester** scans on-disk receipts (strictly excluding raw local audit traces) across an 8-bucket failure taxonomy, enforcing a **Unique-Fit Admission Filter** (`grounding == 1.0`, `marginal_recall > 0`, `orthogonality >= 0.45`) and a hard prompt-token ceiling (`<= 2,200` total / `<= 600` per role); (ii) **Cross-Family Peer Lift (`Igor <-> Qwen4`) & 3-Tier Complexity-Calibrated Ladder** gates edits asynchronously on a **`16/16` Gold-Zone `D2/D3` Hot Canary (`< 45 s` `C8`, `0 s` blocking friction)** with saturation retirement to Cold Archive + a permanent **Weekly Aha! Golden Moments Archive** (`0 s` daily friction); (iii) **Zero-Trust External Consult Firewall & Local ArXiv Skeptical Triage** quarantines unverified strategy claims and ingests local cached ArXiv digests (`40` papers → `11` `ADMIT_PROBE`, `10/11` unanimous cross-family consensus, `0` external scraping — immediately converting `arXiv:2610.39663` `AB-Attention` into a `< 15 min` SM120 falsification kill in [M09 §4.6](M09_lowlevel_kernels_and_arch.md)!); and (iv) **Tier-2 Meta-Reflector** emits fail-closed `FlywheelOrganizationProposal` artifacts strictly behind shadow A/B and immutable rollback snapshots.
   - **Cross-Family Peer-Judge Flywheel (`Steering-Bench v5 Real-Git`, `Retro-Aha! v1`, `2×2` Mutual `FML-v1.1` & `autonomous-lab-ops @ a0a830c`):** Stress-testing both local families head-to-head on `100%` real git commits (**`Steering-Bench v5 Real-Git`**, `N = 12`, breaking `100%` saturation on Igor at `5/6`) and zero-future-leakage historical capsules (**`Retro-Aha! v1`**, `12/12` linted) proved sharp behavioral role separation:
     - **`Igor` (`Muse-Glimmer-1.5-30B-NVFP4`) = `calibrated_chair`** (`0/6` clean FP, `5/6` recall, `11/12 = 91.7%` acc, `MeanGen = 1,116`), whereas **`Qwen4` (`WARMIND-Qwen4-35B-A3B-DUO`, `prompt_json` bypassing Flare's `json_schema` `</think>` token-`248069` abort) = `ultra_hawk_red_teamer`** (`6/6 = 100%` recall on BOTH benchmarks, `0/6` clean specificity — must NEVER auto-block, ideal as non-blocking triage behind Igor!). Their union achieved **`12/12 (100.0%)` recall** (`RealityOnly = 0`), including Qwen4's **cold `42,945`-token first-principles `YaRN` wavelength derivation** on `RA-CASE-05` (`MaxGen = 47,832 / 42,945`, `Cutoffs = 0` — directly proving why `64k/256k` ceilings are non-negotiable!), and **caught & fixed `9` real latent bugs in our own live production repos** (`5` by Igor fixed in `KVLink @ a6eddd8` + `4` brand-new line-verified bugs by Qwen4 fixed in `KVLink @ 7172a46` and `ComfyUI-MAINodes @ 1c70419`)!
     - **`FML-v1.1` `2×2` Blind Mutual Grading (`90.06` vs. `89.75` Parity) & `autonomous-lab-ops @ a0a830c` (`22/22 -W error`):** On 8 leak-free frontier systems exams (`0.00` oracle gap on both families; `Qwen4` `MaxGen = 61,728` / `MeanGen = 46,007`, `Cutoffs = 0`), full `2×2` blind cross-family grading (`Qwen4` essays: `92.62` self / `87.50` Igor cross → **`90.06`** mean; `Igor` essays: `88.50` self / `91.00` Qwen4 cross → **`89.75`** mean; `r = 0.907` Igor-on-Qwen4) confirmed near-exact parity while surfacing grader specialization. All reboot-resilient operations (peer-judge ledger, behavioral fingerprinting, zero-future-leakage `Retro-Aha!` linter, clean-case calibration floor, and `PrefixCacheBackend ↔ ProgrammableKVBackend` seam) are packaged cleanly in **`autonomous-lab-ops @ a0a830c`** (`22/22 -W error`).
     - **`Tables 221-Pilot..221o` (`Epistemic Time-Machine` `dpo_v7` `249` Pairs), `Table 223b` (Atomic Checklists), `Table 225b` (`94.44%` `$0.00` Local Union), `Table 227` (Flywheel v6 LIVE `16/16`), `Table 228b` (`Retro-Aha! v2` `85.4/100`), `KG-44` & `Table 231` (`942` Concepts):** Scaling zero-hindsight reasoning distillation, local self-sufficiency, and cross-family knowledge synthesis produced six verified receipts (strictly keeping raw traces and `.dpo_private/` local and private):
       - **Epistemic Time-Machine (`etm validate-dpo`, `Tables 221-Pilot..221o` → `dpo_v12`):** Empirically proved *Lost-in-Rounding* (`OR = 19.32–35.37`), showed strict monotonic `5–7×` compression cures hindsight leaks (`2/2 → 0/2`), verified **`@40%` `2.03×` on-policy token cut** on `Qwen4-35B-A3B` (`Cutoffs = 0`), scaled through `dpo_v7` (`249` pairs) to **`dpo_v12 = 419` 2-family certified zero-slip ETM pairs** passing `etm validate-dpo`;
       - **`Table 223b` (`FML-v1.2` Inspectable Atomic Checklists, `12/12` Scenarios):** Replacing holistic 100-pt grading with `6–10` inspectable atomic binary checks + fail-closed `zero_credit_trap` overrides tightened defective-submission scores by **`-17.42 pts`** (`52.92 → 35.50/100`, exact paired sign-flip **`p = 0.0088`**), lifted trap recall by **`+28.21 pp`** (`58.97% → 87.18%`), and raised blind-sanitized clean golds to **`98.75/100`** (`0/12` false rejections `< 85`);
       - **`Tables 225b–225f` (`$0.00` Local 2-Family Self-Sufficiency), `Tables 241/241b` (Pre-Push Audits), `Table 227` (Flywheel v6 `16/16`) & `Table 228b` (`Retro-Aha! v2` `85.4/100`):** Pairing `$0.00` local `Igor 30B` + `Qwen4 35B-A3B` (`C8`, `Cutoffs = 0`) reached **`94.44%` (`68/72` atomic checks)** on `Table 225b` and scaled across **`Tables 225c/d/e/f`** to **`Igor 16/16` in `36.7 s`** and **`14/16` multi-file in `24.8 s`**, powering **`Tables 241 / 241b` pre-push P1 audits**; **Flywheel v6 (`Table 227`)** earned **`PROMOTE_TO_LIVE_COUNCIL`** at **`16/16 (100.0%)` verdict & zero-credit trap safe rate** (`MeanGen = 1,006`, `Cutoffs = 0`); and **`Retro-Aha! v2` (`Table 228b`)** achieved **`12/12 (100%)` recall** (`0` traps) with a **2-family union atomic score of `85.4/100`** (`61/72` checks, beating `Igor 80.8` and `Qwen4 79.6`);
       - **`Table 222f` (`KG-44` `44/44` Consensus), `Table 231` (`KG-v2` `942` Concepts), `P23` Local-First Research Flywheel (`124,842` Papers, `T233/b/c` `7/7` Unanimous) & Real-Contract CPU Fixtures (`KVLink @ 2de837d`):** Cross-family 2-lens forensic auditing reached **`44/44` consensus cards (`0` errors, `lab-ops validate-literature --require-consensus` EXIT 0)**, while **`Table 231`** built an open-vocabulary weighted concept graph of **`942` canonical atomic concepts** and **`969` weighted edges** (`18` new invisible cross-paper bridges). Scaling up in **`P23` `KG-v2` (`embeddinggemma-2`)** embedded **`124,842` 2026 papers (`263.5 s`)**, hit **`72/170` (`42.35%`) Structural-Hole scout hit rate**, ran a `429`-paper `0600` `arxiv_flywheel_ledger.jsonl` ROI Bubble-Up Gate (**`18` `BUBBLE_NEON_NOW`**), and executed **`$0.00` Local-First Timeline Synthesis + Blind 2-Family (`Qwen4 × Igor`) Red-Team (`T233/b/c`)** with **`7/7` unanimous consensus** — alongside **`KVLink @ 2de837d`** enforcing **Dylan's Real-Contract CPU Fixture & Zero-GPU Pipeline Testing Law** ([`tests/fixtures/kvlink_real_contract_fixtures.py`](../../../tests/fixtures/kvlink_real_contract_fixtures.py), `< 2 s` CPU `-W error`), Studio v2 `32/32` SDK parity (`Studio v1` untouched), and `T241/241b` pre-push fixes!
   - **Anti-Hagiography Denominator (`84.6%` Adversarial QA ROI), `Prong B` Quantitative Orchestration (`3.13×` Speedup, `>= 38.75` GPU-Hrs Saved) & `30`-Sec Pre-Merge Gate:** Auditing `52` initiatives and `64.32` wall-hours (`332` direct subagents, `24,291` tool calls) proved **Adversarial Falsification & Multimodal QA (`84.6%`)** is the #1 net-productive steering move (`11.5%` friction denominator honestly logged), measured **`3.13×` active wall-clock speedup** (`201.06` active subagent-hrs in `64.32` wall-hrs, **`99.70%` clean handbacks**, **`96.56%` Night-3 `3+`-GPU overlap**), and quantified **`>= 38.75` conservative GPU-hours saved (`22.7%` of active GPU time)** via `0`-GPU CPU pre-flight tests (`53.1%` of pytest failures caught on CPU), direct media inspection, and `30`-second pre-merge diff/invariant gates!

---

## Beat 2 · Hands-On Interactive Permutation Notebook

Open and run **[`notebooks/M11_execution_loops_and_harnesses.ipynb`](../notebooks/M11_execution_loops_and_harnesses.ipynb)** (`<5s` on CPU in `SCALE="cpu_fast"`, zero GPU & zero `torch`). You will run 4 concrete experiments grounded in real `kvlink` production helpers:

1. **Experiment 1 (False-Spec Seduction Simulator):** Sweep self-authored probe spec alignment `p_spec ∈ {0.40, 0.60, 0.80, 0.95}` vs. zero-leakage pre-patch repo test suites (`1.0` oracle precision) — reproducing `DWS-30`'s net accuracy drop despite high probe discrimination vs. `EXEC-LOOP-16`'s recovery!
2. **Experiment 2 (`<patch>` Delimiters vs. Bare-Path Envelopes + `R4` Fallback):** Stress-test realistic noisy LLM outputs (fences, echoed placeholders, prose preambles) comparing bare-path vs. `<patch>...</patch>` strict extraction and verifying `R4` fallback monotonicity.
3. **Experiment 3 (C8 Double-`</think>` Isolation & Lazy Tokenizer RAM Budget):** Simulate an 8-lane C8 wave with 1 injected `marker_count_2` ticket (proving `7/8` clean delivery + durable raw capture) and sweep eager vs. lazy tokenizer memory against a `28 GiB` cgroup with `19.1 GiB` RAM-PLE.
4. **Experiment 4 (Live Anti-Sandbagging Audit — real `kvlink` imports!):** Call `build_flare_cli_args(CONFIG_PRESETS["blackforge_flare_c8_fast"])`, `format_head_tail()`, `_sanitize_brick_body_text_with_count()`, and `enforce_thinking_max_tokens()` — proving head-only clipping destroys a pytest failure tail while `format_head_tail()` saves it, and verifying every production flag!

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Connections & Research Threads
- **Execution-Feedback + KV-OS Coherency Fusion:** Combine `M10`'s `FootprintMemoizedTestRunner` with `M11`'s `EXEC-LOOP` Docker verifier so Round 2 only re-runs repo tests whose dynamic footprint intersects the model's `<patch>` diff — cutting sandbox latency by `3×–10×` without losing a single regression check.
- **Structured Diagnostic Tagging in Human-in-the-Loop A/B (`kvlink/studio/coding_ab.py`):** Notice the 12 `DIAGNOSTIC_TAGS` (`KV Reuse Win`, `AST Slice Win`, `Bash Stale Catch`, `Overthinking / Loop`, `DPO / Loop Breaker Win`, `Tool Format Issue`, etc.) — turning qualitative dogfooding sessions into structured Markdown lab notes that directly feed new regression tests!
- **Glue DPO + Loop Breaker Co-Design (`peft_v4_nomoe @ 0.35`):** Pairing attention-only Glue DPO LoRA with the `5.25 KiB` Loop Detector/Breaker stops overthinking spirals *without* lowering the `262,144` output allowance.

### Mini-16-Mode Check (Pause Before Proceeding!)
1. **Counterfactual:** In `DWS-30`, `23/30` self-authored probes cleanly separated candidate patches in Docker, yet final pass rate *fell* from `20/30` to `18/30`. Why is "probe discrimination rate" a dangerous proxy metric, and what must you pair it with?
2. **Adversarial Near-Match:** A teammate switches an agent's `pytest` stdout truncation from `format_head_tail(text, max_chars=4000, head_ratio=0.35)` to `text[:4000]` "to keep the top summary." On a 150-test Django suite with 1 failing test at the bottom, what happens to Round-2 repair accuracy?
3. **Inversion (How Could a C8 Benchmark Pass Accuracy Yet Hide a `4×` Systems Bug?):** Suppose a newly refactored benchmark runner matches `75.0%` exact accuracy with `0` cutoffs, but wall time jumps `3.8×`. Name the **three Flare CLI / adapter flags** you check first inside `config_registry.py` and `adapters.py`.
