# Module 0 (`M00`) — Measurement Hygiene & The Anti-Sandbagging Contract

> **Unifying Law:** **L1 · Honest Measurement** — *A metric without cold controls, full output ceilings, and adversarial placebos lies.*
> **Prerequisites:** Basic Python + running an LLM API call. Reference primers: [APPENDIX_MATH_PRIMER.md](../APPENDIX_MATH_PRIMER.md) · [APPENDIX_SYSTEMS_AND_HARDWARE.md](../APPENDIX_SYSTEMS_AND_HARDWARE.md).
> **Interactive Lab:** [notebooks/M00_measurement_hygiene.ipynb](../notebooks/M00_measurement_hygiene.ipynb) (`<5s` CPU / `SCALE` toggle).

---

## Beat 1 — Core Text: Why Benchmarks Lie Before Your Model Even Fails

Most wasted GPU weeks in long-context and KV-cache research do not come from bad ideas. They come from **measurement bugs that silently sandbag the baseline or flatter the treatment** — turning a real bug into a fake `+10pp` win, or killing a working architecture because of an accidental ceiling.

Before touching KV geometry (`M01`) or CUDA composition (`M02`), KVDeck enforces a **fail-closed measurement contract**. Every benchmark run must survive five concrete failure modes.

### 1. Failure Mode #1: Reasoning-Model Ceiling Starvation (`4k / 8k / 32k` Caps)

Thinking models (`Qwen4-35B-A3B`, `DeepSeek`, etc.) do not have Gaussian output lengths — they have **heavy-tailed** thinking distributions. Easy items close `</think>` in `1,500` tokens; hard multi-hop repo or math items legitimately spend `40,000–90,000` tokens before emitting the final 20-token answer.

If you cap `max_tokens` at `4096`, `8192`, or even `32768` ("just for a fast bench"), you right-censor the exact hard problems where memory methods diverge. Worse: if your treatment happens to think slightly shorter than the baseline, a `32k` cap **fabricates an accuracy win out of thin air** purely by cutting off the baseline mid-`<think>`!

**Real Code Anchor — Fail-Closed Output Policy:**
In `journal_backup/output_policy.py` (lab harness) and [kvlink/studio/config_registry.py](../../../kvlink/studio/config_registry.py#L139-L149):
- **Default allowance:** `HIGH_OUTPUT = 262_144` (`256k` tokens) across all runners, servers, and presets.
- **Hard legacy floor:** `MIN_OUTPUT = 65_536` (`64k` tokens) — `RuntimeConfigStore.update({"default_max_tokens": 32768})` raises `ValueError` immediately (verified in [tests/test_audit_sandbag_fixes.py](../../../tests/test_audit_sandbag_fixes.py#L119-L121)).
- **Context sizing invariant:** Before admission, `output_policy.validate()` verifies:
  $$n_{\text{ctx}} \;\ge\; L_{\text{prompt}} + M_{\text{allow}}, \qquad M_{\text{backend}} \;\ge\; M_{\text{allow}},$$
  rejects any nested `reasoning_budget` / `budget_tokens` side-cap, rejects `enable_thinking: false`, and uses `json.loads(..., object_pairs_hook=unique)` in `check_wire()` to reject duplicate JSON keys on the wire!
- **Mandatory Telemetry (`check_summary()`):** Every benchmark summary MUST report **`MeanGen`**, **`MaxGen`**, and **`Cutoffs`** (`closed_think == False` / ceiling hits) alongside accuracy. Any summary missing these three numbers is non-compliant.

> **Important:** `262,144` is an **output allowance**, not a generation target. A clean task that needs `2,400` tokens stops at `2,400` tokens; the ceiling only guarantees that a `75,000`-token proof is never decapitated. **Live Standing-Order Proof:** On zero-future-leakage `Retro-Aha! v1` (`M11`), `Qwen4` derived the exact `YaRN-in-Time` wavelength cutoff cold from first principles in **`42,945` tokens** (`MaxGen = 47,832` in `Steering-Bench v5`), and on blind `FML-v1.1` frontier systems exams it used **`23,140–61,728` tokens (`MeanGen = 46,007`, `Cutoffs = 0`)** — a `32k` cap would have amputated **`7/8` (`87.5%`)** of those derivations!

### 2. Failure Mode #2: Warm Prefix-Cache Contamination (`cached_tokens > 0`)

Modern inference servers silently reuse KV blocks across back-to-back requests sharing a prefix. If you run Treatment after Baseline (or run multiple questions against the same document without flushing), `cached_tokens > 0` turns a `128k` cold prefill into a `50 ms` warm hit — fabricating a fake `15×` TTFT speedup or distorting latency comparisons.

**KVDeck Rule:**
- Benchmark presets set `prefix_cache_memory_gb = 0` and `prefix_cache_disk_max_write_gb_per_day = 0` ([config_registry.py](../../../kvlink/studio/config_registry.py#L600-L601)).
- Cold baselines assert **`cached_tokens == 0`** on every single item. Wave 8 explicitly rejected and re-ran contaminated warm-cache measurements rather than publishing tainted numbers.

### 3. Failure Mode #3: Silent Prompt / Context Truncation

String slicing like `summary[:18000]` hidden inside a prompt builder looks harmless in unit tests on 500-token fixtures — and silently amputates evidence on real 100k-token repositories.

**Real Lab Receipt:** On `27×3` LongBench Code, a buried `[:18000]` character slice silently clipped Active-KV `L3` summaries. Removing that single silent truncation immediately lifted `L3` accuracy by **`+8.64pp`** (`69.14% > 65.43%` Cold Flat at `0%` `.kvb` VRAM — see `M04`!). In production (`kvlink/studio/auto_router.py`), `IngestPlan.l3_uncapped = True` makes uncapped delivery an explicit audited field.

### 4. Failure Mode #4: Sample-Unit Inflation (`N × R` Repeated Seeds)

Suppose you evaluate `N = 16` benchmark tasks across `R = 3` random seeds (`48` total generations). A classic statistical bug is treating those `48` runs as `48` independent Bernoulli trials in a McNemar test.

Why that breaks: the 3 seeds on Task #7 share the **same document, same question, and same failure geometry**. If Task #7 and Task #12 both flip `0 → 1` across all 3 seeds (just `2` independent tasks!), naive pooled McNemar sees `(b=6, c=0)` and reports:
$$p_{\text{pooled}} = 2 \cdot 2^{-6} = \mathbf{0.03125} < 0.05 \quad (\text{FALSE POSITIVE!})$$
whereas the true independent task-level McNemar sees `(b=2, c=0)`:
$$p_{\text{task}} = 2 \cdot 2^{-2} = \mathbf{0.5000} \quad (\text{pure noise!}).$$

**KVDeck Rule (Minimal Exact Math):**
- For binary single-seed paired evaluations over $N$ independent tasks, compute **exact two-sided McNemar** on discordant task counts $(b, c)$ (implemented in [`_common.exact_mcnemar_two_sided`](../notebooks/_common.py#L50-L57)):
  $$p = \min\!\left(1,\; 2 \sum_{i=0}^{\min(b, c)} \binom{b+c}{i} 2^{-(b+c)}\right).$$
- For multi-seed paired evaluations ($R$ seeds per task), aggregate to per-task mean differences $\bar{d}_i = \frac{1}{R}\sum_{r=1}^R (y_{i,r}^{(B)} - y_{i,r}^{(A)})$ for $i = 1, \dots, N$, and resample **tasks** (clusters) with replacement via **task-cluster bootstrap** (see [APPENDIX_MATH_PRIMER.md §6](../APPENDIX_MATH_PRIMER.md#6-exact-mcnemar-test--task-cluster-bootstrap)). Never inflate $N$ with repeated seeds!

### 5. Failure Mode #5: Missing Adversarial Placebos & Confound Controls

Even with clean caps, cold caches, and valid $p$-values, a treatment can still win for the **wrong reason**:
- **Thinking-Length Confound (`flat_matched_effort`):** What if a KV method only looks better because its prompt framing nudges the model to think longer? In our lab audit, running a matched-effort flat control (`flat_matched_effort`) dropped a suspected confound (`9/16 → 8/16`), refuting the thinking-length explanation and isolating the real memory effect.
- **Shuffled-Prefix Placebo (`M06`):** In `CacheBridge X2`, adding a receiver LoRA without a `shuffled+LoRA` control hides **defensive gating** (the LoRA learns to ignore noisy KV, faking `~67%` of the apparent KL gain!).
- **Length-Matched Edit Pairs (`M05`):** Without `0.0%` token-diff length-matched pairs, neural state-norm surprise (`VoE-CoW`) looks plausible — length-matched pairs immediately exposed its true `0.22–0.58` AUROC and triggered an honest kill-switch!
- **Hard Rule `#8` — Direct Neural Audio Anti-Cheat & Counterfactual Protocol Hygiene (`M06` / `M10`):** Any cross-modal neural hearing (`PlatoEar`) or Direct Neural Audio full-duplex voice claim MUST ship both a runtime + AST anti-cheat receipt ([`kvlink/chimera/flare_audio_bridge.py`](../../../kvlink/chimera/flare_audio_bridge.py): `whisper_imported=False`, `asr_calls=0`, `caller_transcript_passed_to_llm=False`, `audio_bytes_sent_to_31b=0`, `gate0_base_kv_max_kl=0.00000000`) and paired `slot_zero` + `shuffled_audio` negative controls — **never** pass a cascaded `ASR/Whisper -> LLM -> TTS` pipeline off as neural audio fusion! Likewise, for paralinguistic / prosody claims, always report **both** comparative pairwise and strict **pointwise** identical-transcript accuracy to detect **`arXiv:2608.06718` Protocol Collapse** (`66.7%` pairwise collapsing to `50.0%` pointwise before real-human `Expresso` Causal-PMI `JELAR v4` cured it to `76.04%` pointwise / `85.42%` pairwise!).
- **Fail-Closed Invalid-Brick Unmount & Roofline-Honesty Controls (`M01` / `M09` / `M11`):** Never zero-fill a rejected, tampered, or wrong-key global KV brick — `K = 0` tokens create a uniform `exp(0) = 1` softmax attention sink that silently degrades concurrent Vision (`12/12 → 8/12`) and Audio (`10/12 → 5/12`) organs. Always **fail-closed unmount (`seq_len = 0`)** via [`kvlink/studio/brick_mount_guard.py`](../../../kvlink/studio/brick_mount_guard.py). Likewise, always preserve honest negative kills and caveats alongside wins: persistent homology (`Takens-H1`) inverted below chance (`0.3675–0.4412` AUROC) on real `256k` `<think>` spirals due to **0-D fixed-point collapse** (`M11`); naive zero-Hessian `E8 ∩ E2M1` DiT PTQ trailed `NVFP4` before Hessian-compensated `H-SVD + 8D-LDLQ` (`6.25 GB`, `2.45 bpw`, zero training) beat `11.42 GB` `NVFP4` on the 3-scene benchmark (with strictly disjoint WAY-OOD generalization under live test, `M08`/`M09`); and exact lossless `ZE (β = 0.25)` (`+12.4%` / `+18.3%` reasoning accepted draft lift, `TVD < 1e-12`) stays gated on CUDA/Triton kernel fusion (`0.950×` eager Python, `M09`).
- **Prompt-Side `<think>\n` Delimiter Trap, `val_nll` Checkpoint Selection & `2×2` Factor Isolation (`M04` / `M06` / `M08`):** Three subtle harness traps caught on live runs are now permanent standing rules: (1) **Prompt-opened `<think>\n`:** When a model's chat template opens `<think>\n` on the *prompt* side (Qwen4), completions emit only a lone closing `</think>` — naive regexes looking for `<think>...</think>` caused `ThinkLoop` to fire `0` checks in `Protocol B v5` and artificially depressed `Thinking: On` QA (`55%` vs. `85%`) until `strip_think_block` handled lone `</think>` via `rsplit("</think>", 1)[-1]` (and `to=self<|message|>...<|eom|>` for `Muse-Glimmer`); (2) **Never let a noisy single-token FPR proxy override monotonic `val_nll`:** In `PlatoEar v6` Qwen4, a noisy single-pass `[NO_REPLY]` first-logit proxy exported Step 300 (`val_nll = 0.848`) instead of Step 650 (`0.765`), leaving `-4.23 pts` T168 WER on the table until `val_nll` selection was restored; and (3) **Complete the `2×2` matrix before blaming a kernel:** Isolating `W4A4` vs. `W4A16` × `Alpha v0.2` vs. single-step QAD (`M08`) falsified both coupled assumptions — proving `48`-trajectory single-step QAD overfit OOD layout while untouched `Alpha v0.2` holds its lead (`0.699` DINO / `0.878` CLIP at `2.12×` live SM120 `W4A4`).
- **Mechanistic Falsification, Serving-vs-Training Parity, Single-Pass Variance Honesty & Cross-Family Audits (`M06` / `M08` / `M09` / `M11`):** Five additional measurement-hygiene laws emerged directly from live runs: (1) **Falsify intuitive failure stories with ROI measurements before engineering a cure:** On `MiniMax-H3` `2D Anime` quantization, measuring post-`RHT-256` FP4 activation error across disjoint ROIs (`Crane 9.470% / Mech 9.466% / Sky 9.467%`) falsified "differential activation outlier clipping" to 3 significant figures and steered us straight to `Rival B` High-$\sigma$ Topology Bifurcation + `B48–B49` Velocity Lens cliff (`M08`), while `W4A16` layer attribution (`99.6%` of `W4A8` MSE in `W4` weights) immediately canceled a 6–8 GPU-hr calibration in favor of zero-training `9.14 GB` surgical `INT8` (`M09`); (2) **Separate model-capacity hypotheses from normalization/saturation & serving-gain bugs:** Inspecting exact trajectories exposed BF16/`UnitRMS` `ast_gate` saturation at `0.018311` (`M06`), and auditing live audio serving exposed an uncapped **`15×` sidecar AGC** collapsing raw distant-TV loudness separation from **`AUROC 1.0000 → 0.4583`** (`M06`); (3) **Distinguish expectation unbiasedness from single-pass variance:** Horvitz-Thompson `1/p_B` reweighting in `AB-Attention` (`arXiv:2610.39663`) is mathematically unbiased in 64-seed expectation yet loses **`-5.28` to `-5.89 dB`** in single-pass DiT inference (`+8.3–8.6 dB` MC variance tax) against deterministic zero-variance `Spark-Reweight` (`M09`); (4) **Hold aggregation rules constant in A/B benchmarks & quarantine external strategy claims:** Upgrading Chair aggregation to `p0_veto_or_ge2` lifted `Steering-Bench v1+v2` to **`24/24 = 100% (p = 1.36e-6)`**, while our `external_consult_firewall` admits only falsifiable technical hypotheses verified locally (`M11`); and (5) **Cross-family peer grading & zero-future-leakage replay:** Pairing calibrated `Igor` Chair (`0%` clean FP) with ultra-hawk `Qwen4` Red-Teamer hit **`12/12 (100%)` union recall** across `Steering-Bench v5 Real-Git` + `Retro-Aha! v1` (catching & fixing **9 real live repo bugs**!) and confirmed **`90.06` vs. `89.75`** `2×2` blind mutual parity on `FML-v1.1` (`M11`).
- **Clean-Room Attribution & Concurrent-Work Hygiene ([`docs/CONVERGENCE_AND_ATTRIBUTION.md`](../../CONVERGENCE_AND_ATTRIBUTION.md)):** Maintain an auditable, timestamped record of independent parallel convergence (such as `arXiv:2612.27098` *Skydive Duo* alongside `Project Chimera` / `PlatoEar`) and enforce a strict one-way **clean-room license firewall** whenever studying copyleft (`AGPL-3.0`) or non-commercial (`CC-BY-NC`) projects: zero copied code, schemas, or assets — concepts only, with explicit attribution (e.g., Track-A `CC0/CC-BY/BSD-3-Clause/Apache-2.0` audio/video firewall).

### 6. Durable Local Raw Capture (Audit Trail Without Trace Leakage)

Every local KVDeck benchmark preserves **100% of generated tokens** (including all `<think>...</think>` reasoning text and token IDs) durably on local disk *before* any answer extraction or scoring runs (`8,393+` verified local audits).
- A digest, token count, or final extracted letter alone is **insufficient** — if a grader regex bug or reasoning-loop anomaly shows up two weeks later, you must be able to inspect the exact original wire response.
- **Strict isolation:** Captured thinking traces stay local for audit/debugging only — never publish traces or feed raw thinking traces into grading or downstream synthesis.

---

### Systems Sidebar: Why C8 Concurrent Waves & Thermal Telemetry Hygiene Matter

A common newcomer question: *"Why can't I just send requests one by one (`C1`) in a Python `for` loop if I'm only measuring accuracy?"*

1. **Throughput & Real Serving Parity (`C8` Minimum):** On a `96 GiB` Blackwell GPU with `MTP=7`, a serial `C1` loop leaves tensor cores starving and takes `6–8×` longer wall-clock — tempting engineers to cut `max_tokens` or shrink `N`! KVDeck's standing benchmark policy sets **C8 (`>= 8` distinct problems in flight)** as the minimum concurrency, with isolated inputs, isolated billing/charges, and isolated local captures. You **drain the entire batch and reconcile every ticket** before releasing answers or advancing. Importantly, distinguish **measured overlap** (actual concurrent in-flight slots) from configured `--max-concurrency 8` or CPU `OMP_NUM_THREADS=8`: a serial sender pointing at a C8 server is still a `C1` run!
2. **Thread & Memory Safety:** Never let CPU pre/post-processing starve the host or crash EPYC (`OMP_NUM_THREADS=8`, `MemAvailable >= 14 GiB`, `slot_broker.py wrap`; see [APPENDIX_SYSTEMS_AND_HARDWARE.md](../APPENDIX_SYSTEMS_AND_HARDWARE.md)).
3. **Thermal Telemetry Hygiene:** Always record GPU temperatures as **telemetry** and report real hardware/driver warnings — **never invent arbitrary client-side temperature cutoffs, sleeps, throttles, or aborts** (a datasheet number like `92°C` is not a project-wide client cutoff). Leave hardware, firmware, driver, and broker protections in force unless an explicit operator safety policy states otherwise.

---

### Real Lab Receipts (Wins & Honest Catches)

| Audit / Experiment | Type | Quantitative Receipt | Lesson Enforced |
|---|---|---|---|
| **Silent `[:18000]` L3 Truncation Bug** | Bug Caught & Fixed | **`+8.64pp`** recovered on `27×3` Code (`69.14% > 65.43%` Flat) | Never silently slice prompts; enforce `l3_uncapped=True` |
| **`flat_matched_effort` Control** | Confound Refuted | **`9/16 → 8/16`** refuted thinking-length confound | Always match reasoning effort before crediting memory |
| **Wave 8 Warm-Cache Rejection** | Contaminated Run Killed | Rejected `cached_tokens > 0` & re-ran cold (`cached_tokens == 0`) | Gate every cold baseline on `cached_tokens == 0` |
| **Output Policy & Config Registry** | Automated Guardrail | `262,144` default / `65,536` hard floor (`32768` raises `ValueError`) | Fail-closed preflight in `output_policy.py` & `config_registry.py` |
| **Local Raw Audit Trail** | Durable Verification | `8,393+` verified local raw captures (full thinking + token IDs) | Never discard raw responses before scoring |
| **Zero-Fill Sink, Serving Parity, Single-Pass Variance & Cross-Family Flywheel** | Security + Falsification | Fail-closed unmount (`seq_len = 0`); `Protocol B v6` Full `N=48` double-seed `KEEP` (`+22.92 pp` patch apply `p = 0.00342`, `ThinkLoop 89.8%`); `15×` AGC `AUROC 1.000 → 0.458`; `AB-Attention` single-pass MC `KILL` (`-5.9 dB`); `W4A16` attribution (`99.6%` MSE → `9.14 GB` surgical `INT8`); Cross-Family Peer-Judge **`12/12` union recall** (`9` real live repo bugs fixed, `42.9k`-tok cold `YaRN` proof, `2×2` `FML-v1.1` `90.06 vs 89.75`) | Unmount invalid bricks (`brick_mount_guard.py`); audit serving-vs-training gain & single-pass variance; enforce `64k/256k` ceiling, Chair aggregation parity, zero-future-leakage `Retro-Aha!` replay, Zero-Trust External Consult Firewall & clean-room attribution ([`CONVERGENCE_AND_ATTRIBUTION.md`](../../CONVERGENCE_AND_ATTRIBUTION.md)) |
| **Standing Rule `#9` (`Table 219t` Honest Kill) & Inspectable Atomic Verification (`Tables 221-Pilot/b/c/d/e/f/g` + `223b`)** | Baseline Hygiene + Verifier Calibration | Kijai live Stock-Core `comfy_kitchen` Video VAE beat our standalone node **`1.37×–2.00×`** → standalone VAE scrapped & removed (`ComfyUI-MAINodes @ 731852a`); *Lost-in-Rounding* `OR = 19.32–35.37`, strict monotonic `5–7×` curing hindsight leaks `2/2 → 0/2`, `@40%` `2.03×` on-policy cut, **`51` zero-slip pairs** passing `etm validate-dpo`; **`Table 223b` `FML-v1.2` Atomic Checklists**: **`-17.42 pts`** tighter on injected defects (`p = 0.0088`), **`+28.21 pp` trap recall**, **`98.75/100` clean golds** | Always benchmark ComfyUI against live Stock-Core `INT8 ConvRot (20.97 GB)` + Kijai stock `comfy_kitchen` VAE + built-in `comfy_kitchen_int8` / `comfy_kitchen_spark` (NEVER FP16/BF16); replace holistic 100-pt rubrics with inspectable atomic binary checklists + fail-closed zero-credit traps; enforce zero-hindsight chronological splits on CoT distillation |
| **Goodhart Proxy Traps, Hardware-Tier Honesty & Local Union Verification (`P04`, `Table 214` Step-2 v1, `T221o`, `T225b`, `T227`, `T228b`, `KG-44`, `T231`)** | Proxy Audit + Tier Scoping | `Table 214` Step-2 v1 (`18.20 MiB`) cleared `-55.7/-56.0%` MSE & `hold==1` `0.00000000` yet direct-eyes inspection caught a **`4×` penguin Goodhart strobe trap** on real VAE decodes (now being fixed in `P13b` v2); **`P04 GuardedSpark`** separated consumer `6/8/12 GB --lowvram` wins (`1.11×–1.17×`) from large-card `GuardedSpark` parity (`1.00×` 25% / `1.07×` 15%; `1.75×–1.92×` vs INT8+SDPA); **`T225b`** `$0.00` Local Union **`94.44%`** (`68/72` checks, `Cutoffs=0`), **`T227`** Flywheel v6 **`16/16` (`100%`)**, **`T228b`** `Retro-Aha! v2` Union **`85.4/100`** (`12/12`), **`T221o`** **`249` zero-slip `dpo_v7` pairs (`24.5%` ASF)**, **`KG-44`** `44/44` consensus & **`T231`** **`942` open-vocab concepts** | Never ship on latent MSE/PSNR alone without direct-eyes decoded media checks; always scope speedups by exact hardware tier (consumer `--lowvram` vs. large-VRAM); require cross-family consensus & zero-slip audits before scaling DPO or KG edges |
| **Multimodal Direct-Ears/Eyes Reopens, SM120 Metrology & Blind Red-Team (`T214e`, `Alpha v0.5-AWR`, `T219` P11, `T230`, `T219ao–ax`, `T233/b/c`)** | Honest Holds + Silicon Metrology | **`T214e`** 2-stage DeRoPE fixed `4f_staircase` (`1.0792×` PASS) yet direct contact-sheet inspection caught a **`9.57×` `p90/p50` anime-on-twos burst-jam** (under `T214f` fix); **`Alpha v0.5-AWR`** honestly held **`HOLD/MIXED`** on the live audio floor; **`Table 219` `PlatoMouth`** honestly reopened at **P11** after catching `sarcastic`/`whisper` EOS static (moving to real shadow-tapped Igor hidden states); **`Table 230`** `100.00%` (`59/59`) MoLoRA keeps open-ended generation **`T230b` pending**; **SM120 Architectural Split (`cc=12.0`)** confirmed NO `sm_100` `tcgen05` TMEM + CUDA-graph `R_ws` metrology; **`T233/b/c`** `$0.00` Local-First Blind 2-Family (`Qwen4 × Igor`) Red-Team hit **`7/7` unanimous consensus** | Reopen immediately when real decoded `.wav`/`.mp4` inspection catches EOS static, burst-jams, or audio-floor regressions; never conflate `sm_100` TMEM specs with SM120 (`cc=12.0`) silicon; separate held-out classification (`T230`) from pending open-ended generation (`T230b`) |

**Code Anchors:** `journal_backup/output_policy.py` (lab harness) · `workstreams/canary_c8.py` (lab harness) · [kvlink/studio/config_registry.py](../../../kvlink/studio/config_registry.py) · [kvlink/studio/brick_mount_guard.py](../../../kvlink/studio/brick_mount_guard.py) · [docs/CONVERGENCE_AND_ATTRIBUTION.md](../../CONVERGENCE_AND_ATTRIBUTION.md) · [tests/test_audit_sandbag_fixes.py](../../../tests/test_audit_sandbag_fixes.py)

---

## Beat 2 — Interactive Permutation Lab

Open and run **[`notebooks/M00_measurement_hygiene.ipynb`](../notebooks/M00_measurement_hygiene.ipynb)** (`<5s` on CPU in default `SCALE="cpu_fast"`, zero `torch`, or flip `SCALE="cpu_deep"` / `"cuda_chonk"` for large Monte Carlo sweeps).

You will intentionally **break** three naive evaluation harnesses and watch the exact artifacts appear:
1. **Thinking-Ceiling Permutation:** Sweep `max_tokens ∈ {2048, 8192, 32768, 65536, 262144}` on a heavy-tailed reasoning distribution and observe `8k`/`32k` caps fabricating massive accuracy drops via `closed_think = False` cutoffs.
2. **Warm-Cache & `[:18000]` Truncation Permutation:** Sweep `cached_tokens` warm fractions (watching fake `10×+` speedups) and truncation limits `∈ {18000, 36000, 72000, None}` (watching `[:18000]` chop off `>8.6pp` of recall).
3. **Seed-Inflated `N×3` McNemar vs. Task-Cluster Bootstrap:** Run a true-null Monte Carlo sweep over `N=16` tasks × `R=3` correlated seeds and watch naive pooled McNemar blow past `20%` false positives at $\alpha=0.05$ while task-cluster bootstrap stays cleanly calibrated!

---

## Beat 3 — Go Deeper & Open Rabbit Holes

### Curated Threads to Revisit Later
1. **Survival Analysis for Right-Censored Reasoning Traces:** When an older historical dataset (like non-compliant December 14 daytime records) *was* capped at `8k` or `32k`, raw `MeanGen` is downward-biased. Kaplan-Meier survival estimators treat `closed_think == False` traces as right-censored observations rather than true lengths — useful for forensic audits of external papers, though never a substitute for re-running at `262,144`!
2. **Multiple-Testing Control Across Multi-Domain Suites:** When evaluating one router across 6 domains (`Code`, `MDQA`, `SDQA`, `Dialogue`, `LICL`, `Structured`), running 6 unadjusted tests raises family-wise error to $1 - 0.95^6 = 26.5\%$. Holm-Bonferroni step-down adjustment and prospective strictly-disjoint holdouts (as used in `M05` Auto-Router v1 → v2 across `64` unseen docs) guard against post-hoc cherry-picking.
3. **Wire-Level Request Integrity:** Look closely at `check_wire()` in `journal_backup/output_policy.py` (lab harness): why does it reject duplicate JSON keys (`{"max_tokens": 262144, "max_tokens": 4096}`)? Because different HTTP proxies and JSON parsers apply first-key-wins vs. last-key-wins inconsistently!

### 3-Question Mini-16-Mode Self-Check

1. **[Counterfactual]** Suppose your new KV compression method achieves `68%` accuracy (`MeanGen = 3,100`, `Cutoffs = 0/32`) while the Flat baseline scores `52%` (`MeanGen = 14,800`, `Cutoffs = 11/32`) under `max_tokens = 32768`. Did your method actually improve reasoning accuracy by `+16pp`, or could the entire gap vanish at `max_tokens = 262144`? How would you tell from the raw captures alone?
2. **[Adversarial / Broken Near-Match]** A contributor submits a benchmark runner that sets `"max_tokens": 262144` at the top level of the JSON payload (passing a naive `payload["max_tokens"] >= 65536` check) while tucking `"extra_body": {"reasoning_budget": 8192}` inside the same request. Why does this violate **L1**, and how does `output_policy.validate()` catch it recursively?
3. **[Inversion]** Imagine you are deliberately trying to **fake** a `+15pp` win for a completely useless no-op memory system without tampering with the grading script. Name two distinct sandbagging mechanisms from this module you could combine to manufacture a "statistically significant" (`p < 0.05`) win — and name the exact two gates that neutralize both.

---

*Next Module:* [M01: Inside Hybrid Memory (Attention KV vs. GDN Fast Weights)](M01_hybrid_memory.md)
