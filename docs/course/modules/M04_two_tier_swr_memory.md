# Module 4 (`M04`) — The Two-Tier Memory Law: Active-KV `L3` Distillation, Residual Harvesting & Where Text Stops

> **Prerequisites:** [`M03`](M03_boundaries_and_hives.md) (Boundaries, Promoter Headers & Streaming Hives) · [`APPENDIX_MATH_PRIMER.md`](../APPENDIX_MATH_PRIMER.md)  
> **Primary Unifying Laws:** **L4 · Declarative vs. Non-Parametric Duality** · **L1 · Honest Measurement** · **L3 · Boundaries & Local-to-Global Gluing**  
> **Interactive Lab:** [`notebooks/M04_two_tier_swr_memory.ipynb`](../notebooks/M04_two_tier_swr_memory.ipynb) (`<5s` CPU default; `SCALE="cpu_deep"` / `"cuda_chonk"` supported)  
> **Production Code Anchors:** [`kvlink/studio/agent_gateway.py`](../../../kvlink/studio/agent_gateway.py) (`ContextLifecycleManager`) · [`kvlink/studio/auto_router.py`](../../../kvlink/studio/auto_router.py) (`classify_exemplar_density`, `AutoRouterV2`)

---

## Learning Objectives

By the end of this module, you will be able to:
1. Explain why **Active-KV Sharp-Wave Ripple (SWR) Distillation (`L3`)** outperforms flat-prompt summarization by **`+18.8pp`** and beats full cold prompts on Code repos at **`0%` `.kvb` VRAM** once silent truncation is eliminated.
2. State and apply the **Two-Tier Memory Law (`Law L4`)**: knowing *which* workloads compress cleanly to declarative text (`L3`) and *which* require raw non-parametric KV state (`L2` `.kvb`).
3. Build **Chronological State-Transition Ledgers** and **Contrastive Residual Delta-Harvesters (`L3_base + Δ_goodies`)** using `ContextLifecycleManager` without violating the `262,144` thinking-model output ceiling.
4. Explain how frozen `L3` concept maps break tokenizer and model-family walls (`Qwen4 → Gemma-4-12B/31B`), expanding context **`3.10×`** past native `256k` windows zero-shot.
5. Diagnose honest negative results (`K=2` LICL pruning KILL; `201k–441k` LSDU `L3+Lex2` KILL) and motivate the **Auto-Compressibility Sensor** bridge into [`M05`](M05_jepa_sigreg_and_cow.md).

---

## Beat 1 · Core Text

### 1. Active-KV Sharp-Wave Ripple (SWR) Distillation (`L3`)

In biological memory, the hippocampus does not keep raw sensory traces pinned in fast synaptic storage forever. During sleep and rest, **Sharp-Wave Ripples (SWR)** replay episodic traces from hippocampal buffers and consolidate their structural facts into compact neocortical schemas.

KVDeck implements the exact computational analogue:

```mermaid
flowchart LR
    RAW["Raw Repo / Doc (100k–812k tok)"] -->|"Offline 1× Extract"| KVB["L2 Mounted .kvb Bricks (K=4 decay_blend)"]
    KVB -->|"Question-Blind SWR Replay (max_tokens=262,144)"| L3["L3 Concept Map (.txt, 9×–42× smaller)"]
    L3 -->|"0% .kvb VRAM · Any Tokenizer / Model"| QA["Cold Query Prefill (-89% to -98% tok)"]
    KVB -.->|"Optional Hot Rescue (M05 Dual-Channel)"| QA
```

Why not just dump the raw document into a flat prompt and ask the LLM to "summarize this"? We tested that exact counterfactual (**Reviewer Control R2**, `p2_ablations`, strictly matched `16` LongBench v2 Code repos, same `Qwen4-35B-A3B` model, same `262,144` allowance, `Cutoffs = 0`):

| Distillation Route (`stage1_16` Code Repos, `1.32M` raw tok) | Distilled Tok (Comp.) | Cold Query Acc (0% `.kvb` VRAM) | Hard (10) | Easy (6) | Dump `MeanGen` |
|---|---:|---:|---:|---:|---:|
| **Control R2 · Flat-Prompt Summary** (no `.kvb`) | `124,287` (`10.6×`) | **8/16 (50.0%)** | 4/10 | 4/6 | `12,853.9` |
| **Active-KV SWR `L3` Distillation** (mounted `K=4` `.kvb`) | `143,271` (`9.2×`) | **11/16 (68.8%)** | **7/10** | 4/6 | `22,486.7` |
| *Paired Gain (Active-KV SWR vs. Flat Summary)* | — | **`+18.8pp`** | **`+3/10`** | `0/6` | `1.75×` richer |

**Physical Intuition:** When a model summarizes a `100k+`-token flat prompt in a single pass, attention dilution ("lost in the middle") causes it to skim the interior and emit a shallow, `12.8k`-token executive summary. When the same model replays from **mounted, promoter-headed `K=4` `.kvb` bricks**, each brick was prefilled independently at high local attention sharpness (`~25k` tokens per shard instead of `100k` competing tokens). The SWR pass systematically walks shard `1/4 → 4/4` and extracts dense symbols, invariants, and cross-file contracts (`22.5k` thinking+output tokens).

#### The Silent Truncation Bug & The Zero-Truncation Breakthrough (`Law L1`)

Early in our `27 × 3`-seed Code replication (`81` trials), `L3` scored `60.49%` (`49/81`), trailing Flat Full (`65.43%`, `53/81`). A line-by-line audit uncovered a silent bug: the prompt formatter had a legacy **`[:18000]` character slice** (`~4.5k` tokens) quietly clipping the tail of every SWR concept map!

Once we deleted the cap and enforced **`assert len(rendered_map) == len(raw_map)`** on `100%` of calls (`day_gpu0_polish`, `27` repos × `3` seeds = `81` trials):

| Arm (`27` Code Repos `<=786k` × `3` Seeds = `81` Trials) | `.kvb` VRAM | 3-Seed Mean ± SD | Pooled (`81`) | Majority Vote (`27`) | Δ vs. Flat |
|---|---:|---:|---:|---:|---:|
| Flat Full Prompt (Cold/Warm) | `0%` (100% prefill) | `65.43% ± 5.66%` | `53/81` | `17/27 (63.0%)` | baseline |
| `L3` with silent `[:18000]` char cap *(BUG)* | `0%` | `60.49% ± 5.66%` | `49/81` | `16/27 (59.3%)` | `-4.94pp` |
| **`L3` Full Uncapped (Zero-Truncation)** | **`0%`** | **`69.14% ± 4.28%`** | **`56/81`** | **`20/27 (74.1%)`** | **`+3.71pp` (`+8.64pp` over capped!)** |

Removing one silent truncation cap turned a `-4.94pp` deficit into a **`+3.71pp` win over Flat Full at `0%` `.kvb` VRAM** and `9×–42×` compression.

---

### 2. Minimal Exact Math: Rate-Distortion & The Declarative vs. Non-Parametric Boundary

Let $X$ be a raw context of length $L_{\text{raw}}$, $M = f_{\text{SWR}}(\text{KV}(X))$ be its question-blind `L3` text map of length $L_{L3}$, and $Y$ be the answer to an unseen query $Q$.

1. **Compression & Prefill Economy:**
   $$R = \frac{L_{\text{raw}}}{L_{L3}}, \qquad \text{Prefill Savings} = 1 - \frac{L_{L3} + L_Q}{L_{\text{raw}} + L_Q} \approx 1 - \frac{1}{R}.$$
   At $R \in [9, 42]$, cold query prefill drops by **`89%–97.6%`** with **`0%` resident `.kvb` VRAM**.

2. **Why `L3` Can Beat Flat — AND Where Information Theory Stops It:**
   By the Data Processing Inequality, $I(Y; M, Q) \le I(Y; X, Q)$ for an *ideal* Bayes-optimal reader. Real Transformers are **not** Bayes-optimal over `150k` noisy tokens: finite softmax attention suffers distraction noise $\epsilon_{\text{attn}}(L)$ that grows with $L$. Thus effective downstream accuracy behaves like:
   $$\text{Acc}(M) - \text{Acc}(X) \approx \underbrace{\Delta_{\text{denoise}}(L_{\text{raw}} \to L_{L3})}_{\text{attention sharpening gain}} \;-\; \underbrace{D_{\text{loss}}(X \to M \mid Q)}_{\text{question-blind compression distortion}}.$$

   This single equation produces **Unifying Law L4 (The Two-Tier Memory Law)**:
   - **Declarative Regime ($D_{\text{loss}} \ll \Delta_{\text{denoise}}$):** Code architecture, multi-document facts (MDQA), and single-document arguments (SDQA) have low Kolmogorov complexity. An uncapped `L3` schema preserves the causal graph while stripping boilerplate noise, so **`L3` matches or beats Flat Full at `0%` `.kvb` VRAM**.
   - **Non-Parametric / Relational Regime ($D_{\text{loss}} \gg \Delta_{\text{denoise}}$):** Many-shot in-context learning (hundreds of `(input → output)` exemplars defining an implicit decision boundary), giant dense tables/knowledge graphs (arbitrary cell lookups), and multi-turn state-mutation logs cannot be summarized question-blind without destroying the exact support points the query will attend to. Here, **raw `.kvb` tensor state (`L2`) is mandatory**.

#### Empirical Proof Across All `6/6` LongBench v2 Domains (`Qwen4-35B-A3B`, Zero Truncation)

| Domain (`LongBench v2`) | Trials/Arm | Flat Full | Uncapped `L3` (`0%` VRAM) | `L3` vs. Flat | Raw `K=4` `.kvb` | Two-Tier Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Code Repos (`<=786k`)** | `81` (`27×3`) | `65.43%` | **`69.14%`** | **`+3.71pp`** | `71.60%` | **Declarative (`L3` wins)** |
| **Multi-Doc QA (MDQA)** | `32` (`16×2`) | `65.62%` | **`65.62%`** | **`0.00pp`** | `59.38%` | **Declarative (`L3` ties Flat)** |
| **Single-Doc QA (SDQA)** | `32` (`16×2`) | `53.12%` | **`53.12%`** | **`0.00pp`** | `53.12%` | **Declarative (`L3` ties Flat)** |
| **Long In-Context Learning (LICL)** | `32` (`16×2`) | `84.38%` | `62.50%` | **`-21.88pp`** | **`81.25%`** | **Non-Parametric (`K=4` mandatory)** |
| **Structured Data (Dom #6)** | `32` (`16×2`) | `71.88%` | `50.00%` | **`-21.88pp`** | `65.62%` (`L3+Lex2`: `68.75%`) | **Relational (`L2` hot brick needed)** |
| **Long-Dialogue History** | `32` (`16×2`) | `78.12%` | `46.88%` *(generic)* | **`-31.25pp`** | `71.88%` *(`k4_turn_overlap`)* | **Temporal (`chrono_ledger` or `k4_turn`)** |

#### Code Anchor: `<0.5 ms` Question-Blind `exemplar_density` Detector

How does KVDeck route Many-Shot LICL directly to `K=4` without peeking at dataset labels or the user's question? In [`kvlink/studio/auto_router.py`](../../../kvlink/studio/auto_router.py), `classify_exemplar_density()` samples **three bounded `4 KB` windows** (`head`, `middle`, `tail` = `12 KB` fixed, $O(1)$ time regardless of document length) and computes:

$$\text{exemplar\_density} = \begin{cases} 0 & \text{if } \text{is\_dlg\_json} \lor (\text{code\_rate} \ge 8.0), \\ \text{fewshot\_rate} + 0.5 \cdot \text{guide\_rate} & \text{otherwise}, \end{cases}$$

where `fewshot_rate` counts repeating `Input:/Output:/Question:/Answer:/(A)(B)(C)(D)` delimiters per `10 KB` and `guide_rate` counts procedural manual markers (`→`, `Step N:`, `User's Guide`, etc.). At `EXEMPLAR_DENSITY_THRESHOLD = 12.0` (`day_gpu0_exemplar_vault`, `N = 96` docs across all 6 domains):
- **Sensitivity (LICL Recall):** **`15/16 = 93.8%`** (`8/8 = 100%` Many-Shot, `7/8` User Guide).
- **Specificity (Non-LICL):** **`79/80 = 98.8%`** (`0/16` FP on MDQA, Dialogue, Code, and Structured Data; `1/16` on SDQA).
- **CPU Latency:** mean **`0.434 ms`**, max **`0.755 ms`** (`< 1.0 ms` guaranteed, zero tokenization).

---

### 3. Chronological Ledgers & Contrastive Residual Delta-Harvesting (`L3_base + Δ_goodies`)

Generic topical `L3` summaries fail catastrophically on Long-Dialogue (`15/32 = 46.88%`) for a structural reason: **prose merges state transitions over time**. If a user sets `timeout = 30s` on Turn 4, overrides it to `timeout = 90s` on Turn 19, and reverts a broken retry strategy on Turn 31, a topical summary writes *"timeouts and retries were tuned"* — erasing both the latest value and the rejected dead-end.

We tested two pure-text (`0%` `.kvb` VRAM) fixes on the exact `16` Long-Dialogue tasks (`32` trials/arm, `day_gpu0_dialogue_residual`):

1. **Chronological State-Transition Ledger (`l3_chrono_ledger`):**
   Force the SWR consolidation pass to walk sequentially `1/4 → 4/4` and emit an append-only event log with explicit supersession syntax:
   `[Turn t] <entity/state> changed from <old_A> -> <new_B>, superseding [Turn t0]`
   plus a dedicated section for rejected hypotheses and negative constraints.
   - **Result:** Lifts `0%`-VRAM dialogue QA by **`+18.75pp`** (`15/32 = 46.88% → 21/32 = 65.62%`, `+7/-1`, exact McNemar `p = 0.0703`) at **`6.21×` compression** (`83.9%` prefill savings) — beating Arbitrary `K=4` (`19/32`), Plain RAG (`19/32`), and `L3+Lex1` (`19/32`), tying Flat Full on Dialogue QA (`17/24 = 17/24`), and beating Flat on Easy (`15/16` vs `14/16`)!

2. **Dylan's Contrastive Residual Delta-Harvesting (`L3_base + Δ_goodies`):**
   What if you *already* have a frozen, lossy `L3_base` ledger (from an earlier checkpoint or a parent agent session) and want to recover what it missed *without* regenerating from scratch? Mount the raw episode in KV memory, show the model `L3_base` as **ALREADY CAPTURED**, and ask a contrastive auditor strictly for the residual set difference:
   $$\Delta_{\text{goodies}} = \operatorname{Scout}\bigl(\text{KV}_{\text{raw}} \;\big|\; \text{already\_captured} = L3_{\text{base}}\bigr).$$
   - **Result:** Harvesting `86,503` residual tokens (`7.30×` combined compression, `86.3%` prefill savings, **`0` cutoffs, `0` holds**) lifted frozen `L3_base` by **`+9.38pp`** (`15/32 → 18/32 = 56.25%`, `+4/-1`, **`SD = 0.00%`** across seeds `9/16` & `9/16`)!
   - **Bonus Operational Win (Subagent-Close Harvesting):** The exact same contrastive operator merges closing subagent discoveries into a parent agent's `L3` state (`Δ_subagent = Harvest(subagent_output | parent_L3)`) without duplicating known facts or dropping verbatim paths/line numbers.

#### Code Anchor: `ContextLifecycleManager` in `kvlink/studio/agent_gateway.py`

In production, `ContextLifecycleManager` wires both operators directly into a **`75%`-fill context watchdog** (which vaulted `arm2_delib_75` to **`27.08%` (`13/48`)** in `Protocol B v3` Table 80 and **`20.83%` (`10/48`)** in pooled `Protocol B v4` Table 133b — proving both why `Wrap-75%` + 4-core reflection beats over-eager pruning AND why selective edit-only `RetconShear` *(B10)* alone without `arm2`'s reflection pass recorded an honest `KILL` at pooled `N = 48`; see §5 KILL #3 below):
- `check_context_fill(current_tokens, window_tokens, l3_ledger=...)` triggers `should_reset=True` at `>= 0.75` (`urgent_reset` at `>= 0.88`) and returns *both* `chrono_ledger_prompt` (`<ledger>...</ledger>`) and `residual_delta_prompt` (`<delta_goodies>...</delta_goodies>`).
- `build_subagent_harvest_prompt(parent_l3_state, subagent_trace_summary)` emits `<subagent_delta>...</subagent_delta>`.
- Every request payload passes `_enforce_thinking_max_tokens()`, strictly defaulting to **`262,144` (`256k`)** and raising `ValueError` on any cap `< 65,536` (`64k` hard floor).

---

### 4. Zero-Shot Cross-Model & Cross-Tokenizer Transfer (`P3 Scale-Up`)

Raw `.kvb` bricks are coupled to one model's weights, head geometry, and tokenizer (we tackle cross-scale KV projection in [`M06`](M06_cross_scale_kv_transport.md)). **`L3` Concept Maps have no such coupling**: they are pure UTF-8 text.

In **`P3 Scale-Up`** (`day_box0_p3_scaleup`, `N = 43` tasks across `stage1_16` Code, `code_med_11` large repos, and `mdqa_16` Multi-Doc QA; `207/207` new audited C8 calls on `box0` RTX 5090s, `0` cutoffs), we took **100% frozen, SHA-256 verified `Qwen4-35B-A3B` SWR `L3` maps** and fed them **zero-shot** into an entirely different model family with a completely different architecture (SWA + Global) and tokenizer: **`Gemma-4-12B`** and **`Gemma-4-31B`** (`max_model_len = 262,144`, `>= 64k` thinking output floor).

The killer discovery happened on `code_med_11` (`11` real repos ranging `212,531–811,592` Gemma-4 tokens):
- **`11/11` (`100%`) overflowed** Gemma-4's usable `196,544`-token prompt budget under the `64k` output floor (`Flat = 0/11`).
- **`9/11` exceeded Gemma-4's raw `262,144` physical window** — up to **`3.10×` native context** (`811,592` tokens on `med11_10_6708ae87`).
- Frozen `Qwen4` `L3` maps compressed those **`4,995,471` Gemma-4 tokens by `41.3×`** (up to **`81.4×`** on the `811k` repo!) down to `120,866` tokens (`7.9k–14.3k` tok/repo), unlocking `11/11` zero-shot!

| Consumer Model & Slice (`P3 Scale-Up`, Zero-Shot) | Flat Full (Cold) | Ctrl-R1 (Top-1 Lex) | **Frozen `Qwen4` `L3` Map** | `L3` vs. Flat (Exact McNemar) | Speed / Economy |
|---|---:|---:|---:|---:|---|
| **`Gemma-4-12B` · ALL `N=43`** | `16/43 (37.2%)` | `25/43 (58.1%)` | **`29/43 (67.4%)`** | **`+30.2pp`** (`+16/-3`, **`p = 0.0044`**) | `Cutoffs = 0` (vs `1` Flat/RAG) |
| **`Gemma-4-12B` · `code_med_11` (`213k–812k`)** | `0/11 (0.0% OVF)` | `7/11 (63.6%)` | **`9/11 (81.8%)`** (**`7/7` Hard!**) | **`+81.8pp`** (`+9/-0`, `p = 0.0039`) | **`12.3×` wall speedup** (`175.2s` vs `2,160.9s` RAG) |
| **`Gemma-4-12B` · `mdqa_16` (Non-Code)** | `8/16 (50.0%)` | `8/16 (50.0%)` | **`10/16 (62.5%)`** | `+12.5pp` (`+3/-1`) | `3.0×` faster than Flat (`174s` vs `521s`) |
| **`Gemma-4-31B` (2-Seed) · ALL `N=43`** | `39/86 (45.4%)` | `52/86 (60.5%)` | **`53/86 (61.6%)`** | **`+16.3pp`** (`+23/-9`, **`p = 0.0201`**) | `41.3×` compression on `code_med_11` |
| **`Gemma-4-31B` (2-Seed) · Code `N=27`** | `19/54 (35.2%)` | `33/54 (61.1%)` | **`35/54 (64.8%)`** | **`+29.6pp`** (`+21/-5`, **`p = 0.0025`**) | `0` cutoffs across `100%` of trials |

Notice the extraordinary **smaller-model amplification**: `Gemma-4-12B` gained **`+30.2pp`** overall (and hit **`81.8%` / `7/7` Hard** on `213k–812k` repos!) because `Qwen4`'s Active-KV SWR distillation acts as an architectural denoiser — doing the heavy long-context filtering once so even a single-GPU `12B` model reasons cleanly at `11k` prompt tokens.

---

### 5. Honest Kills: Where `L3` and Naive Hybrids Fail

Good engineering kills bad hypotheses fast. Two tempting `L3` extensions were pre-registered and cleanly **KILLED** by live evidence:

1. **KILL #1 — `K=2` LICL Exemplar-Vault Pruning & Rule-Induction Map (`day_gpu0_exemplar_vault` Part A):**
   - *Hypothesis:* Maybe we can halve LICL VRAM from `K=4` (`100%`) to `K=2` (`50%`) by retrieving the Top-2 exemplar bricks + an `L3` Rule-Induction Map (`licl_vault_k2_plus_rule_l3`).
   - *Receipt (`16` LICL tasks × `2` seeds = `32` trials):*
     - `K=4` full (`100%` VRAM): **`26/32 (81.25%)`** (`Many-Shot 14/16`).
     - `licl_l3_rule_map` (`0%` VRAM): `20/32 (62.50%)` (`Many-Shot 10/16`) — exact tie with generic `L3` (`+0.00pp`, `p = 1.0`).
     - `licl_vault_k2_only` (`50%` VRAM): **`19/32 (59.38%)`** (`-21.88pp` vs `K=4`, `p = 0.0156`, `1` cutoff at `262,144`).
     - `licl_vault_k2_plus_rule_l3` (`50%` VRAM): **`19/32 (59.38%)`** (`-21.88pp` vs `K=4`, `p = 0.0391`).
   - *Lesson:* Pruning half the exemplars in Many-Shot ICL destroys the decision boundary. When `exemplar_density >= 12.0`, route straight to full `K=4`.

2. **KILL #2 — `201k–441k` LSDU `L3 + Lex-2` (`day_gpu0_agent_k1_fix` Part C):**
   - *Hypothesis:* On shorter Domain #6 Structured Data (`58k–212k`), `L3 + Lex-2` (`50%` VRAM) reached `22/32 (68.75%)`, `+18.75pp` over `L3`-only (`16/32`, `p = 0.0312`). Would it transfer to unseen ultra-long `201k–441k` Structured Data?
   - *Receipt (`8` unseen `201k–441k` LSDU tasks × `2` seeds = `16` trials):*
     - Cold Flat: `13/16 (81.25%)`.
     - `L3` Only (`0%` VRAM): `11/16 (68.75%)`.
     - **`L3 + Lex-2` (`50%` VRAM): `11/16 (68.75%)` — exact `+0.00pp` lift over `L3` Only!**
   - *Lesson:* In `201k–441k` tables/KGs, lexical Top-2 shards miss diffuse multi-hop cells while burning `50%` VRAM. Zero gain at `50%` VRAM → **KILLED**.

3. **KILL #3 — Over-Eager Per-Turn `RetconShear` *(B10)* (`Protocol B v3`, Table 80 `KILL`) & Pooled 2-Seed `Protocol B v4` (`Table 133b`, `N = 48`/Arm Honest G3 `KILL`!):**
   - *`Protocol B v3` Receipt (Table 80, `160` live coding episodes on compiled `flare-h7-lightning-5m`, `5,778/5,778` audited C8 calls, `0` leaked KV pages):*
     - `arm1_flat_92` (flat `92%` wrap): `5/48 (10.42%)`, `4.56M` tok/solved (`37` resets, `2` cutoffs).
     - **`arm2_delib_75` (`75%` Deliberate Wrap + 4-core reflection — v3 WINNER):** **`13/48 (27.08%)`** (**`2.6×`** over `arm1_flat_92`, **`2.2×` fewer tok/solved** `2.06M`, `62` resets, `1` cutoff).
     - `arm3_kvdeck_live` (over-eager per-turn B10): hit `100.0%` AST skip (`0.156 ms` p50), `0/24` stale regressions, `0` cutoffs (`MaxGen 22,844`), and `-37.8%` raw tokens — **yet dropped to `4/48 (8.33%)` (`p = 0.0117` vs `arm2`, strict §B.5 `KILL`)** because firing **`39,269` tombstones (`818.1` mean / `874` median per ep!)** shredded active un-edited file reads and suppressed `Wrap-75%` (`0` resets vs. `62`).
   - *Pooled 2-Seed `Protocol B v4` Replication (`Table 133b`, `Seeds [42, 101]`, `N = 48`/arm — **Supersedes Single-Seed Table 133 `PASS`!**):* Restricting `RetconShear` *(B10)* strictly to edited/superseded artifacts and composing it with dual-trigger `Wrap-75%` initially led on Seed `42` (`20.83% [5/24]` vs. `12.50% [3/24]`, Table 133), **but reversed on Seed `101` (`8.33% [2/24]` vs. `29.17% [7/24]`)**, pooling to an **honest `KILL` on G3 (`14.58% [7/48]` vs. `arm2_delib_75` `20.83% [10/48]`, `-6.25 pp`, 95% cluster CI `[-18.75, +8.33] pp`, `4W/7L`, McNemar `p = 0.5488`)**!
   - *What Passed 100% vs. Exact Causal Diagnosis (Law L1 Radical Honesty):* `Protocol B v4` cleanly **PASSED `G1` compliance** (`0` cutoffs, `0` leaks, `0/24` stale regressions, `100%` AST-skip @ `0.134 ms` p50) and **`G2` surgical hygiene** (**`426.8×` fewer tombstones `39,269 → 92`**, `0` un-edited reads excised, **`-37.6%` charged tokens Wilcoxon `p = 0.0000`**, `-25.9%` wall time, and **`1.25×` Solved/GPU-Hr `2.00` vs. `1.60`** at nearly tied `Patch Applied` `22/48` vs. `23/48`), recovering half of Table 80's collapse (`8.33% → 14.58%`). Yet `v4`'s **over-aggressive 10-turn / 50%-fill secondary wrap (`87` vs. `62` resets, `-26.5%` shorter thinking `1,681.5` vs. `2,289.1` tok/turn)** and **missing `arm2` 4-core reflection pass** left patch correctness below `arm2_delib_75` — a textbook Law L1 demonstration of why single-seed `N = 24` wins must NEVER be promoted without multi-seed replication (see [M07 §7.3](M07_agentic_memory_and_kvcores.md))!
4. **KILL #4 — The `75%` Wrap Tax & Prompt-Side `<think>\n` Trap (`Protocol B v5`, `N = 48`/Arm Matched 3-Arm Honest `KILL`):**
   - *Receipt (`5,681/5,681` `.qwen-audit/` SHA-256 verified on compiled RAM-PLE `flare-h7-lightning-5m` C8, `max_tokens = 262,144`, `0` cutoffs, `0` leaks):* Giving `arm3_kvdeck_live_v5` identical `Wrap-75%` + 4-core reflection plus `CrossCheck (B4/B9)` and selective `RetconShear` yielded `arm1_flat_92` **`18.75%` (`9/48`, `1.99` solved/GPU-hr, `MeanGen = 1,827.9`)** vs. `arm2_delib_75` **`14.58%` (`7/48`, `1.03` solved/GPU-hr, `MeanGen = 2,390.2`)** and `arm3_kvdeck_live_v5` **`14.58%` (`7/48`, `Δ = -4.17 pp` vs. `arm1` `p = 0.6250`; exact `0.00 pp` tie vs. `arm2` `p = 1.0000`)** — even while `arm3` verified every systems hygiene invariant (`24/48 = 50.0%` patch apply, `100.0%` AST skip `0` FN, `8,740×` tombstone drop `128` total / `0` un-edited reads excised, `-15.47%` query prefill, `2/5` `CrossCheck` `REVISE → PASS` flips).
   - *Two Exact Root Causes:* (1) **The `75%` Wrap Tax:** on tasks that fit cleanly inside flat `92%`, forcing `75%` deliberate wraps burned `+6.01M` wrap-reflection prefill tokens and inflated `MeanGen` (`1,828 → 2,520`), dragging BOTH `arm2` and `arm3` down by the exact same `-4.17 pp`; and (2) **Prompt-Side `<think>\n` Parser Trap:** `ThinkLoop` fired `0` checks because `extract_thinking_text` searched for `<think>` inside the completion whereas Qwen4 injects `<think>\n` on the prompt side! **Rule:** Trigger `Wrap-75%` / KVDeck compaction only under genuine context pressure or multi-turn drift — never tax episodes that fit natively inside `92%`.
5. **CAUSAL CURE (`Protocol B v6` Full `N = 48` Combined Paired Study — Double-Seed `KEEP`!):** Applying BOTH exact fixes from `v5` (matching the flat `92%` wrap threshold so KVDeck never taxes episodes that fit natively, plus fixing prompt-side `</think>` parsing) across **`N = 48` episodes/arm** (`24` multi-file tasks × `2` disjoint seeds `[42, 101]` = `96` live C8 episodes, `3,398/3,398` SHA-256 audited, `max_tokens = 262,144`, **`Cutoffs = 0`**, `0` leaks) flipped `v5`'s honest `KILL` into a verified **double-seed `KEEP` on BOTH seeds**:
   - **Patch Applied Skyrocketed `+22.92 pp`:** **`35/48 (72.92%)`** vs. flat-`92%` control **`24/48 (50.00%)`** (**exact McNemar `p = 0.00342`**!), while holding tied Pass@1 (`8/48 = 16.67%` vs. `8/48`, `p = 1.0000`) at higher efficiency (**`1.81` vs. `1.74` solved/GPU-hr**, `+4.26%`, and `2.97M` vs. `3.11M` tok/solved);
   - **Wall-Time, Prefill & Hygiene Wins:** Significantly faster wall time (**`46,766.6 s` vs. `48,753.8 s`**, Wilcoxon **`p = 0.0237` task-cluster / `0.00975` episode**), **`-7.22%`** prefill tokens, **`-26.1%`** fewer resets (`34` vs. `46`), **`100.0%` AST skip (`24/24`, `0` FN)**, **`218.5×` tombstone drop** (`198` total / `4.0` median, `0` un-edited excised), and repaired **`ThinkLoop` achieving `89.8%` (`53/59` saves across `1,646` checks)** (`MeanGen 1,856.9 / MaxGen 23,589 / Cutoffs 0` vs. control `1,893.6 / 21,152 / 0`)!

---

### 6. Bridge to Module 5: Toward an Intrinsic-Rank Auto-Compressibility Sensor

Right now, `AutoRouterV2` separates Declarative (`L3`) from Non-Parametric (`L2` `K=4`) using `<0.8 ms` surface regexes (`exemplar_density`, `code_rate`, JSON structure). That works remarkably well (`87.5%` blind ingest accuracy on unseen docs), **but it is still format-dependent**: a novel binary-like log or an unformatted translation table without `Input:/Output:` tags could fool regex heuristics.

Can we predict whether a brick is compressible to `L3` **purely from its KV tensor geometry**?

> **Verified Lab Breakthrough — Phase `5.5d` Pure-Tensor Auto-Compressibility (`PASS`, Table 23):**  
> Testing spectral invariants of already-extracted `IDX_K` / `SIGReg` / GDN tensors (effective rank $\operatorname{erank}(K_{\text{NoPE}})$ + intra-brick chunk cosine variance) **confirmed** that pure tensor geometry separates `L3`-safe declarative bricks from `L2`-mandatory non-parametric bricks with **`0.9217` AUROC** on native `Qwen4-35B-A3B` (**`+0.2451`** above surface regexes `0.6766`), **`0.898–0.933`** across all 6 domains on `Olmicro`/`Qwen3.5`, and **`0.945–0.949`** zero-shot transfer under format obfuscation where regexes collapse (`0.815`)! And once an `L3` map exists on an evolving repo, **Phase `5.5a`** incremental 1-brick contrastive `Δ_goodies` splicing (`incremental_patch_l3_section`, [M07 §2](M07_agentic_memory_and_kvcores.md)) refreshes semantic edits **`11.85×` faster** at **`+20.05pp`** higher precision (`76.56%` vs. `56.51%`, `p = 0.0209`) than full 4-brick re-distillation.
>
> To make spectral rank and cosine geometry *calibrated* across domains, however, we first have to fix a fundamental pathology inside pretrained LLM Key vectors: **anisotropic cone collapse**. That is the exact starting point of [`Module 5 (M05)`](M05_jepa_sigreg_and_cow.md). *(For live inspection of SWR timelines, reload history, and real-data-only memory telemetry with `32/32` SDK parity in Studio v2, see **`KVLink @ 5ce3ced → 50e2a7a`** [`ASTRA-015` + `ASTRA-022/NEON-015`, `102 passed -W error`, keeping Studio v1 untouched] in [M10 §5.E](M10_kvos_coherency_and_timemachine.md).)*

---

## Beat 2 · Interactive Permutation Lab

Launch [`notebooks/M04_two_tier_swr_memory.ipynb`](../notebooks/M04_two_tier_swr_memory.ipynb) to run three hands-on permutation experiments directly against real `kvlink.studio` modules (`<5s` on CPU in default `SCALE="cpu_fast"`, zero `torch`, zero GPU):

1. **Experiment 1 — Silent Truncation Sweep (`cap ∈ {6000, 18000, uncapped}`):** Reproduce the tail-fact erasure cliff on multi-file SWR repo maps and verify the zero-truncation invariant (`len(rendered) == len(raw_map)`).
2. **Experiment 2 — `generic_gist` vs. `chrono_ledger` vs. `generic_gist + Δ_goodies`:** Evaluate all three representations on a multi-override engineering episode and inspect live prompts & `262,144` floor enforcement from real `ContextLifecycleManager`.
3. **Experiment 3 — `exemplar_density` Threshold Permutation:** Sweep `threshold ∈ {4, 8, 12, 20, 35}` across a multi-domain corpus using real `classify_exemplar_density()` and `AutoRouterV2.classify_document_blind()` to reproduce the `93.8% / 98.8%` precision–recall frontier in `<1 ms`/doc.

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Curated Threads for Further Exploration
1. **Iterative Multi-Pass Residual Harvesting (`L3_0 → +Δ_1 → +Δ_2`):** Does a second contrastive audit pass converge (`|Δ_2| → 0`) like boosting residuals, or does it start hallucinating low-salience trivia? Measuring marginal information gain per token of `Δ_t` turns `L3` distillation into a principled anytime algorithm.
2. **Cross-Family Asymmetric Distillation (`Teacher-35B → Student-12B/4B`):** `P3 Scale-Up` proved `Qwen4-35B` `L3` maps lift `Gemma-4-12B` by `+30.2pp` (`81.8%` on `213k–812k` repos). What happens when a frontier `70B+` distiller pre-computes `L3` concept maps overnight for edge `4B–12B` local coding assistants?
3. **Intrinsic-Rank & Compression-Ratio Estimators:** Combining brick NoPE Key `erank` (from `M05`) with fast gzip/LZ77 compressibility and token-type entropy could yield a completely format-blind compressibility predictor ready for `M08` capstones.
4. **Why Two `idx_chrono_ledger` Calls Hit `marker_count_2` Holds:** In Wave 5, `2/16` ultra-long (`80k–108k` gen) chronological dumps emitted a second `</think>` token (`hold_reason="marker_count_2"`), triggering our audit gate to hold output rather than leak unparsed reasoning. Designing grammar-constrained thinking-tag parsers or chunked per-brick ledgers eliminates this edge case cleanly.

### Mini-16-Mode Self-Check

1. **Counterfactual:** *Suppose your `L3` Concept Map beats Flat Full by `+4pp` on a `27`-repo benchmark, but your `L3` prompt builder accidentally truncated maps at `18,000` characters on `15` of the `27` repos. Why is that result scientifically uninterpretable until you re-run uncapped — and what single 1-line assertion prevents this class of bug forever?*
2. **Adversarial / Broken Near-Match:** *An engineer proposes replacing `AutoRouterV2`'s `K=4` branch for Many-Shot ICL with a "smart" `L3` Rule-Induction Map plus Top-2 `L2` bricks (`50%` VRAM) because "rules + half the examples should be plenty." Using our `day_gpu0_exemplar_vault` receipts, explain what actually breaks on both Many-Shot and User-Guide tasks, and construct a minimal synthetic document where `exemplar_density` could suffer a false positive if the `is_code` guard were removed.*
3. **Inversion (How Could This Fake Success?):** *In `P3 Scale-Up`, `Gemma-4-12B` jumped `+30.2pp` overall (`37.2% → 67.4%`) when consuming frozen `Qwen4` `L3` maps. How could a skeptical reviewer claim that gain is "only" an artifact of `Flat` overflowing on `code_med_11` (`0/11`), and which exact slice in our `P3 Scale-Up` receipts refutes that claim?*
