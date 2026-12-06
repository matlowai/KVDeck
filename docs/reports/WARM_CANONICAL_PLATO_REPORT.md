# Warm-Canonical KV Bricks & Plato's Key × Qwen4 QSA — Mechanistic Report & Equivalent-Prefill Ledger

**Date:** `2026-12-05`  
**Model:** `Qwen4-35B-A3B UD-Q6_K_XL` (`40` main layers = `10 × [3 Gated DeltaNet + 1 QSA Lightning Indexer]`, `Q8_0` KV = `14.10 KB/token`)  
**Hardware:** `blackforge` GPU 0 (`RTX PRO 6000 96 GiB`, Blackwell `sm_120a`), `slot_broker.py wrap` (`OMP_NUM_THREADS=8`, `MemoryMax=24G`)  
**Companion Report:** [PHASE45_RESIDENT_REPO_REPORT.md](file:///mnt/work/AI/hq/labs/kv_bricks/PHASE45_RESIDENT_REPO_REPORT.md)  
**Engine & Drivers:** [llama-kv-bricks.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/llama-kv-bricks.cpp) · [kv-bricks-4chunk.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/kv-bricks-4chunk.cpp) · [kv-bricks-plato.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/kv-bricks-plato.cpp) · [kv-bricks-warm-frontier.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/kv-bricks-warm-frontier.cpp)  
**Python Scripts:** [gen_helios9_4chunk.py](file:///mnt/work/AI/hq/labs/kv_bricks/gen_helios9_4chunk.py) · [fit_platos_key_kv.py](file:///mnt/work/AI/hq/labs/kv_bricks/fit_platos_key_kv.py)  
**JSON Receipts:** [helios9_4chunk_results.json](file:///mnt/work/AI/hq/labs/kv_bricks/helios9_4chunk_results.json) · [plato_kv_geometry_ood.json](file:///mnt/work/AI/hq/labs/kv_bricks/plato_kv_geometry_ood.json) · [plato_kv_helios9_results.json](file:///mnt/work/AI/hq/labs/kv_bricks/plato_kv_helios9_results.json) · [warm_canonical_frontier_results.json](file:///mnt/work/AI/hq/labs/kv_bricks/warm_canonical_frontier_results.json) · [phase45h_phase5_final_gate_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45h_phase5_final_gate_q8.json)

---

## 1. Executive Summary — Two Usable KV Architectures on Qwen4

Tonight's experiments overturned our earlier conclusion that *all* independent KV brick composition is dead on Qwen4, and cleanly separated **two complementary production architectures**:

| Architecture | Best Use Case | Verified Accuracy | True Gold NLL (↓) | Wall Time (sync/asm + TTFT) | **Equiv. Prefill (sync/asm only)** | **Equiv. Prefill (e2e w/ TTFT)** | Decode Speed | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Native Normal Prefill** *(baseline)* | Anything | `18.4k`: `4/6` *(+2 greedy loops)*<br>`34.9k`: `12/12` BP (`23/24` file) | `0.1416` (`18.4k`)<br>`0.0146` (`35k` BP) | `1,766–1,840 ms` (`18.4k`)<br>`3,307 ms` (`34.9k`)<br>`14.0–14.9 s` (`117k`) | `10.0k–10.6k tok/s`<br>`7.9k–8.4k tok/s` (`117k`) | `9.7k–10.5k tok/s`<br>`7.8k–8.3k tok/s` | `156 tok/s` | Baseline |
| **1. Checkpointed Resident Repo (`newline_pad_256/512`)** | **Live active repo / workspace** (same files, frequent in-place edits) | **HELIOS-9 (`18.4k`, 45% rewritten):** **`6/6` (100%)**, `0` leaks<br>**HQ×Orithra (`117k`, 15 files):** **`24/24` file · `24/24` val · `23/24` strict**, `0` leaks | **`0.1672`** (`1.18×` native on HELIOS-9!) | `18.4k` 1-chunk: `417 + 37 ms`<br>`18.4k` 2-chunk: `856 + 37 ms`<br>`117k` 1-file: `383 + 31 ms`<br>`117k` 2-file: `1,523 + 31 ms`<br>`117k` warm Q: `0 + 31 ms` | `44.1k tok/s` (`18.4k`)<br>`21.5k tok/s` (`18.4k`)<br>**`305.7k tok/s`** (`117k`)<br>**`76.9k tok/s`** (`117k`)<br>— | `40.5k tok/s`<br>`20.6k tok/s`<br>**`283.1k tok/s`**<br>**`75.3k tok/s`**<br>**`3.83M tok/s`** | `~150 tok/s` | **GO (base model)** *(Gate 1 LoRA-clear leak still open)* |
| **2. Warm-Canonical Independent Bricks (`512–6.8k` Resident Primer + Binder)** | **Dynamic mix-and-match RAG / arbitrary pre-cached docs & dossiers** | **HELIOS-9 (`18.4k`, 0 cross-chunk prefill):** **`6/6` (100%)**, `0` leaks<br>**HQ×Orithra (`34.9k`, 8 overlapping Python files):** `512` primer = **`8/12` strict (`9/12` file)** no binder; `6.8k` + path binder = **`16/24` file, `22/24` val (92%)**, `3/6` TH | **`0.2181`** (`18.4k` vs `0.3268` cold)<br>**`0.0575`** (`35k` BP vs `0.2831` cold — **`5×` drop!**) | `18.4k`: `41.4 + 33.4 ms`<br>`34.9k`: `71.7 + 42.1 ms`<br>*(Resident-Primer brick build: `11,017 tok/s`, `0 ms` primer re-decode!)* | **`444.2k tok/s`** (`18.4k`)<br>**`487.2k–500.5k tok/s`** (`34.9k`) | **`245.7k tok/s`** (`18.4k`, `24×`)<br>**`306.9k–347.9k tok/s`** (`34.9k`, `29–33×`) | `150.5 tok/s` | **Viable for distinct docs/RAG** *(overlapping-code filename binding `16/24` still trails Resident `24/24`)* |
| **Cold Independent Bricks (`primer = 0`)** | *(retired)* | `18.4k`: `3/6` (`q4=143`, `q6=Chunk4`)<br>`34.9k`: `2/12` BP (`3–4/24` total) | `0.3268` (`18.4k`)<br>`0.2831` (`35k` BP) | `37.3 + 36.3 ms` (`18.4k`)<br>`71.4 + 32.8 ms` (`34.9k`) | `489k–493k tok/s` | `250k–335k tok/s` | `156 tok/s` | **NO-GO (retired)** |

---

## 2. How We Got Here — The Scientific Arc

### Step 1: The Phase 4.5 Pivot & Stage 4.5H Final Gate (`phase45a..h`)
- **Stages 4.5A–4.5D** proved that independently extracting per-file KV bricks from `pos = 0` or after a 71-token system prompt (or even a 25-token dummy stub at `pos ≈ 100`) collapsed blind file provenance (`3–12/24`, Lightning Indexer `2–3/12` top-1 vs Gold `9/12`).
- **Stages 4.5E–4.5G** pivoted to the **Checkpointed In-Place Resident Repo** (`Q8_0` KV + `62.9 MiB` boundary DeltaNet `S[k]` checkpoints + contiguous `+256` `\n` slack slots so deleted tails are physically overwritten), reaching `24/24` file / `24/24` val / `23/24` strict at `117k` tokens (`0` stale leaks).
- **Stage 4.5H** ([phase45h_phase5_final_gate_q8.json](file:///mnt/work/AI/hq/labs/kv_bricks/phase45h_phase5_final_gate_q8.json)) tested Opus 5.5's three pre-ship gates at `117k`:
  - **Gate 2 (PASS):** `newline_pad_256` at `117k` passed `26/26` file exact, `grow=PASS`, `canary=NO (clean)`, and `14/14` with hot-swapped `36.9 MiB` DPO LoRA.
  - **Gate 3 (PASS):** Editing `RAM_FLOOR_GB = 14.0 → 19.5` in `hq/slot_broker.py` with a `4,096`-token `<think>` budget produced a `2,805`-token cross-file trace that caught the contradiction between the edited code (`19.5`) and `slot_broker.py`'s stale docstring (`14.0 GiB`).
  - **Gate 1 (FAIL — real bug caught!):** `base2_vs_base1` repeat sync was logit-exact (`KL = 0.000000`, `max_d = 0.0`), `dirty_lora` gave `KL = 0.00933` (`max_d = 3.26`), and **`cleared_lora`** (`llama_set_adapters_lora(ctx, nullptr, 0, nullptr)`) still gave **`KL = 0.00783` (`max_d = 2.68`) → `LEAK`**. Query-side LoRA swaps must isolate sync on a separate base-only context (or fix the adapter-clear cache) before shipping `:8090` with LoRAs.

### Step 2: The Smoking-Gun Clue — 4-Chunk "HELIOS-9" Cross-Reasoning Showdown
To test whether Checkpointed Resident Repo holds up under **radical multi-chunk rewrites** (not just constant swaps) AND compare it head-to-head against **independent 4-chunk prefill + assembly** with **true stale-KV Gold NLL** (fixing Audit B3), we built a completely novel `18,376`-token fictional 4-chunk incident dossier ([gen_helios9_4chunk.py](file:///mnt/work/AI/hq/labs/kv_bricks/gen_helios9_4chunk.py), `9×` larger than Qwen4's `2,048`-tok sparse QSA window):
- **Version A → Version B:** Chunks 1 and 4 stayed identical; Chunk 2 was **radically rewritten** (new crew roster, revoked Tier-4 lead, new Cryo-Bay badge `BADGE-6124`, `active_loops: 3 → 2`, `+347` tok emergency memo grown); Chunk 3 **deleted** a `236`-token planted sabotage block (`AGENT_KESTREL_77`).
- **6 cross-chunk `<think>` puzzles** requiring synthesis across 3–4 chunks (culprits, `T_crit = 84 + 12*2 - 11 = 97.0°C` vs `T_corr = 114.5 - 18.5 = 96.0°C`, deleted canary silence, derived Bay 4 backup code `(24*2)+96 = 144`, 5 supervisor contradictions, and blind chunk-number mapping `A..D → Chunk 1..4`).

**The shock result** ([helios9_4chunk_results.json](file:///mnt/work/AI/hq/labs/kv_bricks/helios9_4chunk_results.json)):
- **Arm 3 (Resident In-Place Rewrite):** **`6/6` (100% manually verified)**, **`0` stale leaks**, true Gold NLL **`0.1672`** vs Native **`0.1416`** (`1.18×`), even though **Chunk 4 and final DeltaNet `S` were NEVER re-decoded after Version A!**
- **Arm 2 (Cold Independent 4-Chunk Assembly):** **`3/6`**, true Gold NLL **`0.3268`** (`2.31×`), `q4` wrong math (`143` vs `144`), `q5` hallucinated *"Chunks 1 and 2 were not provided in the prompt"*, and `q6` collapsed all 4 chunks onto Chunk 4 (`MAP: A=Chunk4 B=Chunk4 C=Chunk4 D=Chunk4`).

**The crucial deduction:** In *both* Arm 2 and Arm 3, Chunk 4's KV was computed **without ever seeing Version B of Chunk 2 or Chunk 3**. Yet Arm 3's Chunk 4 worked `6/6` (`0.167` NLL) while Arm 2's Chunk 4 collapsed (`3/6`, `0.327` NLL). **The ONLY difference was that Arm 3's Chunk 4 had a *warm* steady-state manifold (`pos = 16k`, warm `S` — even with the *wrong* Version A content!), whereas Arm 2's Chunk 4 started *cold* (`pos = 71`, `S ≈ 0`).** *"Wrong warm history beat cold history."*

### Step 3: 10-Layer QSA OOD Geometry X-Ray & Plato's Key Test
That deduction turned independent-chunk assembly into a **representation-frame / access problem** — the exact domain of **Plato's Key** ($T(x) = m_{\text{gold}} + x_\perp + \alpha ((x - m_{\text{src}}) Q R) Q^T$). We added FP32 export and affine-blend transport hooks to [llama-kv-bricks.cpp](file:///mnt/work/AI/hq/labs/kv_bricks/phase45_llama_cpp/llama-kv-bricks.cpp) and ran a **strictly cross-domain OOD** experiment:
- **Fit / Primer Domain:** Unrelated HQ & Orithra **Python code** (`8,967` calibration tokens + `6,788`-tok `kv_cache_coordinator.py` neutral warm primer).
- **Held-Out Test Domain:** **HELIOS-9 sci-fi prose** (`12,036` test tokens, zero overlap).

**What the 10-layer QSA Geometry X-Ray revealed** ([plato_kv_geometry_ood.json](file:///mnt/work/AI/hq/labs/kv_bricks/plato_kv_geometry_ood.json)):
1. **Shallow QSA layers (`L03, L07, L11`) don't drift:** Cold `idx_raw` cosine vs Gold is already **`0.991 / 0.972 / 0.926`** (CKA `0.990 / 0.959 / 0.898`).
2. **A sharp cold-start cliff explodes at the final two QSA layers (`L35–L39`):**
   - **L35:** Cold `K_nope(h0)` drops to `0.392`, `V(h0)` drops to `0.343`.
   - **L39 (final QSA layer):** Cold `idx_raw` craters to **`cos = 0.496` (`CKA = 0.281`, `R² = -0.007`)**, `K_nope` = `0.428`, `V` = `0.455`.
3. **Both the unrelated 6.8k Warm Primer AND Python-fitted OOD Plato's Key massively recovered L35–L39:**
   - **Unrelated Warm Primer alone (zero training!):** L39 `idx_raw` jumped **`0.496 → 0.669` (`+0.173`, CKA `0.281 → 0.437`)**, L39 `K_nope`: `0.428 → 0.560`, L39 `V`: `0.455 → 0.604`, L35 `K_nope`: `0.392 → 0.513`.
   - **Cold + OOD Plato's Key (`proc64`):** L39 `idx_raw` jumped **`0.496 → 0.629` (`+0.133`, `ridge64: 0.650`)**, L39 `V`: `0.455 → 0.605` (`+0.150`).
   - **Combined (Warm + `proc64`):** L39 `idx_raw` reached **`0.692` (`+0.196`)**, L39 `V`: **`0.622` (`+0.167`)**.

**What the causal 8-arm HELIOS-9 evaluation proved** ([plato_kv_helios9_results.json](file:///mnt/work/AI/hq/labs/kv_bricks/plato_kv_helios9_results.json)):
- **Warm-Canonical Extraction (`arm2w_warm_canon`) was the true causal breakthrough:** Every cold arm (`0/4`) collapsed `q6` onto Chunk 4; every warm-canonical arm (`4/4`) nailed **`MAP: A=Chunk1 B=Chunk2 C=Chunk3 D=Chunk4`**, cured `q4 = 144`, cured `q5` reading both Chunks 1 & 2, and slashed Gold NLL `0.3268 → 0.2424` (`lastS`) and KL `4.52 → 1.77 nats`.
- **Plato's Key causal lesson (localize before rotating!):** Applying OOD `proc64` **only to `k_idx_raw`** rescued `q4 = 144` on cold bricks (`3/6 → 4/6`), whereas rotating **all 10 layers of `K_nope` + `V`** with a Python-fitted map *hurt* sci-fi task accuracy (`2/6` cold, regressed `q5` on warm!) because rotating shallow layers `L03–L15` (already `0.93–0.99`) injected cross-domain distortion.

### Step 4: Warm-Canonical Frontier Campaign — `6/6` on HELIOS-9 & Reverse-OOD `34.9k` Acid Test
Removing the shallow K/V rotation and testing both suites ([warm_canonical_frontier_results.json](file:///mnt/work/AI/hq/labs/kv_bricks/warm_canonical_frontier_results.json)):
1. **HELIOS-9 (`18.4k`, 4 independent chunks):** **`h9_warm_lastS_binder_clean`** (Warm `6.8k` + 60-tok Binder, zero Plato rotation) hit **`6/6` (100%!)**, `0` leaks, `NLL = 0.2181`, **`444.2k tok/s` assembly (`41.4 ms`) / `245.7k tok/s` e2e (`74.8 ms`)**. Adding Late-Only (`L35–L39`) Plato `k_idx_raw` matched **`6/6`** (`248.6k eff tok/s`).
2. **Resident-Primer `O(brick)` Extraction Bench:** Parking the `6,877`-tok neutral primer ONCE in VRAM (`552.9 ms`, `~95 MiB`), then decoding 7 independent bricks (`30,569` tok) with zero primer re-decode ran at **`11,017 tok/s`** — *faster* than native prefill (`10,560 tok/s`).
3. **8-File `34.9k` HQ × Orithra Reverse-OOD Primer Sweep** (priming 8 Python files with **HELIOS-9 sci-fi prose**, zero Python in primer!):
   - `primer = 0` (cold): `2/12` strict (`2/12` file), `3/12` `idx_top1`, `BP_NLL = 0.2831`.
   - **`primer = 512` tok (no binder!):** **`8/12` strict (`9/12` file = `75%`, `4×` jump!)**, `6/12` `idx_top1`, `BP_NLL = 0.1573`, **`497k tok/s` assemble / `315k tok/s` e2e**.
   - `primer = 6,800` tok (no binder): `idx_top1` rose to **`7/12`** (vs Gold `9/12`), `BP_NLL = 0.1484–0.1502`, `24Q` = `12/24` file, `21/24` val, `3/6` TH (up from `0/6` cold!).
   - **`primer = 6,800` + leak-free Path Binder (`24Q`):** **`16/24` file (`67%`), `22/24` val (`92%`), `BP_NLL = 0.0575` (`5×` drop!)**, **`487k tok/s` assemble / `307k tok/s` e2e**.

---

## 3. Mechanistic Hypothesis — Why It Works Under the Hood in Qwen4

### 3.1 The Architectural Root Cause (`qwen4exp`)
Inspecting [qwen4exp.cpp](file:///mnt/weights/ai/kv_bricks/llama_exp/src/models/qwen4exp.cpp#L822-L1228):
- **Partial RoPE + Dominant NoPE:** Attention keys are `256`-dim with only `64` RoPE dims (`75%` = `192` dims are **NoPE**). Indexer keys are `128`-dim with `64` RoPE dims (`50%` **NoPE**). Attention values (`256`-dim) and all **30 Gated DeltaNet layers** (`S ∈ ℝ^{32×128×128}`) are **100% NoPE**.
- **Rectified Hard-Threshold Indexer:** `build_qsa_sel` pools `k_idx_raw` in blocks of 4, RMS-norms, rotates, and scores via $\frac{1}{\sqrt{128}}\sum_{h=1}^4 \text{ReLU}(\langle q_h^{\text{idx}}, \bar{k}_b^{\text{idx}} \rangle)$ before selecting the top `2,048` tokens.
- **What cold extraction breaks:** Prefilling Chunks 2..N at `pos = 71` with `S ≈ 0` forces every chunk's header (`### CHUNK k:` / `### FILE: ...`) through Qwen4's **cold-start attention-sink & DeltaNet warm-up transient**. Later RoPE-shifting only rotates the `64`-dim RoPE slice, leaving `192`-dim `K_nope`, `64`-dim `k_idx_nope`, and `V` permanently stamped with *"I am at depth 0, cold start!"* — creating the observed **L35–L39 manifold cliff** (`L39 idx_raw` drops to `0.496`, `CKA 0.281`) and causing all earlier chunk headers to collapse onto the final chunk.

### 3.2 Why the Neutral Warm Primer Fixes It (Hypothesis — Consistent With All Data)
1. **Manifold Entry Across All 40 Layers Simultaneously:** Decoding even `512`–`6,800` tokens of *any* real text before extracting Bricks 2..N moves all **30 DeltaNet states `S`**, all **4 `mHC` hyper-connection streams**, and all **10 QSA attention-sink profiles** out of the cold-start boundary regime into Qwen4's steady-state long-context attractor — so each brick's `K_nope`, `k_idx_raw`, and `V` are **born on the warm manifold** (lifting L39 `idx_raw` `+0.173`, CKA `+0.156`, and `34.9k` indexer top-1 from `3/12 → 7/12`).
2. **Why `512` Tokens Outperformed `6,800` Tokens on Off-Domain Attribution (`9/12` vs `6/12`):** Clearing the cold-start attention-sink spike only takes `~512` tokens (a few hundred tokens of real history), whereas `6,800` tokens of *off-domain* sci-fi prose saturates DeltaNet's slower-decaying heads with sci-fi topic context before Python file #2 starts, AND forces a large negative RoPE shift (`-2,518`) on early files!
3. **Why Query-Time Attention Does the Heavy Cross-Chunk Reasoning:** Both Arm 3 (Resident Rewrite, `6/6`) and Warm-Canonical (`6/6`) prove that **Qwen4 does not need Chunk 4's KV to have attended to Chunk 2's exact content during prefill** in order to do multi-step cross-chunk arithmetic and contradiction detection. As long as each chunk's KV sits on the warm manifold with intact chunk-header identity, the **query tokens** attend across all chunks at query time (`~33 ms` TTFT).
4. **Why Overlapping Code Files (`16/24`) Are Harder Than Distinct Dossier Chunks (`6/6`):** In `code35k`, 8 Python files share near-identical imports/constants (`slot_broker`, `overnight_watchdog`, `overnight_runner`), so value retrieval is `92%` (`22/24`) while exact filename attribution still loses `8/24` when files never shared continuous `S` across file boundaries.

---

## 4. Open Frontier Experiments (Next High-Payoff Tests)
1. **Test `primer = 512` (domain-matched Python vs sci-fi) + Path Binder (+ inline `# [file: ...]` comment tags) on `code35k` 24Q** — since `512` already beat `6,800` on file exactness *without* a binder (`9/12` vs `6/12`), pairing `512` + Path Binder should push independent 8-file bricks well past `16/24` toward `20+/24` at `~315k eff tok/s`.
2. **Phase 5 Gate 1 Fix (Resident Repo `:8090`):** Isolate base-model sync onto its own clean `llama_context` (or fix `llama_set_adapters_lora(ctx, nullptr, 0, nullptr)` adapter-cache invalidation in `llama_exp`) so query-time hot-swapped `36.9 MiB` LoRAs have `KL = 0.000000` on sync.
3. **Re-run HELIOS-9 / `code35k` with standard Qwen4 sampling (`temp=0.6, top_p=0.95`)** in addition to greedy `temp=0` to confirm zero greedy `<think>` repetition loops.

---

## 5. Exact Repro Commands
```bash
# 1. Generate 4-chunk HELIOS-9 dossier (Version A & Version B)
python3 labs/kv_bricks/gen_helios9_4chunk.py

# 2. Run 3-arm HELIOS-9 showdown (Native vs Cold Indep vs Resident In-Place Rewrite)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 scripts/slot_broker.py wrap \
  --owner kv-4chunk-fun --repo /mnt/work/AI/hq --ram-gb 24 --gpu 0 -- \
  /mnt/weights/ai/kv_bricks/llama_exp/build/bin/llama-kv-bricks-4chunk \
  --n-ctx 49152 --max-new 8192 --out-json labs/kv_bricks/helios9_4chunk_results.json

# 3. Capture paired QSA FP32 dumps & fit OOD Plato's Key maps (HQ Python -> HELIOS-9)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 scripts/slot_broker.py wrap \
  --owner plato-kv-cal --repo /mnt/work/AI/hq --ram-gb 24 --gpu 0 -- \
  /mnt/weights/ai/kv_bricks/llama_exp/build/bin/llama-kv-bricks-plato \
  --mode capture_cal --work-dir /tmp/plato_kv_lab
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 \
  /mnt/work/AI/musubi-tuner/.venv/bin/python labs/kv_bricks/fit_platos_key_kv.py

# 4. Run 8-arm OOD Plato's Key & Warm-Canonical showdown on HELIOS-9
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 scripts/slot_broker.py wrap \
  --owner plato-kv-eval --repo /mnt/work/AI/hq --ram-gb 24 --gpu 0 -- \
  /mnt/weights/ai/kv_bricks/llama_exp/build/bin/llama-kv-bricks-plato \
  --mode eval_helios9 --work-dir /tmp/plato_kv_lab --n-ctx 49152 --max-new 4096 \
  --out-json labs/kv_bricks/plato_kv_helios9_results.json

# 5. Run Warm-Canonical Frontier Campaign (HELIOS-9 clean 6/6 + 34.9k 8-file reverse-OOD sweep)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python3 scripts/slot_broker.py wrap \
  --owner warm-frontier --repo /mnt/work/AI/hq --ram-gb 24 --gpu 0 -- \
  /mnt/weights/ai/kv_bricks/llama_exp/build/bin/llama-kv-bricks-warm-frontier \
  --out-json labs/kv_bricks/warm_canonical_frontier_results.json
```
