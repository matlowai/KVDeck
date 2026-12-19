# Module 06 — Cross-Scale & Cross-Modal KV Transport (`CacheBridge X1 → X6`: Euclidean vs. Fisher Geometry)

> **Prerequisites:** [Module 02 (`M02`)](M02_kvb_composition_geometry.md), [Module 05 (`M05`)](M05_jepa_sigreg_and_cow.md), [Math Primer](../APPENDIX_MATH_PRIMER.md), and familiarity with RoPE, LoRA, and softmax self-attention.  
> **Unifying Laws in Action:** **L1 · Honest Measurement** (exposing the Defensive-Gating Mirage) · **L2 · Curved Geometry > Flat Euclidean** (MSE Ridge `3.1%` EM vs. Fisher-KL `96.9%` EM) · **L5 · Behavioral Target > Surface Norm** (downstream predictive KL > Frobenius key distance).  
> **Code Anchors:** `day_box0_x2_glue/x2_glue_lora.py`, `day_box0_x3_long_ctx/x3_long_ctx.py`, `day_box0_x4_e2e_projector/x4_e2e_projector.py`, [`kvlink/arch/base.py`](../../../kvlink/arch/base.py), [`kvlink/chimera/`](../../../kvlink/chimera/__init__.py), [`studio/chimera_voice_ui.js`](../../../studio/chimera_voice_ui.js).  
> **Hands-On Lab:** [`notebooks/M06_cross_scale_kv_transport.ipynb`](../notebooks/M06_cross_scale_kv_transport.ipynb) (pure-NumPy CPU default `<5s`, plus optional `SCALE="cuda_chonk"` CUDA path).

---

## Learning Objectives

By the end of this module you will be able to:
1. Transport Global-attention KV caches from a smaller sender model (`Gemma-4-12B-QAT`) into a larger receiver model (`Gemma-4-31B-QAT`) via DeRoPE alignment, quant-matching, and Sink-Safe SWA repair.
2. Catch the **Defensive-Gating Mirage** using `shuffled + LoRA` and counterfactual **zero-prefix `ΔKL`** before a receiver adapter tricks your benchmark.
3. Explain — intuitively and mathematically — why Euclidean MSE Ridge achieves high key `R²` (`0.34`) yet collapses to **`3.1%`** verbatim needle recall, whereas a **`6.6%` RMS** Fisher-KL rotation vaults Exact Match to **`96.9% / 90.6% / 90.6%`** (`87.5%–90.6%` even under Zero-SWA-Leakage Needle-Free SWA!).
4. Enforce cache-immutability invariants (`max_abs_diff == 0.0`) against real-world framework bugs (`transformers 5.12.1` `layer_types[:-0]`) and map the exact `KVArchAdapter` + `vLLM`/`Helios` seam needed to promote `CacheBridge` from PyTorch research to production serving.

---

## Beat 1 · Core Text: From Flat Euclidean Bridges to Fisher-KL Transport

### 1. Why Cross-Scale KV Transport?

In [Module 04](M04_two_tier_swr_memory.md) we crossed model and tokenizer boundaries using **declarative `L3` text distillation** (`Qwen4-35B → Gemma-4-12B` `+30.2pp`, `3.10×` beyond Gemma-4's native context window). That works wonderfully for declarative summaries, code architecture, and event ledgers — **but Law L4 warns us where prose stops**: verbatim keys, structured tables, dense exemplars, and non-text modalities lose fidelity the moment you squeeze them through an English bottleneck.

Can a **smaller, cheaper sender** (`12B`) prefill a long document (or raw audio/vision stream!) and hand its **actual KV tensors** directly to a **larger receiver reasoner** (`31B`) without re-prefilling the `31B` backbone?

```mermaid
flowchart LR
    DOC["Long Prompt / Audio (p = 0..L-1)"] --> S12["Sender: Gemma-4-12B-QAT (Global Layers)"]
    S12 -->|"1. DeRoPE: R(-theta_S, p)"| K0S["Canonical Keys K0_S, Values V_S"]
    K0S -->|"2. Linear Bridge (W_K, W_V)"| K0L["Projected Keys K0_hat_L, Values V_hat_L"]
    K0L -->|"3. ReRoPE: R(+theta_L, p)"| KPL["Receiver Global KV (10/60 layers)"]
    KPL --> R31["Receiver: Gemma-4-31B-QAT + r=4 Glue LoRA (q_proj, o_proj)"]
    SWA["Sink-Safe Local SWA Tail (50/60 layers)"] --> R31
    R31 --> OUT["31B Reasoning Output (0 native 31B prefix prefill)"]
```

Every arrow in that diagram hides a trap that killed naive attempts in our lab. Let's walk through `Exp X1 → X5` in the exact order those traps surfaced.

---

### 2. Step 1 (`Exp X1`): DeRoPE Alignment, Quant-Matching & Sink-Safe SWA Repair

#### 2.1 Why You Must DeRoPE Before Projecting Keys
In a RoPE model (and Gemma-4's proportional RoPE on Global layers, `partial_rotary_factor = 0.25`, `head_dim = 512`), every stored key vector $k_p$ is rotated by a position-dependent orthogonal matrix $R(\theta, p)$:
$$k_p = R(\theta, p)\, k_0$$

If you fit a single linear map $W_K$ directly from rotated sender keys $k_p^{(S)}$ to rotated receiver keys $k_p^{(L)}$, the map would have to approximate a *position-varying* operator $R(\theta_L, p)\, W_K\, R(-\theta_S, p)$ with a *static* matrix — impossible whenever positions vary or $\theta_S \neq \theta_L$!

Instead, **canonicalize both caches to position $0$** (DeRoPE), project in canonical space, and re-rotate into the receiver's RoPE frame:
$$\hat{k}_0^{(L)} = W_K \Big(R(-\theta_S, p)\, k_p^{(S)}\Big), \qquad \hat{k}_p^{(L)} = R(+\theta_L, p)\, \hat{k}_0^{(L)}$$

In `kvlink/arch/base.py`, `KVArchAdapter.relocate_key_tensor(k, delta_pos=-p)` already encodes this exact orthogonal inverse rotation. On `Gemma-4`, our DeRoPE round-trip verification (`R(+\theta, p) R(-\theta, p) k_p`) hits **`min_cos = 0.999996`** across all Global heads and positions — confirming exact numerical invertibility before fitting a single weight.

#### 2.2 The Quant-Matching Rule (`12B-QAT → 31B-QAT`)
Intuitively, you might expect a higher-precision `12B-BF16` sender to produce cleaner source KV representations than a quantized `12B-QAT` sender. **Wrong.** When the receiver is `31B-QAT`, matching the quantization family (`12B-QAT → 31B-QAT`) beat `12B-BF16 → 31B-QAT` on **`10 / 10` Global layers**!

Why? Quantization-Aware Training (QAT) reshapes activation outliers and channel scaling across layers in a family-consistent geometry. Matching sender and receiver quantization aligns their activation manifolds *before* the linear map even begins.

#### 2.3 Sink-Safe Attention Repair (`15.7×` SWA ESS Fix)
`Gemma-4-31B` is a **50 SWA + 10 Global** hybrid. Only the 10 Global layers carry long-range bridged KV; the 50 Sliding-Window Attention (SWA) layers only attend over a local window (e.g. `1024` tokens).

When you naively stitch a query suffix onto a bridged prefix without preserving the initial **attention sink tokens** (BOS + first few prefix tokens) in the SWA layers, SWA softmax has nowhere to dump excess probability mass. The result is catastrophic **Effective Sample Size (ESS) collapse** — attention concentrates onto arbitrary local tokens, distorting residual stream norms before Global layers ever read them. Preserving the initial attention sinks alongside the local SWA tail (**Sink-Safe Attn-Repair**) restored SWA attention health with a **`15.7×` ESS fix**!

---

### 3. Step 2 (`Exp X2`): Receiver `Glue LoRA` & The Defensive-Gating Mirage

Even with DeRoPE + quant-matching + Sink-Safe SWA, a frozen linear bridge leaves small rotational and scale mismatches in the receiver's Global attention queries and output projections.

#### 3.1 Zero-Regression `r=4` `q_proj + o_proj` Glue LoRA
In `day_box0_x2_glue/x2_glue_lora.py`, we attach a tiny **`3.48 MB`** rank-4 (`r = 4`) LoRA **strictly to `q_proj` and `o_proj`** on the receiver's Global layers — **never `k_proj` or `v_proj`**:
- Because `k_proj` and `v_proj` remain untouched, native KV caches generated by `31B` itself are **bit-for-bit invariant**.
- A scalar runtime gate `gate ∈ {0.0, 1.0}` multiplies the LoRA delta $\Delta W = \text{gate} \cdot (\alpha / r)\, B A$.
- At **`gate = 0.0`**, Base-KV KL divergence on native `31B` requests is **literally `0.000000` nats** — zero regression by construction!
- At **`gate = 1.0`** on transported `12B → 31B` KV, `Glue LoRA` drove bridge forward KL down to **`0.3465` nats** (`Top-5 token agreement = 97.2%`).

#### 3.2 Law L1 Alert: The Defensive-Gating Mirage!
At first glance, `KL = 0.3465` nats looked like an instant victory. **Then we ran the adversarial control (`shuffled + LoRA`) — and caught a classic ML mirage red-handed:**

> [!WARNING]
> **The Defensive-Gating Mirage:** If a receiver LoRA (`q_proj` / `o_proj`) is trained to minimize next-token KL over noisy transported KV, the easiest local minimum is **defensive suppression** — shrinking `q_proj` norms or rotating `o_proj` to *ignore the prefix* and rely on the `31B` model's strong parametric language-model prior!  
> In our `X2` audit, **`shuffled + LoRA` faked a `-67%` KL reduction** despite attending to completely scrambled garbage keys!

How do you make defensive gating mathematically impossible to hide? **Always evaluate the Counterfactual Zero-Prefix `ΔKL` Pair:**

$$\Delta\text{KL}_{\text{vs\_zero}} = \text{KL}(\text{zero\_prefix}) - \text{KL}(\text{mapped} + \text{LoRA})$$
$$\Delta\text{KL}_{\text{semantic}} = \text{KL}(\text{shuffled} + \text{LoRA}) - \text{KL}(\text{mapped} + \text{LoRA})$$

| What a Bridge Actually Does | Raw `KL(mapped+LoRA)` | `KL(shuffled+LoRA)` | Counterfactual `ΔKL_vs_zero` | Semantic `ΔKL_semantic` | Verdict |
|---|---|---|---|---|---|
| **Defensive Gating (Cheating)** | Looks low (`-67%` vs unadapted!) | **Also drops `-67%`!** | `≈ 0` (no better than empty prefix) | **`≈ 0`** (blind to prefix content) | **MIRAGE — KILL** |
| **True Semantic Transport** | Very low | Stays high (or near zero-prefix) | **Large `> 0`** (prefix beats empty!) | **Large `> 0`** (mapped crushes shuffled) | **GENUINE TRANSPORT** |

You will reproduce this exact mirage — and expose it with `ΔKL_vs_zero` and `ΔKL_semantic` — in Experiment 3 of [`M06_cross_scale_kv_transport.ipynb`](../notebooks/M06_cross_scale_kv_transport.ipynb)!

---

### 4. Step 3 (`Exp X3 → X4`): The Euclidean vs. Fisher-KL Revelation

Passing `X2` at short range (`~1k–2k`) still left the make-or-break question for KVDeck: **does a closed-form MSE Ridge bridge carry exact verbatim recall out to `4k / 8k / 16k` tokens, well past the `1024`-token SWA window?**

#### 4.1 The Honest `X3` Boundary (`LENGTH_BOUNDARY`)
In `day_box0_x3_long_ctx/x3_long_ctx.py`, we froze the closed-form Euclidean Ridge projectors:
$$W_K^{\text{MSE}} = \arg\min_W \; \big\| K_0^{(S)} W - K_0^{(L)} \big\|_F^2 + \lambda \|W\|_F^2$$
and tested long-context transfer at `2k`, `4k`, `8k`, and `16k` tokens. The results split sharply along **Law L2**:
- **Distributional / Topic Signal (Alive out to `16k`!):** Even with a modest key reconstruction `R² = 0.34`, the frozen MSE bridge beat the `shuf_r8` shuffled control on **`16 / 16`** long documents, cutting negative log-likelihood by **`-5.59` nats**.
- **Verbatim Needle / Symbol Recall (Collapsed past SWA!):** When asked to retrieve an exact needle/identifier buried past the SWA window, frozen MSE Ridge scored only **`3.1%` Exact Match** (`LENGTH_BOUNDARY`!).

#### 4.2 Minimal Exact Math: Why Euclidean MSE Destroys Softmax Needle Retrieval
Why can a bridge get `R² = 0.34` (or even `0.85` in a clean toy setting!) and carry `-5.59` nats of topic signal, yet fail `96.9%` of exact lookups?

Decompose canonical key space into two orthogonal subspaces:
$$k_0 = \underbrace{k_{\text{topic}}}_{\text{high variance }(\sim 94\%\text{ of }\|k\|_2^2)} \;\oplus\; \underbrace{k_{\text{needle}}}_{\text{low norm }(\sim 6\%\text{ of }\|k\|_2^2)}$$

1. **Euclidean MSE weights every direction equally by raw activation variance:**
   $$\mathcal{L}_{\text{MSE}}(W_K) = \mathbb{E}\big[\|k_0^{(S)} W_K - k_0^{(L)}\|_2^2\big]$$
   Under Frobenius norm + Ridge shrinkage $\lambda \|W_K\|_F^2$, a `10%` relative error on $k_{\text{topic}}$ costs $15\times$ more MSE penalty than a `100%` error on $k_{\text{needle}}$! So `W_mse` spends nearly all of its capacity fitting the high-variance topic/syntax manifold and shrinks the tiny needle subspace toward zero.

2. **Softmax Attention + Downstream Forward-KL weights directions by the Fisher Information Matrix $\mathbf{F}_{\text{attn}}$:**
   $$\mathcal{L}_{\text{KL}}(W_K, W_V) = \mathbb{E}\Big[ D_{\text{KL}}\Big( P_L(\cdot \mid K_L, V_L) \;\Big\|\; P_L(\cdot \mid K_S W_K, V_S W_V) \Big) \Big]$$
   Expanding $\mathcal{L}_{\text{KL}}$ to second order around the optimal bridge $W^*$:
   $$\mathcal{L}_{\text{KL}}(W^* + \Delta W) \approx \frac{1}{2} \operatorname{vec}(\Delta W)^\top \, \mathbf{F}_{\text{attn}} \, \operatorname{vec}(\Delta W), \qquad \mathbf{F}_{\text{attn}} = \mathbb{E}\!\left[ J_z^\top \, \operatorname{Cov}_{p_L}(\phi) \, J_z \right]$$
   where $J_z = \partial z / \partial W$ is the Jacobian of receiver logits $z$ through the softmax attention weights $a_i = \operatorname{softmax}(q^\top k_i / \sqrt{d})$!
   - When the receiver executes a needle lookup, its query $q$ points sharply into the **low-norm needle subspace** with high attention temperature sensitivity $\frac{\partial a_i}{\partial k_j} = \frac{1}{\sqrt{d}} a_i (\delta_{ij} - a_j) q$.
   - The Fisher metric $\mathbf{F}_{\text{attn}}$ therefore puts **enormous curvature** along the exact low-norm needle directions that Euclidean MSE treated as rounding noise!

#### 4.3 The `Exp X4` Breakthrough: A `6.6%` RMS Rotation Changes Everything
In `day_box0_x4_e2e_projector/x4_e2e_projector.py`, we kept `31B` frozen, initialized the **10 Global linear KV projectors** at `W_mse`, and unfroze them directly under **end-to-end `31B` forward-KL** (paired with the `3.48 MB` `r=4` `Glue LoRA`).

The result is one of the sharpest demonstrations of **Law L2 (Curved Geometry > Flat Euclidean)** in the entire KVDeck program:

| Experiment / Arm | Bridge Training Objective | Relative Weight Shift `‖W_kl - W_mse‖_rms` | `2k` Verbatim EM | `4k` Verbatim EM | `8k` Verbatim EM | `16k` Distributional KL | Notes & Controls |
|---|---|---:|---:|---:|---:|---:|---|
| **`X3` Frozen MSE Ridge** | Closed-form Euclidean MSE (`R²=0.34`) | `0.0%` (anchor) | `3.1%` | `3.1%` | `3.1%` | Baseline (`-5.59` nats vs `shuf_r8`) | Carries topic gist (`16/16`), fails exact lookup |
| **`X4` E2E Forward-KL Bridge** | Unfrozen 10 Global linear projectors under `31B` forward-KL | **Only `6.6%` RMS!** | **`96.9%`** | **`90.6%`** | **`90.6%`** | **`-19.9%` KL** | Also cuts always-on native-KV drift **`4×`**! |
| **`X4` Zero-SWA-Leakage (`Needle-Free SWA`)** | Same `X4` weights; SWA layers scrubbed of needle tokens | `6.6%` RMS | **`87.5%–90.6%`** | **`87.5%–90.6%`** | **`87.5%–90.6%`** | — | Proves 10 Global bridged layers carry the needle alone! |
| **Adversarial Control (`Shuffled Global KV`)** | Same `X4` weights; Global keys permuted | `6.6%` RMS | **`0.0%`** | **`0.0%`** | **`0.0%`** | Collapsed | Zero defensive-gating leakage! |

Pause and absorb that number: **`W_K` moved by only `6.6%` RMS from `W_mse`!** You did not need a deep nonlinear adapter, massive fine-tuning, or millions of tokens — the linear bridge subspace *already existed*. Euclidean MSE simply rotated it `6.6%` off the Fisher-critical needle directions; end-to-end forward-KL snapped those exact low-norm directions into alignment!

---

### 5. Systems Reality Checks & Honest Boundaries

#### 5.1 The `transformers 5.12.1` `layer_types[:-0]` Cache-Exactness Lesson
During `X3`/`X4` bring-up on `Gemma-4`, we hit a subtle upstream bug in `transformers 5.12.1`:
- When a config sets `num_kv_shared_layers == 0`, Python's slice `layer_types[:-num_kv_shared_layers]` evaluates to **`layer_types[:-0] == layer_types[:0] == []`** — an empty list!
- That single off-by-zero slice silently disabled SWA layer bookkeeping without raising an exception!

**Standing Systems Invariant (Always Run Before Any KV Experiment):**
Before mutating a single key or attaching a LoRA, run a **native-cache exactness tripwire**: extract the model's native KV cache, re-inject it unchanged through your exact serving/hook path, and assert **`max_abs_diff == 0.0`** on logits (and `KL == 0.000000` at `gate = 0.0`). If an unedited round-trip isn't exact to `0.0`, every downstream number is suspect.

#### 5.2 Honest Research → Production Gap (Blueprint Gap #4)
Unlike Modules `M01–M05` and `M07` (which point directly to production code in `kvlink/studio/` and `helios/`), **`CacheBridge X1–X4` currently lives in standalone PyTorch research scripts** (`x2_glue_lora.py`, `x3_long_ctx.py`, `x4_e2e_projector.py`).

To serve `E2E-Bridge + r=4 Glue LoRA` live inside `Helios` or `vLLM`, three concrete seams must be wired on top of [`KVArchAdapter`](../../../kvlink/arch/base.py):

| Serving Seam | Target Interface | Exact Responsibility |
|---|---|---|
| **1. Canonical Key Relocation** | `KVArchAdapter.relocate_key_tensor()` | Apply `DeRoPE(-p)` on sender Global layers and `ReRoPE(+p)` on receiver Global layers (`10/60` in Gemma-4; proportional `partial_rotary_factor=0.25`). |
| **2. Global-Only Linear Bridge Kernel** | `CrossScaleBridgeAdapter.project_global_kv(k_s, v_s)` | Fused GEMM `(W_K, W_V)` over the 10 Global layers (`~40 MB` FP16 weights total), writing directly into receiver paged KV arena while leaving the 50 SWA layers untouched (Sink-Safe local prefill only). |
| **3. Per-Request Gated `r=4` Glue LoRA** | `vLLM` Punica / `Helios` LoRA hook on `q_proj + o_proj` | Toggle `gate = 1.0` strictly for bridged requests and `gate = 0.0` for native requests — guaranteeing **`0.000000` native Base-KV KL** at multi-tenant serving time! |

#### 5.3 Cross-Modal Audio KV Grafting (`Study Protocol C · Exp X5` — `PARTIAL` / `AUDIO_GRAFT_BREAKTHROUGH_PROVEN`)

`Gemma-4-12B-QAT` ships with a native audio encoder; `Gemma-4-31B-QAT` is audio-free (no native audio encoder). What happens when `12B` prefills raw `16 kHz` spoken clips (`48` speaker-, content-, and repo-disjoint test clips across `4` unseen Kokoro voices & `4` unseen repos) and hands **only its 10 Global KV layers** to audio-free text-only `31B` — with **`0` audio bytes, `0` audio tokens, and `0` transcript bytes** ever entering `31B` (`31B` SWA sees clean code only)?

- **Stage A (Zero-Shot Frozen `X4` Text Bridge, `0` gradient steps):** Immediately won **`24/24`** C1 Answer NLL vs. shuffled (`-1.604` nats) and matched the text bridge on leak-free C2 Short-Answer EM (**`33.3%`** vs. `4.2%` shuffled), while verbatim C1 EM stayed at `2.1%`. Layer-wise geometry explained *why*: in `12B`, early Global layers **`L5 / L11`** live in acoustic coordinates (`mean_cos = 0.14–0.16`, `Sub16 = 0.04`), whereas mid-to-late Global layers **`L17–L47`** converge onto the text-semantic manifold (`CKA = 0.865–0.918`, `mean_cos = 0.640–0.805`)!
- **Stage B (`18.1 min` Linear Audio Alignment on `64` Disjoint Clips, `26.59 GB` peak, `0.00000000` `gate=0` Base-KV KL):** Aligning the `125M` linear projector across `L5/L11` vaulted audio-free `31B` to **`95.83% (46/48)` C1 spoken verbatim EM** (`0.00%` shuffled, `NLL 0.031`), **`75.00% (18/24; 79.2% F1)` leak-free C2 SA EM** (`4.17%` shuffled), and **`83.33%` C2 MC EM** (`37.5%` shuffled; direct-answer `MeanGen = 4.83`, `MaxGen = 22`, `Cutoffs = 0`).

| Stage & Arm (`48` Held-Out Disjoint Spoken Clips) | C1 Spoken Verbatim EM ↑ | C1 Ans NLL | **C2 SA EM / F1** *(Leak-Free!)* ↑ | C2 MC EM | `gate=0` Base-KV KL | Notes & Controls |
|---|---:|---:|---:|---:|---:|---|
| `oracle_12b_audio` / `oracle_31b_text` | `100.0%` / `100.0%` | `0.002` / `0.000` | `95.8%` / `100.0%` | `100.0%` / `100.0%` | — | Native Oracles |
| Stage A `global_zero` / `shuf_e2e_audio_ctrl` | `0.0%` / `0.0%` | `4.467` / `3.894` | `4.2%` / `4.2%` | `33.3%` / `95.8%`* | `0.00000000` | *Adversarial catch: Stage A `c2_mc` text-prior leak!* |
| Stage A Zero-Shot `x4_linear` (`0` audio steps) | `2.1%` | `2.290` (`24/24`) | `33.3%` (`31.6%` F1) | `87.5%` | `0.00000000` | Proves `L5/L11` acoustic → `L17–L47` semantic shift |
| Stage B Ctrl `x5_stageB_shuf_audio_ctrl` | **`0.0%`** | `8.309` | **`4.2%`** (`14.6%` F1) | `37.5%` | `0.00000000` | Clean Stage B negative control |
| **Stage B `x5_stageB_audio_align` (`18.1 min`)** | **`95.83% (46/48)`** | **`0.031`** (`24/24`) | **`75.00% (79.2% F1)`** | **`83.33%`** | **`0.00000000`** | **`PARTIAL` (`AUDIO_GRAFT_BREAKTHROUGH_PROVEN`)** |

> [!WARNING]
> **Two Honest Law L1 Catches from `Exp X5`:**
> 1. **Text-Prior Leakage Caught by Shuffled Control:** In Stage A, `shuf_e2e_audio_ctrl` scored **`95.83%`** on `c2_mc_em` (valid-norm mismatched Global KV kept `31B` fluent enough to pick the best engineering MC option from `code_snippet` alone!). Foregrounding leak-free open-ended C1 (`0.0%` shuf → `95.83%`) and C2 SA (`4.17%` shuf → `75.00%`) eliminated the shortcut completely.
> 2. **Single-Checkpoint Raw-Code Retention Drift (`PARTIAL` Verdict):** Training Stage B on `~1.4k` chat-formatted clips without `2k/4k` raw code-copy replay lifted chat-text recall (`70.8% → 87.5%`, C2 SA `33.3% → 95.8%`), **but** dropped raw non-chat `X4` code retention to **`78.1% (2k) / 84.4% (4k) / 59.4% (8k)`** (below our `>=85%` single-ckpt gate). Production fix: dispatch a dedicated `125M` linear Audio-Bridge adapter alongside the frozen `X4` text bridge (both guaranteed `0.00000000` Base-KV KL at `gate = 0.0`).

#### 5.4 Closed-Form Speed Limit (`Phase 5.5e · Exp X6` — 5-Second Fisher-Weighted Ridge · **`PARTIAL_WIN`**)

Can we skip `Exp X4`'s end-to-end backprop loop altogether and recover verbatim recall via a **5-second closed-form Fisher / Attention-Sharpness weighted Ridge solve** (`W = (X^T D_F X + λI)^{-1} X^T D_F Y`) on strictly repo-disjoint `code[:12]` calibration data, tested on the exact `Exp X4` unseen OOD `2k / 4k / 8k` suite (`96` targets total, `gate = 0.0` Base-KV KL = **`0.00000000`**, all 3 shuffled controls = **`0.0%`**)?

| Closed-Form Arm (`+` Frozen `X3` `r=4` Glue LoRA; `0` Projector SGD) | Solve Time | Standard SWA `2k / 4k / 8k` | **Needle-Free SWA `2k / 4k / 8k`** (`0` SWA bits!) | Pooled NF (`96`) | Key Takeaway |
|---|---:|---:|---:|---:|---|
| `uniform_ridge_lam05__x3_r4` *(X3 heavy shrinkage)* | `7.17s` | `18.8% / 18.8% / 6.2%` | `6.2% / 9.4% / 0.0%` | `5/96 (5.2%)` | Over-shrinkage amputated needle directions |
| `uniform_ridge_lam002__x3_r4` *(25× lower λ control)* | `3.80s` | `46.9% / 59.4% / 37.5%` | `43.8% / 46.9% / 34.4%` | `40/96 (41.7%)` | `+35/-0` (`p=5.8e-11`) just from fixing λ! |
| **`fisher_attn_sharpness_ridge__x3_r4` (WINNER)** | **`4.98s`** | **`59.4% / 65.6% / 40.6%`** | **`46.9% / 59.4% / 40.6%`** *(`93.8%` Port @ `4k`!)* | **`47/96 (49.0%)`** | **Clears `>=50%` 4k NF gate!** Beats `lam002` **`+8/-1` (`p=0.0391`)** |
| `fisher_grad_tok` / `fisher_grad_diag` *(1-pass bwd)* | `13.7–15.9s` | `50.0% / 56.2% / 21.9%` | `34.4% / 46.9% / 21.9%` | `33/96 (34.4%)` | Noisy 1-pass gradients overfit `512`-tok cal (`8k` drop) |
| `x4_e2e_linear_ref` *(Multi-Layer E2E Forward-KL Ref)* | SGD | `96.9% / 90.6% / 90.6%` | `93.8% / 90.6% / 84.4%` | `86/96 (89.6%)` | Required for multi-token `Tag` compounding across 10 layers |

**Mechanistic Lesson (`PARTIAL_WIN`):** `4.98s` forward **Attention-Sharpness Ridge** jumps `31B` from `5.2% → 49.0%` Needle-Free SWA (`+42/-0`, `p = 4.55e-13`; **`93.8%` Port EM at `4k`**) with zero backprop, **beating** both heavy shrinkage and 1-pass backward-grad Fisher — yet honestly misses the strict `>= 70%` `2k` gate (`59.4%` Std / `46.9%` NF) because layer-independent Ridge cannot model multi-layer compounding on multi-token alphanumeric `Tag` strings (`43.8% / 37.5% / 6.2%` vs `X4` `93.8% / 87.5% / 81.2%`). **Production lock:** initialize bridges with `4.98s` `fisher_attn_sharpness_ridge`, then finish with short multi-layer E2E forward-KL (`X4`) when `>90%` multi-token recall is required!

#### 5.5 Checkpoint 8 Update · Cross-Generation Audio Wall (`Exp X5-Qwen4-v2`) & Hybrid Layer Division (`Exp X7`)

Two Checkpoint 8 experiments sharply bound where linear KV transport succeeds versus where architectural geometry intervenes:

1. **Cross-Generation Audio→Text Wall (`Exp X5-Qwen4-v2` & `Exp X5-Qwen4-v3` Honest `KILL`, Table 102):** Whereas within-family `Gemma-4-12B → Gemma-4-31B` audio KV grafting (`Exp X5`, §5.3 & `X5-v2`, Table 74: `97.9%` clean / `93.75%` `+6 dB` C1) succeeded cleanly, attempting direct cross-generation KV grafting from `MOSS-Audio-8B` *(Qwen3)* into frozen hybrid **`Qwen4-35B-A3B`** (`30` GDN + `10` QSA) hit a hard low-data lexical wall. In **`Exp X5-Qwen4-v3` (Table 102, `147M`-param 2-layer SwiGLU + 6-layer Softmax Fusion + `N`-scaled `SIGReg` + `r=4` QSA Glue LoRA, `24` train / `24` disjoint test clips, `max_new = 0`, `Cutoffs = 0`)**:
   - **Zero-Harm & Exact Depth Alignment Passed:** `G1 = PASS` (`0.000000` `gate = 0` KL, `16/16` `code2k` retention, `0.0` 30-GDN drift, `7.89 ms` 80 ms stream), and per-layer `LayerNorm(4096)` unlocked exact **`1:1` monotonic diagonal depth routing** (`QSA L3→L2 [0.407] .. L39→L35 [0.437]`).
   - **Honest `KILL` (`G2/G3 FAIL`) + Isotropic `SIGReg` Prosody-Whitening Discovery:** Aligned `SwiGLU` (`2.63 / 3.10` C1/C2 NLL) tied the **Shuffled Audio-KV Control** (`2.65 / 2.97` NLL, Wilcoxon **`p = 0.1731`** — zero clip-specific lexical transfer!). Crucially, untargeted isotropic `SIGReg` actively **whitened prosody** (`SwiGLU-SIGReg` dropped `para24` AUROC to `0.6875`, whereas the **`Matched Linear L7` baseline held `0.8333` / `QSA L3 0.8889`** vs. shuffled `0.7130`, confirming `X5-Qwen4-v2`'s `L7 = 79.2%` prosody signal).
   - **Design Rule & Tag-Free Audio-KV Breakthrough (`Table 116`, `C-CH3LOOP`):** Use direct linear KV bridges (`X4`/`X5-v2`) strictly **within a shared model family** for low-data lexical transfer. Crucially, removing Table 102's untargeted isotropic `SIGReg` unlocked a **`911.62 KB` tag-free `[L2,L7,L15]` Audio-KV prosody projector (`Table 116`)** that causally steers frozen `Qwen4-35B-A3B` policy action logits (`para24` **`70.83%` 1-Tok / `0.9051` AUROC**; 100% speaker-disjoint `ood_vctk16` **`56.25%` / `0.7552` AUROC**; **`p < 0.01` vs. ALL 3 negative controls** on both splits!) at **`0.0%` calm false-fire (`0.000000` KL)**, **`16/16 (100%)` `code2k` retention (`ΔCode_NLL = +0.000000`)**, and **`0.0` `30`-GDN drift** — with an honest **`PARTIAL` (`G3 = FAIL` on Span `>= 60%`)** catch that Table 78's text-calibrated `CH3-v2` `L15` gate (`tau = 56.93`) stayed dormant (`11.61 → g_ch3 = 0.0000`) on neutral-text audio turns (so neutral-text audio coupling must gate from the Audio-KV internal calm gate!).
   - **Historic Breakthrough — `PlatoEar (MOSS-0.6B → Qwen4-35B)`: Open-Vocabulary Direct Neural Audio Hearing Directly on Frozen `Qwen4-35B-A3B-NVFP4` (`Tables 155 → 163`):** Why did `Exp X5-Qwen4-OpenVocab` (`Table 155`, `31.9 MB` temporal projector) stall in a domain-prior basin (`0%` EM, `p = 0.161 / 0.051` vs. shuffled despite `0.00000000` `code2k` KL)? Because slow Python-loop `40 × 256`-expert NVFP4 MoE passes capped `22.5 min` to only `96` optimizer steps (`~0.75 h`). **Table 163 (`Exp X5-Qwen4-OpenVocab-v2`, predecessor to `PlatoEar v0.3-alpha` `52 MB`) shattered the cross-generation wall** via **Stage-1.5 Continuous CTC-Manifold Pre-Alignment** directly against frozen `Qwen4.embed_tokens` (`< 1.5 GiB` VRAM, **`1,000×` faster**, `3,772` clips / `10.59 h` / `49` spks in `394.8 s`) followed by just `49` Stage-2 MoE polish steps (`12.1 min`) — shipping a **`45.42 MB` BF16 bridge (`23.82M` params, Apache-2.0)** with **no Whisper, no speech-to-text stage, no discrete text at inference, and `0` `Qwen4` weight updates**:
     - **Exact Text-Only Parity:** `code2k` `base_kv_kl_max = 0.00000000`.
     - **100% Unseen Speakers (`eval_unseen_spk`, `n = 32`):** **`C1 NLL = 0.6395` (`-5.03 nats` vs. `5.67` shuf / `5.57` slot-zero, `p = 2.33e-10`)**, **`34.38%` (`11/32`) exact verbatim sentence EM** (`0.0%` shuf/zero; Word F1 `0.7211`), **`75.00%` C2a Next-Word QA EM** (`0.391` NLL vs. `9.38%` shuf), and **`93.75%` C2b Keyword Yes/No (`AUROC 0.988`** vs. `53.1%` / `0.475` shuf)!
     - **Unseen Sentences (`eval_unseen_utt`, `n = 32`):** **`C1 NLL = 0.7285` (`-5.33 nats`, `p = 2.33e-10`)**, `WER = 0.2442` / Word F1 `0.8196` / `18.75%` exact EM, **`78.12%` C2a QA**, and **`81.25%` C2b (`AUROC 0.928`)**!
     - *Honest Remaining Gap (Table 163):* Because Stage-1.5 was pure lexical CTC, C3 prosody (pitch/pace) stayed near chance (`43.8–56.3%`) and 2–3 clips showed CTC-spike stutter-duplication (unseen-spk WER `0.4922` despite `0.6395` NLL) — motivating decoupled `<prosody_tokens>` + MOSS DeepStack `[8, 16, 24]` + `420 KB CH3-v2` without lexical interference!
2. **Strict QSA vs. GDN Functional Split (`Exp X7` — `100%` QSA-Only vs. `0%` GDN-Only):** On verbatim lexicon / exact-lookup composition in hybrid `Qwen4`, isolating the **`10` QSA full-attention layers (`gamma_gdn = 0.0`)** achieved **`100%`** verbatim recall with **`3.24×` NLL sharpening** (`kvlink/keystone_kvb.py::apply_gdn_damping`), whereas relying on **`GDN-only` (`30` recurrent layers)** collapsed to **`0%`**. Combined with `Keystone-KVB` (`Protocol W3` `24/24` PASS, `Protocol W3b` `0% → 80% / 70%`, originated from `roycho87/geiru_context_suite`), this locks the hybrid serving invariant: **reweight QSA/full-attention layers ONLY (`Keystone-KVB`), and damp composed GDN states (`gamma_gdn ∈ [0.0, 1.0]`) on exact-lookup workloads so recurrent gist never smears verbatim retrieval.**

---

### 6. Acoustic Stress-Testing, Click-Free Expressive Audio, Self-Gating QSA & The `kvlink/chimera/` 6-Organ Voice Operating Model

> [!NOTE]
> **Alpha / Research Preview Caveat:** While every acoustic stress check, `CH3-v2` self-gate sweep, and pure-Python `kvlink/chimera/` unit test carries paired negative controls (`gate = 0` exact `0.000000` KL, shuffled audio controls, zero-GPU loopback echo), the full live multi-organ `Chimera` voice stack is **alpha research software** still undergoing real-room hardware generalization, live-mic multi-turn stress testing, and independent proofing across non-Blackwell GPUs/CPUs.

Once cross-modal KV grafting (`X5`) and prosodic side-channels worked in clean studio conditions, four real-world deployment questions remained: *Does audio KV grafting survive loud hardware fan noise and reverberant rooms? Can streaming neural audio output carry rich vocal expression without clicks or speaker-identity drift? Can a tiny QSA adapter steer `Qwen4-35B-A3B` on untagged prompts with literally `0.000000` Base-KV KL and zero external hooks? And how do all six organs compose cleanly into a real full-duplex browser-mic runtime?*

#### 6.1 `Exp X5-v2` Fan-Noise Immunity & `Duplex-JEPA` Operating Floor (Table 74)
Evaluating the shipped `243.48 MiB` `Exp X5-v2` bridge + `1.27 MiB` `Duplex-JEPA` (`0.148 ms`) across synthetic hardware fan noise (`78%` pink + `22%` PC-fan) with **zero retraining**, **zero audio bytes entering audio-free `31B`**, **`gate = 0` Base-KV KL = `0.00000000` (`12/12`)**, and **`256/256` NLL wins vs. shuffled** revealed **`0.00 pp` bridge noise degradation all the way down to `+6 dB` fan noise**:

| Acoustic SNR (`78%` Pink + `22%` PC-Fan) | `Exp X5-v2` C1 Verbatim (`48`) *(vs. `12B` Oracle)* | `Exp X5-v2` C2 SA (`24`) *(vs. Shuf)* | Unseen VCTK QA (`16`, 4 Accents × 4 Emotions) *(vs. `12B`)* | `Duplex-JEPA` `bargein_000s` AUROC / PostAUROC | `Duplex-JEPA` Recall (`8`) & Calm Exact `α = 0` |
|---|---:|---:|---:|---:|---:|
| **Clean** | **`97.92%` (`47/48`)** *(100.0%)* | **`83.33%` (`20/24`)** *(0.0%)* | **`81.25%` (`13/16`, F1 `84.2%`)** *(87.5%)* | **`0.7009 / 0.7346`** *(+11.3 pp vs. RMS)* | `5/8` (`141 ms`) · **`97.18%`** |
| **`+20 dB`** | **`97.92%` (`47/48`)** *(100.0%)* | **`83.33%` (`20/24`)** *(0.0%)* | **`81.25%` (`13/16`, F1 `85.7%`)** *(87.5%)* | **`0.6790 / 0.6916`** *(+6.9 pp vs. RMS)* | `5/8` · **`96.99%`** |
| **`+12 dB`** | **`100.00%` (`48/48`)** *(beats `97.9%`!)* | **`79.17%` (`19/24`)** *(0.0%)* | **`75.00%` (`12/16`, F1 `79.5%`)** *(81.3%)* | **`0.6799 / 0.6873`** *(+3.3 pp vs. RMS)* | `5/8` · **`98.50%`** |
| **`+6 dB` (Heavy Fan — Operating Floor)** | **`93.75%` (`45/48`)** *(exact `0.00 pp` tie `93.8%`!)* | **`83.33%` (`20/24`)** *(0.0%)* | **`75.00%` (`12/16`, F1 `77.5%`)** *(exact `0.00 pp` tie `75.0%`!)* | **`0.7170 / 0.7090`** *(+5.6 pp vs. RMS)* | `5/8` (`46 ms`) · **`98.50%`** |
| **`0 dB` (Cliff — Fail-Safe Silence)** | — | — | — | `0.6503 / 0.6769` *(-2.0 pp vs. RMS)* | `2/8` · **`97.56%`** *(safe silence!)* |

> [!NOTE]
> **Honest Noise Scope (`Exp X5-v2`):** Down to `+6 dB`, the linear KV bridge tracks the native `12B` audio oracle with **`0.00 pp`** relative loss on both C1 verbatim (`93.75% == 93.8%`) and unseen VCTK QA (`75.0% == 75.0%`, with whispered OOD QA holding `3/4 = 75%`). Strict multi-word rare key-phrase verbatim accuracy on unseen VCTK speakers dropped `56.25% → 31.25%` at `+6 dB` (vs. `87.5%` `12B` Oracle, `0.0%` shuffled) on unrepeated phonetic near-misses, and `Duplex-JEPA` cleanly falls back to safe silence (`97.56%` exact `α = 0`) at the `0 dB` cliff rather than false-triggering.

#### 6.2 Click-Free `StatefulCausalStreamDecoder`, Single-Speaker `p302` Expressive Cure & Real-Room `RT60` Reverb (Tables 84 & 87)
Closing the full-duplex voice loop (paired with `CH1` Speculative Predictive Listening: **`299.15 ms` / `5.22×`** Hippo EOS→Audio, `351.90 ms` / `4.43×` strict, **`8/8`** plot-twist `SIGKV` `p = 0.0078`, and **`0/8` vs. `7/8`** real `Nemotron-3` thinking-pause false interrupts `p = 0.0156`) surfaced three clean audio engineering discoveries:

1. **Click-Free Streaming Audio (`StatefulCausalStreamDecoder`, Table 84 — 3 Exact Upstream `MOSS-TTS-Realtime` Bugs Fixed):** Upstream `MOSS-TTS-Realtime`'s `AudioStreamDecoder` produced audible clicks and a `3.125 Hz` comb-filter reverb because of three concrete bugs:
   - **(a) Per-chunk causal conv/KV reset:** Unless wrapped inside **`with codec.streaming(batch_size=1):`**, the upstream decoder wiped causal conv/KV state every `320 ms` chunk (wrapping it delivered a **`+120.24 dB`** SNR cure!).
   - **(b) Overlap-tail re-emission:** Upstream `_apply_crossfade()` re-emitted already-yielded overlap tail samples (`+960` duplicate samples/chunk = `3.125 Hz` comb-filter reverb).
   - **(c) 32-channel RVQ transpose bug:** Passing `32`-channel RVQ tokens into `MossTTSRealtimeProcessor._normalize_audio_tokens()` triggered an upstream transpose bug — pinning **`num_quantizers = 16`** eliminated it cleanly.
   Fixing all three in `StatefulCausalStreamDecoder` (`TTFA = 133.1–188.0 ms`, `RTF = 0.2308` [`4.31×` RT]) achieved **`+116.61 dB`** streaming SNR with **`0` duplicate samples**, **`0/56` clicks**, and **`0` clipped samples** across all 6 expressive styles (`calm`, `urgent`, `hushed`, `warm`, `skeptical`, `excited`; `13.03 dB` multi-speaker dynamic span, `20/20` paired Wilcoxon `p = 1.91e-6`, Mann-Whitney `r = 1.0000`, `p = 6.80e-8`).
2. **Single-Speaker `p302` Identity-Preserving `CH4` Cure (Table 87, Track 2):** Direct ears-on inspection of the multi-speaker `CH4` palette revealed that different style reference clips subtly shifted speaker timbre alongside affect. Replacing them with single-speaker expressive references from **one voice (`CSTR VCTK p302`)** delivered a **`10.74 dB` RMS dynamic span** (`-28.54 dB` hushed → `-17.81 dB` urgent = `82.4%` of the multi-speaker span from ONE voice, `28.8 Hz` `F0` span, `710 Hz` centroid span, `0/20` clicks, **`16/16` Wilcoxon `p = 3.05e-5`**, mean `Z = 10.53 σ`) while locking speaker identity tightly (**`MOSS-Audio-8B` neural cos `0.8125` vs. `0.7247`, `p = 6.28e-7`**; vocal-tract MFCC cos `0.9600` vs. `0.8921`, `p = 4.35e-4`).
3. **Live Acoustic Sarcasm/Affect & Real-Room `RT60` Sensing (`D10-v2` / `D10-v3`, Tables 57, 60, 69 & 87):** Extracting a 4-view acoustic representation from frozen `MOSS-Audio-8B` (**`L7 + L2 + Δ[L7 - L0] + L15`**, nested 24-fold LOO **`83.33%`**, Macro-AUROC **`0.9583`**, `0/6` `Reverse-REAP α=0` Calm FAR) lifted live real-`.wav` contradiction affect to **`77.78%` (`14/18`, `+77.8 pp`, `p = 1.22e-4`, `0.000000` KL on calm, `100%` lexical EM)** inside the live `Qwen4-35B` + `.kvcore/` `RetconShear` *(B10)* + `MOSS-TTS-Realtime` loop at **`1,109.5 ms` mean / `701.9 ms` min Glass-to-Glass** (Table 60). Adding a single 3-second neutral room mic-check (**`D10-v3`**, `x - μ_spk_neutral + μ_train_all`, zero retraining) jumped unseen-speaker accuracy to **`93.75%` clean / `100.0%` (`16/16`) under `+12 dB` fan noise** (Table 69) and held **`93.8%` (`15/16`)** across all 3 clean reverberant rooms (`RT60 ∈ {0.00, 0.35, 0.65 s}`, `AUC 0.984–1.000`, Table 87); under compound `+12 dB` fan + reverb, `D10-v3` scored **`100.0%`** (`0.00 s`), **`81.2%`** (`93.8%` 4-clip, `0.35 s` office), and **`56.2%`** (`87.5%` 4-clip, `0.65 s` `-9.3 dB` DRR far-field boundary), while frozen `Duplex-JEPA` preserved **`>= 96.26%` Calm exact `α = 0`** across all 6 room/noise conditions.

> [!IMPORTANT]
> **Honest Mechanistic Distinction (Serialized Side-Channel vs. Tag-Free Latent Steering vs. Raw Audio KV Graft):** Never conflate KVDeck's three distinct audio-conditioning routes:
> - **`D10-v2 / D10-v3` (Tables 57, 60, 69, 87):** Frozen `MOSS-Audio-8B` emits a **serialized prosody tag / side-channel cue** into the Brain prompt (strictly suppressed `α = 0` on calm turns → `0.000000` KL calm) — **NOT** raw audio KV injection.
> - **`CH3-v2` (§6.3, Table 78) & Tag-Free `[L2,L7,L15]` Audio-KV (§5.5, Table 116):** **Tag-free latent steering** directly inside `Qwen4-35B-A3B` (`441 KB` mid-stack QSA `[L15, L19, L23]` `v_proj + o_proj` self-gate OR `911.62 KB` `[L2,L7,L15]` Audio-KV prosody projector: zero prosody tags in prompt, `0.000000` Base-KV KL, `16/16` `code2k`, `p < 0.01` vs. all 3 negative controls; note Table 116's `PARTIAL` catch where `CH3-v2`'s text-calibrated `L15` gate `tau=56.93` stays dormant on neutral-text audio turns).
> - **`Exp X5-v2` (§5.3 & §6.1, Tables 74, 157, 160, 165) & `PlatoEar (MOSS-0.6B → Qwen4-35B)` (`Exp X5-Qwen4-OpenVocab-v2/v3`, §5.5, Table 163):** **True Direct Neural Audio hearing** — either within-family raw Audio-KV grafting (`Gemma-4-12B → audio-free 31B` 10 Global layers, `0` audio bytes or transcripts entering `31B`) or continuous `MOSS-Audio-8B → Qwen4-35B-A3B` Stage-1.5 embedding-manifold bridging (`45.42 MB` → `52.41 MB` `PlatoEar`, `0.00000000` `code2k` KL). **Hard Rule `#8`:** ZERO cascaded `ASR/Whisper -> LLM -> TTS` pipelines qualify as Chimera neural fusion — every Direct Neural Audio run must pass AST + runtime anti-cheat verification (`whisper_imported=False`, `asr_calls=0`, `caller_transcript_passed_to_llm=False`, `gate=0 KL=0.00000000`).

#### 6.3 `CH3-v2`: `441 KB` Full-Rank Self-Gating QSA `[L15, L19, L23]` Adapter & The Sparse-MoE Discrete Router Floor (Table 78)
Can a sub-`500 KB` closed-form linear adapter attached strictly to `Qwen4-35B-A3B`'s causally localized mid-stack QSA attention layers **`[L15, L19, L23]`** (`v_proj + o_proj` only — localized via real 10-layer QSA block-swap `[L19 -43.2%, L15 -43.1%, L23 -16.3%]`, leaving all `256` MoE experts, `Q/K`, and `30` GDN layers strictly frozen; solved in a single pass with `max_new = 0`, FP64 Cholesky `6/6` SPD, KKT `1.58e-15–2.16e-14`, **`0` SGD steps**) steer **untagged** prompts *without* any external detector hook and *without* touching native calm/code fidelity?

| `CH3-v2` Variant (`5,037` Unseen Calm/Code Toks + `25` Untagged 4-Class Fire) | `G1` All-Calm Base-KV KL (`mean / p95`) | `ΔCode_NLL` (`4,324` t) | `G2` OOD Silencing | `G3` All-25 Win / KL Red. | Specificity (True − Deranged) | `G3` `para9` Win / KL Red. |
|---|---:|---:|---:|---:|---:|---:|
| **`gate = 0` Invariant** | **`0.000000 / 0.0`** | **`0.000000`** | — | — | — | — |
| `v1_repro` (`N=539`, `r=4`, `13%` rank) | `0.1846 / 0.7571` | `-1.24%` | `0.88×` (`FAIL`) | `14/25` (`-28.55%`) | `-0.81%` | `7/9` (`-35.40%`) |
| `v2_lam20` (`N=25,697`, `r=8`, `4096/4096` full-rank) | `0.0883 / 0.3390` | `-0.19%` | `3.01×` | **`16/25` (`+64.0 pp`, `-30.32%`)** | **`+12.38%`** | `6/9` (`-37.86%`) |
| `v2_lam300` (`r=8`, Un-Gated `G2` PASS) | `0.0706 / 0.2896` | `-0.16%` | **`7.14×` (`PASS`)** | `15/25` (`+60.0 pp`, `-12.08%`) | `+1.73%` | `6/9` (`-7.04%`) |
| `v2_lam1000` *(exposes Sparse-MoE discrete router floor)* | `0.0701 / 0.2869` | `-0.10%` | **`8.68×` (`PASS`)** | `7/25` (`+0.38%`) | `-0.37%` | `2/9` (`-3.33%`) |
| **`v2` + Internal Mahalanobis Self-Gate (`441.06 KB`, `0` ext. hooks!)** | **`0.000000 / 0.0`** | **`0.000000`** | **`∞` (`PASS`)** | **`14/25` (`+56.0 pp`, `-6.95%`)** | `-4.33%` | `5/9` (`-2.45%`) |
| **`v2` + External `D10-v2` Gate (`420.01 KB`)** | **`0.000000 / 0.0`** | **`0.000000`** | **`∞` (`PASS`)** | `13/25` (`+52.0 pp`, **`-29.67%`**) | **`+14.98%`** | `4/9` (**`-34.26%`**, **`+27.11%`** gap) |
| `neg_random_orthogonal_control` | `0.2253 / 0.9374` | `-0.43%` | `0.99×` (`FAIL`) | `4/25` (`+26.51%` WORSE) | — | `2/9` (`+6.46%` WORSE) |

**Two Sharp Mechanistic Discoveries (`Table 78`):**
1. **The Sparse-MoE Discrete Router Floor:** Scaling calm calibration from `N = 539` (`13%` rank) to **`N_calm = 25,697` (`6/6` full-rank `4096/4096`)** cured un-gated OOD silencing (`0.88× → 8.68×`) and specificity (`-0.81% → +12.38%`), **yet un-gated `G1` hit a hard `0.0701` KL floor even at `λ = 1000`**! Why? In a Sparse-MoE backbone (`Qwen4-35B-A3B`), even an infinitesimal non-zero residual perturbation flips discrete top-$k$ router assignments on boundary tokens, creating a step-discontinuity that smooth Ridge shrinkage cannot zero out.
2. **Strictly-Causal `441 KB` Internal Mahalanobis Self-Gate (`G1 = 0.000000`, `G2 = ∞`, `0` External Hooks):** Embedding a tiny causal Mahalanobis dead-zone self-gate directly inside the `441.06 KB` adapter zeroes the residual cleanly on calm/code tokens — delivering **`0.000000` Base-KV KL** across `5,037` unseen tokens, **`0.000000` `ΔCode_NLL`** across `4,324` code tokens, **`G2 = ∞`**, **`0/12`** shuffled false-fires, and **`+56.0 pp`** (`14/25`) untagged 4-class steering with **zero external hooks** (plus direct-response action-token lift `19/25 = +76.0 pp`, `+13.93%` prob lift: `barge_in +226.2%`, `hushed +83.0%`, `urgent +47.5%`). When an external `D10-v2` acoustic gate is available, pairing it with the `420 KB` pure LoRA preserves `0.000000` KL and `G2 = ∞` while sharpening specificity to **`+14.98%`** (`+27.11%` on `para9`).

#### 6.4 The `kvlink/chimera/` 6-Organ Voice Operating Model (`chimerad`, `SpeculativeTurnState`, `<say>` Normalizer & Studio `chimera_voice`)
To turn these bridged audio/QSA mechanisms into a concrete, testable runtime without forcing eager GPU imports, [`kvlink/chimera/`](../../../kvlink/chimera/__init__.py) ships a pure-Python stdlib **6-organ voice operating model** (`chimerad`) wired directly into **KVDeck Studio** (also cross-linked from [M10 §5.D](M10_kvos_coherency_and_timemachine.md)):

```mermaid
flowchart LR
    MIC["Studio Live Mic\n(chimera_voice_ui.js\n16 kHz PCM16, OFF by default)"] --> EAR["1. EAR\n(MOSS-Audio-8B D10-v2\nor loopback PCM16)"]
    EAR --> REFLEX["2. REFLEX\n(SpeculativeListeningController +\nUnifiedVoEController α=0 calm)"]
    REFLEX -->|"SIGKV 3-Regime\n+ Pre-Mount"| BRAIN["3. BRAIN\n(Qwen4-35B / OpenAI\nmax_tokens=262,144)"]
    MEM["4. MEMORY / ADAPTER\n(.kvcore/ RetconShear (B10) +\n441 KB CH3-v2 QSA self-gate)"] <--> BRAIN
    WORLD["6. WORLD\n(Spatial/Screen channel,\nno_camera bypass)"] --> BRAIN
    BRAIN -->|"<think> vs <say>\nnormalize_for_speech()"| MOUTH["5. MOUTH / VOICE\n(StatefulCausalStreamDecoder v2\n24 kHz TTS or loopback WAV)"]
    MOUTH -->|"Atomic Barge-In\nCancellationRegistry"| MIC
```

1. **6-Organ Evidence-Backed ABI ([`kvlink/chimera/abi.py`](../../../kvlink/chimera/abi.py)):** Defines immutable `ProviderDescriptor` contracts across `OrganRole ∈ {EAR, REFLEX, BRAIN, MEMORY, MOUTH, WORLD}` (bridging Ear, Reflex, Brain, Memory/Adapter [`.kvcore/` `RetconShear` *(B10)* + `CH3-v2` QSA], Mouth/Voice [`StatefulCausalStreamDecoder` v2], and World). Enforces zero-GPU startup (`available=False`), mandatory `EvidenceRef` pointers on `OBSERVED`/`VERIFIED` claims, `max_tokens >= 65,536` (`262,144` default), and zero placement smuggling (`device_id`/`gpu_index`/`node` rejected at import time).
2. **`CH1` Think-While-Listening FSM (`SpeculativeTurnState`, [`kvlink/chimera/speculative_controller.py`](../../../kvlink/chimera/speculative_controller.py)):** Drives a 5-state finite-state machine over rolling `160–240 ms` `T2` listening chunks (rejecting digital silence automatically):
   - **`LISTENING` → `SPECULATIVE_THINK`:** Extracts partial `.kvcore/` / `.kvb` pre-mount entity topics (`extract_premount_topics()`) and starts speculative reasoning while the human is still talking.
   - **`COURSE_CORRECT_SIGKV`:** Applies the exact 3-regime `SIGKV` course-correction ladder mid-listen — `SILENT_SWAP` (low novelty `<= 0.35`), `A3_NEW_NOTICE_SIG` (new entity / moderate shift `<= 0.70`), and `CANCEL_RESTART` (explicit plot-twist cue like *"actually"*, *"wait no"*, *"switch to"*).
   - **`<WAIT>` vs. `<YIELD_SPEAK>` Turn-Yield Gate & `BARGE_IN_FLUSH`:** Jointly checks acoustic `eou_prob` and semantic completeness (`is_semantically_incomplete()`), holding `<WAIT>` across mid-thought human pauses while propagating sub-100 ms `BARGE_IN_FLUSH` via `CancellationRegistry` + `UnifiedVoEController` (exact `VoE α == 0.0` on calm turns).
3. **Deterministic `<say>` Spoken-Text Normalizer ([`kvlink/chimera/spoken_normalizer.py`](../../../kvlink/chimera/spoken_normalizer.py)):** `split_think_and_say()`, `normalize_for_speech()`, and `normalize_say_stream_chunks()` strip `<think>`/control tags and turn raw engineering identifiers (`ci/pr_812_policy.yaml`, `cap-rk12-r125`, 7-char git hex commits, `snake_case`, `key=value`) into natural spoken English for `24 kHz` streaming TTS — while preserving 100% verbatim tokens inside Studio UI and `.kvcore/` memory!
4. **`chimerad`, Production Streaming/DSP Modules & Studio `chimera_voice` Live Mic Skin ([`kvlink/chimera/chimerad.py`](../../../kvlink/chimera/chimerad.py), [`kvlink/chimera/streaming_tts.py`](../../../kvlink/chimera/streaming_tts.py), [`kvlink/chimera/prosody_dsp.py`](../../../kvlink/chimera/prosody_dsp.py), [`kvlink/studio/server.py`](../../../kvlink/studio/server.py), [`studio/chimera_voice_ui.js`](../../../studio/chimera_voice_ui.js)):** `ChimeraDaemon` restricts outbound organ HTTP hooks strictly to loopback or private LAN, supports instant zero-GPU `loopback_echo` mode (`synthesize_loopback_wav_24khz()`) alongside live `StudioKernel` binding (`ChimeraDaemon.from_kernel()`), and ships the full production streaming/DSP stack (`KVLink @ 679e9a5`):
   - **Sub-70 ms Streaming (`streaming_tts.py`):** `StreamingTTSConfig` (`p6_c1` incremental BPE default), `iter_incremental_bpe_frames()`, `enable_tcp_nodelay()`, and dedicated producer-thread `ProducerQueueAudioStreamer`.
   - **Formant-Preserving DSP & Single-Actor Persona Minter (`prosody_dsp.py`):** `apply_wsola_expressive_dial()` / `craft_wsola_dial_v2_refs()`, pure-DSP `TD-PSOLA` F0 + `Cepstral-VTL` + `WSOLA` persona minting (`mint_persona_stem()`, `mint_persona_variants()`, `DEFAULT_PERSONA_PRESETS`), and `compute_adaptive_max_frames()`.
   - **Studio `chimera_voice` API & UI (`server.py`, `chimera_voice_ui.js`):** Live `TCP_NODELAY` endpoints (`POST /api/studio/chimera/{turn,barge_in,config,voice_pack}`), browser mic strictly OFF by default (`AudioWorklet` `16 kHz` PCM16), live `SpeculativeTurnState` pill, live `p6_c1` TTFA / EOS→PCM16 / WSOLA dial / persona badge (`renderChimeraLatencyPillHtml`), `<think>` vs. `<say>` transcript split, and active `.kvcore/` `RetconShear` fact badges.

#### 6.5 Drop-In Custom Voice Packs (`01_soul/voice_pack.safetensors`), Single-Actor Pure-DSP Persona Minting & `25`-Voice Catalog (`Tables 101, 104, 112, 127, 134, 138, 141`)
Because single-speaker expressive control operates purely through **`16-RVQ` acoustic prefix tokens** (zero fine-tuning!), any user or cast member can supply **one clean `5–10 s` `.wav` voice sample**:
- **Zero-Training Sculpting & `10 s` (`7.95 KB`) Recommended Studio Default (Table 112):** Across **`12` truly unseen clean-mic VCTK voices** (`6M + 6F`, `36/36` packs `< 8 KB`, `0.0958 ms` swap), a single **`10 s` enrollment (`7.94–7.96 KB`, `0.086 ms` swap)** is the recommended Studio default — hitting **`72.2%` Dual ID** (`+22.2 pp` vs. `3 s` `50.0%`), **`10/12` diagonal peaks** (`+0.430` margin), **`+9.76 dB` / `+24.4 Hz` / `+649 Hz` unanimous `12/12` (`p = 4.88e-4`)**, and **`0` clicks**. Formant-preserving DSP sculpting (`10.9–19.5 ms` CPU) also builds `11.8–13.3 KB` 6-style packs and **`39.1–43.3 KB`** 18-slot WSOLA-v2 continuous dials attached directly to **`.kvcore/` Layer 1** ([M07 §4 & §7.6](M07_agentic_memory_and_kvcores.md#4-composable-memory-cores-kvcore-the-4-layer-content-addressed-brain-cartridge)).
- **Single-Actor Pure-DSP Multi-Persona Minting, `8`-Char Directed RPG & `25`-Voice Catalog (`118.45 KB` Total!, Tables 127, 134, 138 & 141):** Replacing naive `resample_poly` with decoupled pitch (`td_psola_pitch_shift`), vocal-tract length (`cepstral_vtl_warp`), and duration (`wsola_time_scale`) in [`prosody_dsp.py`](../../../kvlink/chimera/prosody_dsp.py) mints natural human personas with **ZERO retraining and ZERO vocoder buzz**: **`6` `< 15 KB` personas from `2 × 10 s` actors** (`86.11%` `6×6` Dual ID, Table 127); **`19/20 (95.0%)` `5×5` LOTO** (`5.90 KB`/pack) live via `POST /api/studio/chimera/voice_pack` (Table 134); **`8` `< 5.2 KB` RPG characters** driving a **`298.6 s` (`4.98 min`) `24`-turn directed audio-drama** (`11/11` gates PASS, `62.49 ms` WS TTFA, `0.00069 ms` swap, `+7.09 dB` register contrast `p = 0.00108`, `4/4` live AEC barge-in `RetconShear` rewrites @ `38.06 dB` ERLE / **`2.29 ms`** abort / `0%` bleed, `83.3%` `8×8` LOTO, `ΔVRAM = 0.000 MiB`, Table 138); and a full **`25`-voice studio catalog (`10` real VCTK + `15` minted) in just `118.45 KB` total (`4.74 KB`/voice, `0.00007 ms` swap)** streaming `50` continuous turns (`6.53 min`) @ `68.83 ms` TTFA with **`35/50 (70.0%)` `25×25` LOTO (`17.5×` chance; `20/20 = 100%` real VCTK, `90.0%` Top-3, `96.0%` Top-5!)** and `ΔVRAM = +0.0088 MiB` (Table 141)!
- **Proven 4-Cast & 8-Cast Isolation on ONE Streaming TTS Engine (Tables 101 & 104):** Hot-swapping `/soul` switches both behavioral posture and expressive voice in **`0.155–0.158 ms`** with `0` duplicate VRAM pages. Across **`8` global-accent Apache-2.0 voices** (`4M + 4F`), drop-in packs hit **`16/16` unanimous Wilcoxon `p = 3.05e-5`** across RMS (`+11.39 dB`), `F0` (`+27.1 Hz`), and centroid (`+622 Hz`), **`38/40` (`95.0%`) `8×8` diagonal cast isolation** (`8/8` rows peak diagonal, `+0.468` margin; `0/56` clicks + `177.3 s` `0`-click 16-turn roundtable), and **`4/4` (`100%`) single-voice `p302` mid-reply `SIGKV` plot-twist pivots** (`0/8` seam clicks, `8/8` clauses locked to `p302` vs. all 8 cast members).

#### 6.6 Full-Duplex Human Cadence, `B=16/24` Batched Codec, `H3 32×32` Audio-KV Voice Lock & Pure Direct Neural Audio Full-Duplex WS Engine (`Tables 100–151, 157–158, 160–162, 165`)
Eight capability milestones close the gap from studio demo to pure Direct Neural Audio multi-tenant real-time voice infrastructure *(Alpha — proven on clean, reverberant, & raw real-human VCTK benchmark mixes and live `box0`/`blackforge` hardware; broad consumer-mic generalization ongoing)*:

1. **Causal `<1 ms` PBFDAF NLMS-AEC + Live Closed-Loop Barge-In (Tables 100 & 103):** Without echo cancellation, full-volume AI playback compresses `D10-v3` `P(urg)` `3–4×` (Table 100 diagnostic). Adding cold-start (`W=0`) **causal Enzner–Vary PBFDAF NLMS-AEC** (`B=128, P=20`, **`0.921 ms`/frame CPU**, **zero model retraining**) delivered **`+30.50 dB` dry / `+15.85 dB` `0.35 s` / `+9.08 dB` `+12 dB` fan ERLE** (vs. `+0.12 dB` shuffled placebo), vaulting calibrated barge-in recall **`@ <= 8.3%` backchannel false-flush** to **`100.0%` (`12/12`) dry**, **`83.3%` `0.35 s`**, and **`91.7%` (`11/12`) `+12 dB` fan** (fused AUROC **`0.9792` dry / `0.9444` fan**). In live closed-loop `MOSS-TTS-Realtime + Duplex-JEPA + D10-v3` (`RT60 = 0.35 s`), Chimera executed **`600.0 ms` p50 click-free mid-word cut-offs** (`20 ms` cosine fade, `0` clicks) with **`0/4` (`0.0%`) backchannel false stops** under pure `D10 >= 0.20`.
2. **Formant-Preserving WSOLA/PSOLA v2 Dial Law & 4-Cast Cross-Gender Ear↔Mouth Loop (Tables 106, 110, 117, 119 & 121):** Wave 22/24's `43.05 KB` dial proved monotonic 3-axis control (`ρ = +0.907 / -0.920 / +0.828`, `0/72` clicks, `whispered_warning` `22×` co-activation, Table 106), **yet** direct-ears inspection caught urgent timbre-slip on short exclamations because naive `resample_poly +13%` shifted vocal-tract formants by **`+10.68%`**! Replacing it with **formant-preserving WSOLA/PSOLA v2** (**`-0.52%`** formant shift, **`39.1–43.3 KB`** 18-slot packs, `0.139 ms` swap) plus **adaptive word-scaled `max_frames`** (`0/24 = 0%` tail truncation, `8.79 dB` register span):
   - **Cured `p302` urgent timbre-slip `+75.0 pp` on first shot (Table 117):** **`25.0% → 100.0%` (`12/12`) Dual ID** & `12/12` Male F0 (`Wilcoxon p = 2.44e-4`, **`0` loops/retries/clicks**; dial monotonicity **`ρ = +1.000`, `Page L = 208/220, p = 1.91e-10`**).
   - **Scaled universally across all `8` global-accent voices (`4M + 4F`, Table 119):** **`+25.0 pp` overall (`53.1% → 78.1%`, `p = 0.0171`)** and **`+43.8 pp` on Female 4-cast (`37.5% → 81.3%`, `p = 0.0288`, `16/16` F0 lock, `0` loops/clicks)**; 4-soul cast monotonicity `Page L = 423/440, p = 1.13e-23`, `92.5%` lock *(honest note: `2/32` unguarded male EOS-miss static loops → `0/40` & `0/60` with watchdog active)*.
   - **Closed the 4-Cast Cross-Gender (`2M + 2F`) Ear↔Mouth Loop (Table 121):** Across `120` WSOLA-v2 WAVs (`0` clicks/loops/trunc, `120/120` F0 lock), cross-speaker `D10-v4` achieved strict 4-fold LOSO **`AUROC = 0.8692`** (**Male `0.8380` / Female `0.9151`**, `p = 0.0001` vs. `0.501` shuf), strict `5/5` monotonicity on **BOTH** axes (`calm→urgent` `p = 8.05e-20`; `calm→hushed` `p = 7.42e-31`), plus **`0/36` seam clicks** across `12` streaming 4-clause prosody arcs (`+9.63 dB` swing, `48/48` F0 lock).
3. **`Chimera-Skydive` 4-Channel Async Tools, `<act>` `solward-lockgate` & Audible Mid-Word `SIGKV` Pivots (Tables 107, 110, 118, 135 & 136):** Dispatching strictly read-only tools (`READ_ONLY_ALLOWLIST`) asynchronously while listening/speaking slashes dead air with fail-closed destructive-write safety:
   - **1-Step, 3-Step & Dual-Parallel `asyncio.gather` (Tables 107, 110 & 118):** Dead air drops `1,211 → 145 ms` (`8.35×`, `p = 1.53e-5`), `1,983 → 145 ms` (`13.67×`, `0.00 ms` gap), and `1,506.7 → 145.0 ms` (`10.39×`, `1.793×` overlap, `p = 2.44e-4`) across unseen `10 s` packs (`95.8%` 5-cast lock, `56/56` clean `spoken_normalizer.py` clauses).
   - **Live 4-Channel `<hear>/<see>/<say>/<act>` & `<act>` `solward-lockgate` (Table 135):** On `16` paired real coding/ops scenarios over shipped `kvlink.chimera` + `GuardrailsEngine`, `Chimera-Skydive` delivered **`22.34×` faster first-helpful-speech (`64.84 ms` vs. `1,448.36 ms`, `p = 1.526e-5`)**, **`8/8 (100%)` unauthorized write/vault blocks** + **`8/8 (100%)` read-only auto-approvals @ `p95 = 0.381 ms`** (`0` side effects), and `8/8` atomic `SIGKV` aborts (`72.64 ms` p50, `0/8` stale bleed; honestly logging that `420 ms` aborts fired during onset breath).
   - **Audible Mid-Word Spoken `SIGKV` Contradiction Pivots & Micro-Bridge Cadence (Table 136):** Curing onset-breath aborts, **`12/12 (100%)`** scenarios spoke **`1.72 s` median (`>= 1.48 s`, `6–10` clear audible words)** before a `20 ms` click-free fade + **`0/12` stale `RetconShear` *(B10)* bleed** + **`85.73 ms` p50 pivot** (`95.55` p95, `0` GC > `110 ms`) + **`+2.16 dB` (`12/12`+) WSOLA urgency** (`23/24 = 95.8%` `p302` lock), achieving **`32.94×` faster first-speech (`63.65 ms` vs. `2,096.9 ms`, `p = 2.441e-4`)** and **`42.21×` faster micro-bridge** vs. `2.58 s` dead air (`61.02 ms`, `52/52` replay)!
4. **Human-Cadence Turn Latency (`182.8 ms`), Multi-Party Overlap Arbitration & `4`-Way Rooms (Tables 108, 109, 122, 128 & 129):**
   - **Full-Loop Human-Cadence Conversational Turn Latency (`C-HUMAN-CADENCE-250MS`, Table 128):** Pairing `MOSS-Audio-8B` `<WAIT>/<YIELD_SPEAK>` (`0/12` pause interrupts, Table 108) with `Chimera-Skydive` + `p6_c1` WS crushed **Human-EOS → First-PCM16-On-Wire** from `1,071.2 ms` (classic `800 ms` VAD+serial) to **`182.80 ms` p50** (**`175.55 ms` p50 on crisp tool turns = `5.86×` faster, `-890.4 ms`, `16/16`, `p_1s = 1.53e-5`!**), with **`0/8` hesitation false interrupts** (vs. `6/8` VAD-800 / `8/8` VAD-500, **`Joint AUROC 1.0000`**), **`34.76 ms` p50 live mid-syllable barge-in** (`8/8 < 60 ms`, `6.79×`, `0` clicks), and `88/88` Flight Recorder parity.
   - **Multi-Party `4`-Way Rooms & Simultaneous Overlap Arbitration (Tables 109, 122 & 129):** Pairing `Nemotron-3-Diarization` (`5.13–5.95 ms`, `0.198 GB` VRAM) + `MOSS-8B` scaled zero-retraining from `2`-speaker (`32/32` ID, `12/12` recall) to **`3`-human + Chimera `4`-way rooms** (`44/44` ID, `0/16` chime-ins, **`16/16` recall `p = 3.33e-9`**, `+25.0 pp` fusion, Table 122) AND **simultaneous 2-talker overlap arbitration (Table 129):** **`AUROC = 0.9444`** (`16/18`), **`11/12 (91.7%)` `Who-Interrupted-Whom`** vs. `0/12` placebo (**`Fisher p = 9.61e-6`**), `11/12` priority + `RetconShear` (`0%` bleed, `0` clicks), plus `20`-turn rapid `6`-persona banter (`169.9 s`, **`62.76 ms` p50 WS TTFA**, `0.120 ms` swap, `18/20 = 90.0%` `6×6` lock).
5. **`66 ms` Live TCP WS, Multi-Session GPU Isolation, `9.2`-Min `14`-Voice Endurance & `21.6 ms` Barge-In Drama (Tables 113, 120, 124–126, 131 & 132):**
   - **Sub-70 ms Live TCP WebSocket TTFA (`C-TTFA-PARETO` & `C-SUB100MS-WS`, Tables 124 & 126):** Bypassing `push_text()`'s 32-char stall via incremental BPE `push_text_tokens([tok])` + `first_chunk_frames=1` (`p6_c1`, enforcing `prefill >= 3` since `p2_c1` slurs `"142 ms"`) hit **`62.03 ms` HW TTFA** (`1.0000` mel, Table 124) and—with dedicated producer-thread `asyncio.Queue` + `TCP_NODELAY`—crushed live RFC-6455 WS TTFA from `179.9 ms` → **`66.31 ms` p50 (`68.20` mean, `75.55` p95, `16/16 < 85 ms`, `1.35 ms` wire, `2.713×`, `p_1s = 1.53e-5`, `0.9936` mel, `4/4` barge-ins, `1.922×` Skydive, `48/48` replay, Table 126)**!
   - **Multi-Tenant `4`-Session Simultaneous Studio WS on ONE GPU (`C-MULTISESSION-STUDIO-WS`, Table 131):** `4` isolated `ChimeraDaemon` + `.kvcore/` + `IsolatedCodecStreamContext` instances executed **`756` live GPU chunk-interleave switches** (`peak = 4`, `3.548×` overlap) at **`66.04 ms` single / `166.66 ms` p50 (`258.31` p95) `4×` burst**, with **`0/32` cross-session / `RetconShear` / barge-in bleed**, **`30/30 (100%)` complete-turn voice lock**, `4/4` replay, and `0` clicks/dropped/trunc.
   - **Long-Horizon Bit-Exact Endurance (`60`-Turn WS & `550.5 s` `14`-Voice Production, Tables 120, 125 & 132):** Unbroken `60`-turn WS (`31.69 MB`, `ΔVRAM_alloc = +0.00 MiB`, `108/108` replay, Table 120) and **`550.51 s` (`9.18 min`) `36`-turn `14`-voice continuous production** (`8` W27 global accents + `6` T127 minted personas) held **bit-exact `ΔVRAM_alloc(T1→T36) = 0.0000 MiB` across all 3 epochs**, **`68.00 ms` p50 WS TTFA (`76.19` p95)**, **`0.1157 ms` swap**, **`31/36 (86.11%)` `14×14` LOTO (`12.1×` chance)**, and `72/72` replay (Table 132), alongside **`21.62 ms` p50 dry-AEC barge-in** interactive `5`-genre drama (`5/5` `RetconShear` flips `p = 0.00397`, Table 125).
6. **Shipped `KVLink @ 679e9a5` Production Studio Verification & Continuous Bidirectional Full-Duplex WS (Tables 134 & 137):**
   - **Shipped Studio API Live Proof (`C-STUDIO-PROD-LIVE`, Table 134):** Importing exact shipped `matlowai/KVDeck @ 679e9a5` (`kvlink.studio.server` + `kvlink.chimera.*`) passed **`12/12` pre-registered hardware gates**: `ProducerQueueAudioStreamer` **`73.09 ms` p50 `p6_c1`** vs. `272.55 ms` `p12_c4` (**`3.73×`, `p = 9.537e-7`**, `0.9922` mel), live `POST /api/studio/chimera/voice_pack` **`19/20 (95.0%)` `5×5` LOTO** (`ρ = +1.000` F0, `5.90 KB`), live `apply_wsola_expressive_dial` **`ρ = +1.000` RMS** (`1.54%` formant shift, `12/12` voice lock), `100%` replay, and **`ΔVRAM = -0.019 MiB`**.
   - **Continuous `1`-Connection Bidirectional Full-Duplex PCM16 WS & Unified 3-Party War-Room (Tables 137 & 139):** `C-FULL-DUPLEX-BIDIR-WS` (Table 137) passed **`10/10` gates** across `6,031` simultaneous 20 ms uplink+downlink frames (**`65.51 ms` p50 wire TTFA**, `0.0016 ms` mid-call `4`-voice hot-swap `95.8%` LOTO, **`46.07 dB` dry ERLE**, `6/6` barge-in / `0/18` FA @ `30.75 ms`). Unifying ALL Chimera organs live in **`C-UNIFIED-3PARTY-WARROOM` (`10/10` gates PASS, Table 139)** hit `0/6` rude side-chat chime-ins + `10/10` direct yields (`MOSS-8B` `30.2 ms`), `16/16 (100%)` `Nemotron-3` (`5.47 ms`) diarization & `6/6` overheard recall vs. `0` placebo, `66.05 ms` TTFA, `4/4` AEC barge-ins (`2.30 ms`), `4/4` mid-word `SIGKV` pivots (`62.64 ms`), and `8/8` `<act>` lockgate checks (`<= 0.662 ms`, `ΔVRAM = -0.007 MiB`).
7. **Shattering `B=8` → `B=16/24` Batched Codec Decode, `16`-Char `4`-Room RPG & `H3 32×32` Audio-KV Voice Lock (Tables 140, 144–151 & 162):**
   - **Batched `codec.decoder` (`RingKVCache(batch_size=B)`, `FP32+TF32`) Shatters ONE RTX 5090 From `B=8` → `B=16/24` RT (`Tables 140, 144, 146 & 150`):** After lock-step AR batching lifted ONE RTX 5090 from `C=2` (`2.15×`) → `B=8` (`8.16–8.36×` agg, `24/24` live TCP WS RT, `0.86 ms` eviction, Tables 144 & 146) and pinpointed serialized `batch=1` codec decode as the sole remaining wall (`66.7×` AR), **batching `codec.decoder` itself (`Table 150`)** shattered the roofline to **`B = 16` (`40.13×` agg / `2.508×` per-session RT @ `97.8 ms` TTFA, `12.54×` codec speedup `88.11 → 7.02 ms`, `32/32 = 100%` LOTO, `55.90 dB` min SNR, `14.5 GiB` VRAM)** and **`B = 24` (`60.39×` agg / `2.516×` RT @ `121.1 ms` TTFA, `18.25×` speedup, `16.1 GiB` VRAM)** — with **`33.02 ms` live `B=16` mid-batch barge-in reset** (`14/14` surviving unbroken `58.76 dB` + `2/2` pivoted `66.04 dB`, `0` clicks; *honest ears note:* 1 minted stem in the `B=24` bonus sweep hit a breathy-silence stochastic stall while all `B=16` WAVs were 10/10 crisp).
   - **Direct Wave 38 Cures & `16`-Char `4`-Room Simultaneous RPG Festival (`Tables 145, 147 & 151`):** Pairing **Table 147's cures** (continuous single-KV emotional carry `+66%` on `8/8` turns + `5.5 s` dry KV prefix `@ temp = 0.40` locking `18/18` female F0, `36/36` LOTO, & `24/24` `Nemotron-3` `3.73 ms` diarization) drove a live **`4`-room × `4`-char (`16`-voice) Audio-RPG Festival (`Table 151`)** at **`6.895×` agg / `1.724×` per-room RT**, **`32/32 (100%)` `16×16` LOTO**, **`20.36 dB` PBFDAF AEC ERLE (`+34.61 dB` vs. placebo)**, **`4/4` `RetconShear` *(B10)* plot rewrites**, **`12/12` bit-identical sibling room ledgers (`0` cross-room bleed)**, and `0` clicks (`193.6 s` master).
   - **`MiniMax-H3 32×32` Cinema Acting Mouth + `8`-Block Pre-RoPE Audio-KV Voice Lock (`Tables 148 & 162`):** Rendering `MiniMax-H3` on a `32×32` (`1` video DiT token/frame) dark canvas runs **`8.65×` RT (`turbo4`) / `4.10×` RT (`turbo8`, `0` clicks) / `1.65×` RT (`base20`)** with organic chuckles/giggles/gasps in `32 kHz` stereo and `-7.71 dB` `H3AudioVAEReflectDecode` edge cure (`2.5–3.0 wps`, Table 148). Pinning **KVDeck's `8`-block Pre-RoPE Audio-KV Voice Brick (`Table 162`, `204.75 MiB` Turn-1 capture)** across a 6-turn `39.2 s` arc ran **`4.66×` RT (`turbo8`) / `8.61×` RT (`turbo4`, `0` clicks)** — **beating `MOSS-TTS-Realtime` on timbre lock (`0.9692` vs. `0.9389`), pitch dynamics (`+46.2%`, `71.5` vs. `48.9 Hz`), pronunciation, & organic acting** (with causal negative controls confirming wrong-voice brick shifts bleed `+0.239` & permuted brick drops SV `-0.110`!). **Chimera Dual-Mouth Lock:** pair **`MOSS-TTS-Realtime`** (`<100 ms` TTFA, `B=16/24` duplex, unbounded EOS) with **`MiniMax-H3 32×32` Audio-KV Locked** as the Cinema Acting Mouth!
8. **Direct Neural Audio Full-Duplex `31B` + 40-Speaker Real-Human `Duplex-JEPA v3b` + Live `80 ms` Direct Neural Audio WebSocket Engine (`Tables 157–158, 160–161 & 165` — Hard Rule `#8` Verified!):**
   - **Direct Neural Audio Speech-In → Audio-Free `31B` → `MOSS-TTS` (`Tables 157 & 158`):** Live dual-5090 loop (`0` Whisper, `0` transcripts, `0` audio bytes to `31B`) won **`12/12 (100%)` Aligned NLL** (`1.74` vs. `3.15/3.26` controls, `10/12` primary-fact pass vs. `0/12` slot-zero/shuf, `0.00000000` `gate=0` KL, `1,305 ms` p50 G2G, `0` clicks). Alongside it, **`459.32 KB` 4-way `Duplex-JEPA v3`** hit `87.50%` 4-way Acc (`0.9727` `W/Y`, **`1.0000` `BC/BI` post-AEC**, `0.324 ms`), while honestly catching a real-human zero-shot cross-domain drop (`0.4297–0.6250`).
   - **40-Speaker Real-Human `Duplex-JEPA v3b` Transfer Cure & Full-Duplex `31B` (`Tables 160 & 161`):** Replacing global Ridge-LDA with causal running speaker normalization + `[h_t, h_t - h_{t-4}]` delta-velocity + SwiGLU vaulted **`Duplex-JEPA v3b`** (`345.2 KB` PCA-speaker-norm / `469 KB` multiscale, `0.41–0.49 ms`) from **`0.4297 → 0.8867` (`+0.4570`) zero-shot cross-domain `W/Y` AUROC with ZERO TTS training data** and **`0.9975–1.0000`** on `10` unseen real human speakers (`p = 0.0001` vs. shuffled/random), driving `8/8` live 4-way full-duplex events + `4/4` audio-free `31B` turns + `0.10–0.13 ms` `RetconShear` (Table 160; honest ears audit caught minor `00:15` chime & `00:32` breath onset → immediately cured in Table 165!).
   - **Live RFC-6455 `80 ms` Direct Neural Audio Full-Duplex WebSocket Engine (`C-ZEROASR-WS-80MS-ENGINE`, Table 165):** Persistent `2× RTX 5090` daemon (`ws://127.0.0.1:18842/ws/chimera`, Hard Rule `#8` runtime + AST anti-cheat PASS: `whisper_imported=False`, `asr_calls=0`, `caller_transcript_passed_to_llm=False`, `audio_bytes_sent_to_31b=0`, `gate0_base_kv_max_kl=0.00000000`) processed **`4,073` live `80 ms` frames at `p50 = 27.23 ms` / `p95 = 32.65 ms`** (`MOSS-8B 25.42 ms`, `v3b 0.587 ms`, `PBFDAF AEC 1.036 ms`, `0/120` missed 1× deadlines, `25.78 ms` `<BARGE_IN>` cut, `0.241 ms` `.kvcore/` `RetconShear` commit):
     - **Strictly Unseen Raw Real-Human VCTK (`8` speakers `p305–p313`, `0%` train/val overlap):** **`Duplex-JEPA v3b` scored `30/32 (93.75%)`** (vs. shadow `v3` `21/32` & naive `500 ms` VAD `8/8` false cut-ins on `<WAIT>`) and **`4/4 (100%)` raw human Direct Neural Audio comprehension**!
     - **Multi-Turn Direct Neural Audio Brain (`16` Live WS Turns):** **`16/16` Aligned NLL wins vs. Zero (`1.9372` vs. `2.6437`) & `16/16` vs. Shuffled (`2.5731`)**, `12/16` Strict / `16/16` Partial (`0/16` slot-zero w/ `7` cutoffs, `2/16` shuf; `MeanGen 41.56 / MaxGen 55 / Cutoffs 0`).
     - **Cured `OnsetBreathChimeGuard` (Parent Ritual #6 Direct Ears `PASS`):** **`16/16` clean voiced onsets (`0` chimes, `0` breath collapses, `0` clicks across `382.6 s` `-18.01 LUFS` master, `2` live auto-retries)**! *(Honest latency note: `12.05 s` p50 G2G is dominated by eager uncompiled `31B` + eager `MOSS-TTS`; pluggable `ZeroAsrBrainBackend` drops in `PlatoEar (MOSS-0.6B → Qwen4-35B)` + compiled `flare-h7` with zero WS server changes.)*

---

## Beat 2 · Interactive Permutation Notebook (`M06`)

Open and run [`notebooks/M06_cross_scale_kv_transport.ipynb`](../notebooks/M06_cross_scale_kv_transport.ipynb) to experience the Euclidean-vs-Fisher cliff and the Defensive-Gating Mirage firsthand!

- **Default Mode (`SCALE="cpu_fast"`):** Runs in **`<5s`** on pure NumPy with **zero `torch` import** and deterministic seeds.
- **Scale Toggle (`KVDECK_COURSE_SCALE`):** Flip `SCALE` in Cell 1 to `"cpu_deep"` for larger dimension/sequence sweeps, or `"cuda_chonk"` to run a real lazy-imported PyTorch CUDA autograd bridge at higher dimensions!
- **Three Guided Permutation Experiments:**
  1. **Closed-Form MSE Ridge Sweep (`λ`):** Watch `W_mse` achieve high key `R²` (`>0.80`) and clean topic distribution match while failing verbatim needle Exact-Match (`<15%` EM).
  2. **Analytical Forward-KL Rotation Sweep (`steps × lr`):** Run 60 steps of exact forward-KL gradient descent initialized at `W_mse`. Watch `‖W_kl - W_mse‖_rms / ‖W_mse‖_rms` move **`<10%`** while verbatim needle EM vaults from **`<15% → >90%`**!
  3. **Defensive-Gating Mirage & Counterfactual `ΔKL`:** Permute `mapped_kl`, `mapped_mse`, `shuffled`, and `zero_prefix` under an honest vs. defensive receiver gate — watch defensive gating fake `-50%+` KL improvement on `shuffled` keys, and watch `ΔKL_semantic` + `ΔKL_vs_zero` immediately catch the cheat!

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Research Threads
1. **Fisher-Weighted Closed-Form `CacheBridge` (Preview of [Module 08](M08_frontier_math_capstones.md)):** `Exp X4` needed backprop through `31B` to find the `6.6%` RMS Fisher rotation. Can we compute an empirical diagonal or Kronecker-factored attention Fisher $\hat{\mathbf{F}}_{\text{attn}}$ from a tiny calibration batch and solve a **closed-form Fisher-weighted Ridge** in 5 seconds with zero gradient descent?
2. **Cross-Modal Audio & Vision KV Grafting (`Exp X5` & Beyond):** If `12B` audio/vision KV bridges cleanly into `31B` Global layers, a single frozen heavyweight text reasoner can hot-swap specialist sensory front-ends (audio, high-res vision, code-AST encoders) purely through paged KV transport!
3. **Any-to-Any Universal KV Hub Space:** With $M$ models in a fleet, pairwise bridges scale as $O(M^2)$. Can a canonical isotropic hub space (combining `SIGReg` isotropy from `M05` with Fisher-KL alignment from `M06`) cut cross-scale bridges to $O(M)$ encoders + $O(M)$ decoders?
4. **Speculative Bridge Prefill:** Prefill an incoming `128k` request on `12B` while `31B` is busy, transport the `X4` Global KV into `31B` to start streaming reasoning tokens immediately, and selectively recompute only the highest-entropy tokens (connecting to `CacheBlend` / `CacheWeave`).

### Mini-16-Mode Self-Check (`modes.md`)

Before advancing to [Module 07](M07_agentic_memory_and_kvcores.md), test your intuition against three targeted research-challenge modes:

1. **Counterfactual Mode:** *Suppose `Exp X4` achieved `90.6%` needle EM at `8k`, but we forgot to run the `Needle-Free SWA` ablation. Construct a concrete mechanism by which the 50 unbridged SWA layers could have leaked the answer even if the 10 Global bridged layers were completely broken.*
2. **Adversarial / Broken Near-Match Mode:** *An engineer replaces `q_proj + o_proj` Glue LoRA with a `k_proj + v_proj` LoRA on the receiver and reports `0.29` nats bridge KL (beating `0.3465`). Why is this a broken near-match for a multi-tenant KVDeck server, and which exact invariant (`0.000000` Base-KV KL) does it violate if left always-on?*
3. **Inversion Mode:** *How could an `X5` Zero-Shot Audio KV-Grafting benchmark accidentally pass `audio_mapped > silence` without `31B` actually understanding the spoken words? Design the single sharpest adversarial control that would falsify a "volume/cadence shortcut."*
