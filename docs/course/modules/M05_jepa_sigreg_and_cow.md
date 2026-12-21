# Module 5 (`M05`) — Latent Geometry, JEPA (`SIGReg`), Dual-Channel Routing & The `VoE-CoW` Kill-Switch

> **Prerequisites:** [`M01`](M01_hybrid_memory.md) (RoPE vs. NoPE & GDN Fast Weights) · [`M04`](M04_two_tier_swr_memory.md) (Two-Tier `L3` Memory Law) · [`APPENDIX_MATH_PRIMER.md`](../APPENDIX_MATH_PRIMER.md)  
> **Primary Unifying Laws:** **L2 · Curved Geometry > Flat Euclidean** · **L5 · Behavioral Target > Surface Norm** · **L1 · Honest Measurement**  
> **Interactive Lab:** [`notebooks/M05_jepa_sigreg_and_cow.ipynb`](../notebooks/M05_jepa_sigreg_and_cow.ipynb) (`<5s` CPU default; includes real GPU `SCALE="cuda_chonk"` 640-d × 4k–16k bricks sweep!)  
> **Production Code Anchors:** [`kvlink/studio/hippocampal_index.py`](../../../kvlink/studio/hippocampal_index.py) (`SIGRegProjector`, `HippocampalIndex.route_dual_channel`, `canonical_ast_hash`, `is_cosmetic_edit`) · [`kvlink/studio/auto_router.py`](../../../kvlink/studio/auto_router.py) (`AutoRouterV2`, `extract_nope_idxk_from_kvb2_bytes`) · [`kvlink/studio/agent_gateway.py`](../../../kvlink/studio/agent_gateway.py) (`WorkspaceCoWTracker`)

---

## Learning Objectives

By the end of this module, you will be able to:
1. Diagnose **anisotropic cone collapse** in pretrained LLM Key vectors (`cos_collapse = +0.77`, `erank = 19.3%`) and explain why raw cosine similarity breaks cross-domain routing calibration.
2. Derive and implement **LeJEPA `SIGReg`** (`λ = 1.0`, `D = 128`), and prove empirically why you need **both** contrastive alignment (`InfoNCE`) **and** isotropic regularization (`SIGReg`).
3. Architect **Dual-Channel Confidence-Gated Routing (`L1 Symbol-IDF + L1.5 SIGReg` + v2 Prose Guard)** that solves the `81.2%` prose abstention blind spot while blocking distractors at `13.3%` `.kvb` VRAM.
4. Explain the landmark **`VoE-CoW` Kill-Switch** (`AUROC 0.22–0.58` on length-matched edits): why neural state norms measure lexical surface change instead of semantics, why deterministic **`canonical_ast_hash`** hits **`1.000` AUROC in `0.064 ms`**, and where downstream **`suffix_logit_kl` (`9.24×`)** belongs.

---

## Beat 1 · Core Text

### 1. Anisotropic Cone Collapse in Pretrained LLM Keys (`Law L2`)

Suppose you have `K = 4` (or `200`) offloaded `.kvb` bricks sitting in memory and an incoming user query. You want a sub-millisecond latent router that picks the right brick directly from its cached KV tensors — without running an external embedding model.

In [`M01`](M01_hybrid_memory.md), we saw that `Qwen4-35B-A3B`'s 10 Full-Attention (QSA) layers store compact Block-4 selector keys (`IDX_K`) whose upper half (`[64:128]`) is **NoPE** (no rotary position embedding). Live `+64`-token position-shift tests on Flare GPU 0 verified:
- **RoPE half (`[0:64]`):** shift cosine = **`0.69134`** (position-entangled — useless for shift-invariant retrieval).
- **NoPE half (`[64:128]`):** shift cosine = **`0.99229`** (position-invariant across all 10 QSA layers → `10 × 64 = 640`-d native fingerprint extracted by `extract_nope_idxk_from_kvb2_bytes()` in [`auto_router.py`](../../../kvlink/studio/auto_router.py)).

So can we just take the cosine similarity of raw `640`-d NoPE Keys? **No.** Pretrained LLM keys suffer severe **anisotropic cone collapse**: almost every brick points inside the same narrow hypercone!

Let $Z \in \mathbb{R}^{N \times D}$ be a matrix of L2-normalized brick vectors ($\|\hat{z}_i\|_2 = 1$). We track two exact geometric diagnostics:

1. **Off-Diagonal Cosine Collapse** (ideal isotropic value $\approx 0$):
   $$\bar{c}_{\text{off}}(Z) = \frac{1}{N(N-1)} \sum_{i \neq j} \hat{z}_i^\top \hat{z}_j.$$
2. **Roy–Vetterli Effective Rank (`erank`)** of the centered covariance / singular values $\{\sigma_1, \dots, \sigma_D\}$ (ideal isotropic value $= D$, or $100\%$ of ambient dimension):
   $$p_k = \frac{\sigma_k}{\sum_{j=1}^{D} \sigma_j}, \qquad \operatorname{erank}(Z) = \exp\!\left(-\sum_{k=1}^{D} p_k \ln p_k\right), \qquad \text{erank\%} = \frac{\operatorname{erank}(Z)}{D}.$$

On real LongBench v2 bricks, raw NoPE Keys fail badly:
- **`Qwen4-35B-A3B` (`640`-d `IDX_K`, `256` bricks):** `cos_collapse = +0.7697`, `erank = 123.75` (**`19.3%`** of `640` dims!).
- **`Olmicro-2.7B` (`768`-d late-NoPE `L19/24/29`, `192` bricks):** `cos_collapse = +0.7192`, `erank = 129.45` (**`16.9%`** of `768` dims!).

When `80%` of your dimensions are dead and every pair of unrelated bricks starts at cosine `0.77`, top-1 vs. top-2 margins (`top1 - top2`) collapse to `0.009–0.016` and shift wildly across domains (`Code 0.0165` vs. `Prose 0.0099`). You cannot set a single confidence threshold `τ` on a collapsed cone.

---

### 2. JEPA & LeJEPA `SIGReg` (`λ = 1.0`, `D = 128`): Alignment + Isotropy

To un-collapse the cone without losing retrieval semantics, we train a tiny Siamese MLP projector $f_\theta: \mathbb{R}^{d_{\text{in}}} \to \mathbb{S}^{127}$ (`LayerNorm → 512 GELU → 512 GELU → 128 + linear skip`, `739,712` params for `Qwen4` `640`-d; `821,888` params for `Olmicro` `768`-d) on independent disjoint `(x_chunk, q_chunk)` pairs (zero causal bleed, strictly **document-disjoint 4-fold CV**):

$$\mathcal{L}(\theta) = \underbrace{\mathcal{L}_{\text{align}}(z_x, z_q)}_{\text{InfoNCE} + \text{Hinge/MSE}} \;+\; \lambda \, \underbrace{\mathcal{L}_{\text{SIGReg}}(Z)}_{\text{Isotropic Gaussian Regularizer}}.$$

**What `SIGReg` (Sketched Isotropic Gaussian Regularization, from LeJEPA) Does:**  
Draw $S$ random unit directions $u_s \sim \text{Unif}(\mathbb{S}^{D-1})$ and project the batch $a_s = Z u_s \in \mathbb{R}^B$. For an isotropic Gaussian $\mathcal{N}(0, I_D)$, every 1D projection $a_s$ is standard normal $\mathcal{N}(0, 1)$, whose characteristic function is $\phi_0(t) = e^{-t^2/2}$. `SIGReg` penalizes the weighted squared discrepancy between the empirical characteristic function $\hat{\phi}_s(t) = \frac{1}{B}\sum_{b=1}^B e^{i t a_{s,b}}$ and $e^{-t^2/2}$ (equivalently driving the covariance $\Sigma_Z \to I_D$ and all higher cumulants toward isotropic Gaussianity) in $O(B D S)$ time — no fragile batch-size-dependent matrix inversion required!

#### Crucial Ablation: Why You Need BOTH Alignment (`InfoNCE`) AND Isotropy (`SIGReg`)

Learners frequently confuse *alignment* (pulling matching pairs together while pushing negatives apart) with *isotropy* (spreading the representation uniformly across the hypersphere). Look at the exact 2-row ablation from **Wave 7 (`Qwen4-35B-A3B` `640`-d `IDX_K`, 4-fold doc-disjoint CV, `64` docs / `2,048` pairs)** and **`Olmicro-2.7B` (`768`-d, `48` docs / `1,536` pairs)**:

| Projector Configuration | `Qwen4` `cos_collapse` ↓ | `Qwen4` `erank` (`%D`) ↑ | `Qwen4` 4-Shard AUC ↑ | `Olmicro` `cos_collapse` ↓ | `Olmicro` `erank` (`%D`) ↑ | `Olmicro` Chunk `R@1` ↑ |
|---|---:|---:|---:|---:|---:|---:|
| `raw_nope_k` (0-train baseline) | `+0.7697` | `123.75 (19.3%)` | `0.6010` | `+0.7192` | `129.45 (16.9%)` | `0.3398` |
| `unreg_lam0_pure` (`λ=0`, Hinge+MSE only) | `+0.3243` | `88.16 (68.9%)` | `0.6057` | `+0.2574` | `90.51 (70.7%)` | `0.4284` |
| **`sigreg_lam1_pure` (`λ=1`, NO InfoNCE)** | `+0.1406` | **`38.53 (30.1%)`** *(collapsed!)* | `0.5976` | `+0.0477` | **`51.21 (40.0%)`** *(over-reg!)* | `0.3841` |
| `unreg_lam0` (`λ=0`, +InfoNCE `0.25`) | `+0.0144` | `102.48 (80.1%)` | `0.5873` | `+0.0209` | `100.98 (78.9%)` | `0.4258` |
| **`sigreg_lam1` (`λ=1.0`, `D=128`, +InfoNCE)** | **`+0.0142` (`54.2×` ↓)** | **`102.02 (79.7%, 4.12× ↑)`** | **`0.6016`** | **`+0.0190` (`37.8×` ↓)** | **`100.09 (78.2%, 4.6× ↑)`** | **`0.4232`** |
| `shuffled_placebo` (leakage check) | `+0.0104` | `107.42 (83.9%)` | `0.4764` | `+0.0208` | `105.30 (82.3%)` | `0.0019` |

**Takeaway:**
- **Without InfoNCE (`sigreg_lam1_pure`),** `SIGReg` cuts collapse (`0.77 → 0.14`) *but* without contrastive repulsion pushing distinct documents apart, the MLP shrinks onto a low-rank subspace (`erank` drops to `30.1%` / `40.0%`), hurting retrieval `R@1`.
- **Without `SIGReg` (`unreg_lam0` + InfoNCE),** `erank` stays high, *but* margin calibration AUROC suffers (`0.5873` vs `0.6016` on `Qwen4`; `0.6923 → 0.7190` Code & `0.7378 → 0.7466` Prose on `Olmicro`).
- **Together (`InfoNCE + SIGReg λ=1.0`),** you get **`54.2×` lower collapse**, **`4.12×` higher `erank`**, **`99.0%` Code-vs-Prose margin parity** (`Code = 0.0477` vs `Prose = 0.0472`), and **strictly zero leakage** (`shuffled_placebo R@1 = 0.0015`).

#### Production Systems Anchor (`hippocampal_index.py`)
At serving time, [`SIGRegProjector`](../../../kvlink/studio/hippocampal_index.py) loads `qwen4_sigreg_lam1_d128.npz` (`2.75 MB`) in **pure NumPy with zero PyTorch import**, matching PyTorch to `max_abs_err = 1.80e-7`, encoding a query in **`0.336 ms` CPU**, and storing each brick's L2-normalized `D=128` FP16 signature in exactly **`256 bytes/brick`** via `pack_sigreg_embedding()`. Even a 10,000-brick repository index fits in **`2.56 MB`** of RAM!

---

### 3. Dual-Channel Confidence-Gated Routing & Prospective Blind Generalization

Why not replace lexical routing with `SIGReg` everywhere? Because **Code and Prose live in complementary regimes**:
- **Code** is rich in exact, rare (`df == 1`) identifiers (`_PythonLocalAlphaRenamer`, `kvb2_fp8_mrope_shift`). Our L1 Symbol-IDF router (**Sensor #2**) hits a paper-high **`72.84%`** (`59/81`) on Code and blocks **`7/7` distractor regressions** at `13.0%` VRAM.
- **Natural-language Prose & Dialogue** almost never contain `df == 1` code identifiers. On MDQA and Long-Dialogue, Sensor #2 abstains **`81.2%` of the time (`26/32`)** vs. `18.8%` on Code (`62.5pp` blind spot!), missing `6/6` Seed-42 prose gains!

#### The Dual-Channel Cascade (`HippocampalIndex.route_dual_channel()` + `AutoRouterV2` v2 Prose Guard)

```mermaid
flowchart TD
    Q["Query + Optional NoPE K"] --> CH1{"Channel 1: L1 Symbol-IDF\nCode: rare_hits>=2, margin>=1.25\nProse Guard (code_rate<1.0): rare_hits>=3, margin>=1.50"}
    CH1 -->|"PASS"| M1["MOUNT K=1 Brick (Ch1: idf · 25% VRAM)"]
    CH1 -->|"ABSTAIN"| CH2{"Channel 2: L1.5 SIGReg\nD=128 FP16 (256 B/brick)\nsigreg_margin = top1 - top2 >= 0.047"}
    CH2 -->|"PASS"| M2["MOUNT K=1 Brick (Ch2: sigreg · 25% VRAM)"]
    CH2 -->|"ABSTAIN"| ABS["DOUBLE-ABSTAIN: Trust Uncapped L3 (0% VRAM)\nNever force a distractor brick!"]
```

#### Empirical Receipts: Live Closed-Loop (Wave 7) & Prospective Blind Holdout #2 (Wave 10)

1. **Wave 7 — Live Closed-Loop `Qwen4-35B-A3B` (`64` tasks across 4 domains × `2` seeds = `128` trials/arm, `day_gpu0_sigreg_live_qwen4`):**
   - **Prose Blind Spot Solved:** Non-code abstention drops **`75.0% → 52.1%`**, overall CPU route latency **`2.314 ms`**.
   - **Live Accuracy @ `13.28%` Avg `.kvb` VRAM (`0` cutoffs, `0` leaked pages):**
     - `l3_full_uncapped` (`0%` VRAM): `71/128 (55.47%)`.
     - `sensor2_idf_only` (`10.55%` VRAM): `77/128 (60.16%)`.
     - **`dual_channel_idf_plus_sigreg` (`13.28%` VRAM): `81/128 (63.28%)`** — beating `L3`-only by **`+7.81pp` (`13W/3L`, exact McNemar `p = 0.0213`)** and beating Sensor #2 across **all `4/4` domains (`4W/0L`, Ch2 `SIGReg` rescues `2W/0L`, zero regressions!)**.

2. **Wave 10 — Prospective Blind Holdout #2 (`32` Brand-New Unseen Docs × `2` Seeds = `64` Trials, `0` Domain Labels, `0` Retuning, `day_gpu0_prospective_v2`):**
   Following Wave 8 (`v1`, which trailed Cold Flat by `-12.50pp` due to `K=4` splitting compact Agent logs and noisy Ch1 IDF fires on prose), we shipped two zero-label architectural fixes into **`AutoRouterV2`** (`k1_unsplit_agent` for compact `<=96k` `json_player_boundary` + the **v2 Prose Guard** tightening Ch1 IDF when `code_rate < 1.0` to `rare_hits >= 3` & `idf_margin >= 1.50`) and ran a strictly disjoint 32-document blind test (`0` raw ID overlap, `0` context SHA-256 overlap):
   - **Overall Score:** `kvdeck_unified_auto_v2` **`36/64 (56.25%)`** vs. Cold `flat_full_cold` **`37/64 (57.81%)`** (**`-1.56pp`, exact McNemar `p = 1.0000`**), at **`-93.39%` query prefill** and **`39.06%` avg `.kvb` VRAM** (`+10.94pp` over generic `L3`, `87.5%` blind ingest accuracy, `0` cutoffs, `0` leaked pages, `cold max cached_tokens == 0`).
   - **All `5/5` Mounted Branches Achieved Exact `0.0pp` Tie with Cold Flat (`26/40 = 65.0%` vs. `26/40 = 65.0%`!):**
     - `k1_unsplit_compact_agent`: `4/6 = 66.7%` vs. Flat `4/6 (0.0pp)`
     - `k4_turn_overlap`: `4/6 = 66.7%` vs. Flat `4/6 (0.0pp)` (`+50.0pp` over RAG!)
     - `k4_exemplar`: `5/8 = 62.5%` vs. Flat `5/8 (0.0pp)`
     - `l3_plus_ch1_idf` (v2 Prose Guard cut noisy fires `8 → 1`): `2/2 = 100.0%` vs. Flat `2/2 (0.0pp)`
     - **`l3_plus_ch2_sigreg` (9 unseen prose/structured docs):** **`11/18 = 61.1%`** vs. Flat **`11/18 (0.0pp)`** (`+16.7pp` over `L3`, `+11.1pp` over RAG!)
   - **Honest Single Gate Miss (`Gate 2b`):** On this 32-doc draw, plain RAG anomalously tied Cold Flat (`37/64`) by scoring `15/24` vs. Cold Flat `11/24` inside the `12` abstained `l3_only_abstain` tasks (`10/24`), so Auto v2 missed the `+3.0pp`-over-RAG gate (`-1.56pp`, `p = 1.0`). Even Cold Flat itself did not beat RAG on that draw.
3. **Rescuing the `12` Abstained Tasks — `HippocampalIndex-4M v3` (`Hippo-v3`, Tables 55B & 56):**
   - **Honest `v1/v2` `FAIL` (Table 55B):** Mounting `2 × 8k` contiguous bricks *behind* a `12.9k`-token `L3` tail scored only **`53.12%` (`17/32`)** (tying shuffled `4/9` on rescued tasks) because the stale `12.9k` `L3` tail anchored model attention!
   - **`Hippo-v3` `3/3 FULL PASS` (Table 56):** Routing via `EmbeddingGemma-2` `256d` MRL **`margin_mode="top_m_vs_median"`** (`0.180 ms`, `HippocampalIndex.decide_batch()` in [`hippocampal_index.py`](../../../kvlink/studio/hippocampal_index.py)) into **`8 × 2k` scattered `.kvb` micro-bricks (`K=8 sym_norm`, `4.36 ms`) WITHOUT the `12.9k` `L3` tail** lifted the `12` abstained tasks from **`41.67%` (`5/12`) → `66.67%` (`8/12`)** and vaulted combined Prospective v2 to **`65.62%` (`21/32`)** — **beating `Qwen3-Embedding` Dense-RAG (`62.50%`) at `-86.89%` combined query prefill** (`453.5` tok vs. `12,843`, `28.6×`↓), beating raw `1k` text passages by `+16.7pp`, and crushing the shuffled donor `.kvb` control (`25.00%`, **`+41.67pp`, `5W/0L`**)!
   - **Pure-Tensor Auto-Compressibility (`Phase 5.5d` `PASS`, Table 23):** The same already-extracted `IDX_K`/`SIGReg`/GDN tensor invariants also classify `L3`-safe vs. `L2`-mandatory bricks at **`0.9217` AUROC** on native `Qwen4` (**`+0.2451`** over surface regexes `0.6766`) and **`0.945–0.949`** zero-shot under format obfuscation where regexes collapse (`0.815`).

---

### 4. The Landmark `VoE-CoW` Kill-Switch (`Law L5 · Behavioral Target > Surface Norm`)

Now consider a coding agent editing files inside a live `.kvb` workspace. Every time the agent saves a file, should KVDeck re-prefill that file's `.kvb` brick (Copy-on-Write methylation)? If the edit only tweaks a comment, fixes indentation, or renames a local variable, re-prefilling wastes GPU cycles.

**The Tempting Neural Hypothesis (`VoE-CoW`):**  
*"Compute the GDN recurrent state delta $\|\Delta S\|_F / \|S\|_F$ or `SIGReg` embedding shift $1 - \cos(z_{\text{pre}}, z_{\text{post}})$ after an edit. Semantic bugs should cause a large 'Violation-of-Expectation' (VoE) spike; cosmetic edits should barely move the state!"*

**The Adversarial Length-Matched Test (`day_gpu1_sigreg_voe` Exp 2 — `Law L1` in Action):**  
Most naive edit-detection probes cheat by accident: semantic diffs happen to change more tokens than cosmetic diffs, so a simple token-length counter gets high AUROC. We built **`20` strictly length-matched counterfactual Python pairs** (`40` real edits from `20` LongBench v2 repos: `20` Cosmetic across `comment_wording`, `docstring_phrasing`, `local_var_rename`, `whitespace_formatting` vs. `20` Semantic across `flipped_comparison`, `off_by_one`, `inverted_boolean_guard`, `swapped_args_or_return`, `removed_exception_or_null_guard`) with **`0.0%` token-diff mismatch on `20/20` pairs** (`token_diff_length AUROC = 0.5000`). Pre-registered kill-switch: **`AUROC >= 0.90`**.

#### The Decisive Falsification Table

| Probe / Mechanism | ROC-AUC ↑ | 95% Bootstrap CI | Sem / Cos Ratio | Verdict (`>= 0.90` Gate) |
|---|---:|---|---:|---|
| `delta_gdn_rel_frob_early` (`L0..L8`) | **`0.2200`** *(inverted! `p=0.0285`)* | `[0.0925, 0.3525]` | `0.73×` | **FAIL — KILLED** |
| `delta_gdn_rel_frob_all` (all 24 layers) | `0.4475` | `[0.2800, 0.6150]` | `1.10×` | **FAIL — KILLED** |
| `delta_sigreg_cos` (`D=128`) | `0.5750` | `[0.4325, 0.7225]` | `1.18×` | **FAIL — KILLED** |
| `delta_gdn_cos_mid` (`L10..L18`) | `0.5825` | `[0.4200, 0.7325]` | `4.44×` | **FAIL — KILLED** |
| **`suffix_logit_kl`** (`KL(P_pre \|\| P_post)` on unchanged suffix) | **`0.7175`** (`p = 0.0014`) | `[0.5375, 0.8825]` | **`9.24×`** | **Secondary (Cross-File VoE)** |
| **`canonical_ast_hash()`** (deterministic AST + α-rename) | **`1.0000` (`40/40`)** | `[1.0000, 1.0000]` | $\infty$ | **PRODUCTION WINNER (`0.064 ms` CPU)** |

**Why Unsupervised Neural State Norms Failed:**  
Look at the edit-subtype breakdown:
- Cosmetic `local_var_rename` moved `δ_sigreg` by **`0.1467`** and `gdn_early` by **`0.0537`**.
- Semantic `off_by_one` (`[0] → [1]`, `+1 → -1`) moved `δ_sigreg` by only **`0.0475`** and `gdn_early` by **`0.0195`**.

A harmless local variable rename perturbs neural hidden states **`3.1×` MORE** than an off-by-one bug! Causal LM hidden states are faithful encoders of **lexical surface identity** (`term → part`), not alpha-equivalence classes. That is **Unifying Law L5 (Behavioral Target > Surface Norm)** in its purest form.

#### The Two-Part Production Architecture (`hippocampal_index.py` + `agent_gateway.py`)

1. **Intra-File CoW Gate → `canonical_ast_hash()`, `is_cosmetic_edit()`, & `FastASTCoWGuard` (`B5`):**
   Parse Python with `ast.parse()` (automatically ignoring comments & whitespace), strip leading docstrings (`_strip_python_docstrings`), and run a scope-aware **`_PythonLocalAlphaRenamer`** that rewrites pure body-local variables (`__loc_1_0`, `__loc_1_1`, …) while **keeping public function/class/parameter/attribute/import/global names intact** (so renaming a keyword argument is rightly flagged as semantic!). Result: **`1.000` AUROC (`40/40`) in `0.064 ms` unloaded CPU** (honest boundary: `1.304 ms` mean / `8.24 ms` max under heavy C8 CPU contention in `M07` marathons), skipping `100%` of cosmetic KV refreshes (`48/48`) while catching `100%` of semantic bugs (`48/48`). In production, **`FastASTCoWGuard`** ([`kvlink/studio/agent_gateway.py`](../../../kvlink/studio/agent_gateway.py), `B5`) stacks Tier-0 `sha256` byte-identity + Tier-1 diff-window lexical stripping ahead of `ast.parse()`, cutting loaded latency **`10.9×`** (`p50 = 0.157 ms`, `0` FN / `0` FP exact parity).
2. **Cross-File Invariant Contradictions → Downstream `suffix_logit_kl`:**
   Notice what happened when we measured **downstream predictive divergence** $D_{\text{KL}}(P_{\text{pre}} \,\|\, P_{\text{post}})$ strictly over *unchanged* tokens after the edit: all four cosmetic edits collapsed to `0.0049–0.0129`, while semantic edits jumped **`9.24×`** (`0.066–0.148`, `p = 0.0014`)! Thus `canonical_ast_hash` owns intra-file CoW, while downstream `suffix_logit_kl` (and `Sheaf-CoW` in [`M08`](M08_frontier_math_capstones.md)) is reserved for **cross-file semantic breaks** where File A changes a return contract that silently breaks an unedited caller in File B.
3. **Single-Owner Multimodal Brick Seam, Causal Masking & Branch Caching (`ComfyUI-MAINodes @ 5417f30+`):** Applying the same strict behavioral-ownership discipline to video-world bricks, `P1` pure-Python `brick_dials/` + `P2` `MAINodes_H3BrickDial` & `MAINodes_H3AttentionCoupler` enforce a **single-owner pre-`out_proj` seam** so concurrent brick dials never silently overwrite or double-mutate attention projections, now extended with **`Table 232b` Separable 3D-RoPE LUT (`3.73×` speedup, `6.74×` compression)** inside `H3DynamicRoomBrick`, **`MAINodes_H3AudioReactiveDialMask`** with full 2D/3D SAM2/SAM3 causal `(1,4,4,4,4)` mask auto-adaptation, and **`MAINodes_H3DiffBranchCache (Alpha)`** (vetted by **`Table 243`** Igor 8-angle red-team; see [M08 Track 9](M08_frontier_math_capstones.md)).

---

## Beat 2 · Interactive Permutation Lab

Launch [`notebooks/M05_jepa_sigreg_and_cow.ipynb`](../notebooks/M05_jepa_sigreg_and_cow.ipynb) to explore all three geometric & CoW mechanisms interactively (`<5s` on CPU in default `SCALE="cpu_fast"`, zero `torch`; flip `KVDECK_COURSE_SCALE=cuda_chonk` to run a **real PyTorch CUDA `640`-d × `4,096–16,384` brick isotropic whitening/SIGReg sweep**!):

1. **Experiment 1 — Anisotropic Cone (`cos ~ 0.77`) & `SIGReg` Strength Sweep (`λ ∈ {0.0, 0.1, 1.0, 10.0}`):** Construct a `640`-d collapsed cone with asymmetric Code vs. Prose domain shifts, sweep regularization strength `λ`, and watch `cos_collapse` plummet, `erank` jump `~4×`, and Code/Prose margins align.
2. **Experiment 2 — REAL `HippocampalIndex.route_dual_channel()` Permutation Sweep:** Index a multi-domain brick bank with `256 B/brick` FP16 `SIGReg` vectors, permute query types (`code_rare_symbol`, `prose_semantic`, `distractor_noise`) and thresholds `(idf_margin, sigreg_margin)` to watch Channel 1 vs. Channel 2 vs. Double-Abstain (plus v2 Prose Guard!).
3. **Experiment 3 — REAL `canonical_ast_hash()` & `is_cosmetic_edit()` vs. Surface L2 Norm:** Reproduce the `VoE-CoW` kill-switch on length-matched cosmetic vs. semantic Python edits — watching naive surface L2 fail (`local_var_rename >> off_by_one`) while `canonical_ast_hash` hits **`1.000` AUROC** and `mark_stale_if_semantic()` skips cosmetic invalidations.

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Curated Threads for Further Exploration
1. **InfoNCE vs. VICReg vs. LeJEPA `SIGReg` Theory:** Why does `SIGReg`'s Epps–Pulley characteristic-function penalty scale linearly $O(BDS)$ in batch/dimension while VICReg's explicit covariance off-diagonal penalty costs $O(BD^2)$ and only controls 2nd-order moments? Explore how `SIGReg` enforces full *higher-order* Gaussian isotropy on small batches (`B = 64–256`).
2. **Fast Multi-Language AST Canonicalization (`<0.1 ms` Under C8 Load):** Python's `ast.parse` runs in `0.064 ms` unloaded but rose to `1.304 ms` mean under C8 serving contention (`M07`). A tiny Rust/tree-sitter canonical AST hasher (for Python, Rust, TypeScript, C++/CUDA) drops loaded latency below `0.1 ms` across all repo languages.
3. **`Sheaf-CoW` — Cross-File Restriction Mismatch (`M08` Bridge):** `canonical_ast_hash` sees *only* one file at a time. When `utils.py` changes `parse_timeout()` from seconds to milliseconds, `caller.py`'s AST hash is unchanged even though its cached KV assumptions are now poisoned. Combining AST call-graph edges with downstream `suffix_logit_kl` (or sheaf restriction maps in [`M08`](M08_frontier_math_capstones.md)) closes the cross-file CoW gap.
4. **DPP Selection in Isotropic `SIGReg` Space (`M08` Bridge):** Once brick embeddings live uniformly on $\mathbb{S}^{127}$ (`erank ~ 80%`), selecting `K > 1` bricks by greedily taking top-`K` cosines risks mounting `K` near-duplicate shards. A Determinantal Point Process maximizing $\det(K_S)$ in `SIGReg` space selects *orthogonal, complementary* evidence bricks.

### Mini-16-Mode Self-Check

1. **Counterfactual:** *Suppose you train a `SIGReg` projector on `Qwen4` `IDX_K` with `λ = 1.0` and MSE+Hinge loss, **omitting** the `InfoNCE` term (`sigreg_lam1_pure`), and notice `cos_collapse` dropped `5.5×`. Why would deploying that checkpoint still degrade routing — and which second geometric metric (`erank` vs. `cos_collapse`) exposes the failure immediately?*
2. **Adversarial / Broken Near-Match:** *Look closely at `_collect_function_local_names()` in [`kvlink/studio/hippocampal_index.py`](../../../kvlink/studio/hippocampal_index.py). Suppose a developer edits `def retry(max_tries=3): ...` to `def retry(attempts=3): ...` (renaming a function parameter, not a body-local variable). Should `is_cosmetic_edit()` return `True` or `False`, and what would break in caller bricks if parameter names were alpha-canonicalized?*
3. **Inversion (How Could This Fake Success?):** *Imagine someone publishes a paper claiming `δ_gdn` unsupervised neural surprise achieves `0.94` AUROC for cosmetic vs. semantic code edits. What single experimental confound from `day_gpu1_sigreg_voe` Exp 2 would you check first — and what negative-control baseline (`AUROC = 0.5000`) proves the benchmark is honest?*
