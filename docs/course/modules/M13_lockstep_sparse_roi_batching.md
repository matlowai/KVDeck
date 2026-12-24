# M13: Lockstep Sparse-ROI Multi-Variation Video Batching & 1-Block Crystal Weight Reuse

> **Navigation:** [← M12: 1M-Token Virtual-Memory KV OS](M12_million_token_virtual_memory_os.md) · [Course Index](../README.md) · [Blueprint](../COURSE_BLUEPRINT.md) · [Interactive CPU Lab (M13 Notebook)](../notebooks/M13_lockstep_sparse_roi_batching.ipynb) · [Math Primer](../APPENDIX_MATH_PRIMER.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md)  
> **Prerequisites:** `M00` (Measurement Hygiene & Real-Contract CPU Fixtures), `M08` (`Λ16` Crystal & H3 Video DiT), `M09` (SM120 Kernels & Active-Token FFN Packing), `M12` (Virtual-Memory KV OS & Pre-RoPE Multimodal Lattices).  
> **Unifying Laws in Action:** **L1 · Honest Measurement** (mandatory `K=1` sniff-first gate before scaling to `K=3`, real shipped ComfyUI loader & stock `comfy_kitchen` Video VAE, `4f_staircase` / `17f_seam` / `32 kHz` audio telemetry), **L3 · Boundaries & Local-to-Global Gluing** (1-block transient KV lifetimes, `halo_hops = 1` spatial-temporal ROI dilation, bit-exact outside-ROI & 4D-stereo audio scatter lock), and **L5 · Behavioral Target > Surface Norm** (ROI selectivity `in/out L1 = 37.6–52.4×` + `outside_roi_ssim = 0.9994–0.9995` on decoded pixels, not latent MSE alone).  
> **Code Anchors (`ComfyUI-MAINodes` @ `819a2d7`):** `h3_lockstep_variation_batch.py` (`H3LockstepBlockEngine`, `_LockstepBlockWeightReuseGuard`, `MAINodes_H3VariationPromptStack`, `MAINodes_H3LockstepVariationBatchSampler`), `h3_diff_branch_alpha.py` (`packed_active_token_mlp`, `compute_active_video_token_indices`, `dilate_mask_3d_spatial`), `examples/h3_penguin_story_fast_variations_batch.json`.

> [!IMPORTANT]
> **Correction, December 24, 2026: do not expect `2.20×`.** That number is real, but it belongs to one setup and one run. The same feature with newer default settings gave `0.97×` for two clips and `1.14×` for four. The gain depends on the settings, the size of the changed area and the number of clips, so we claim no fixed factor. The formula in this module was fitted to the first run and does not predict the newer one.

> [!NOTE]
> **Alpha / Research Preview Status:** Every live timing, VRAM, video, and `32 kHz` audio number in this module was captured on real Blackwell silicon (`NVIDIA RTX PRO 6000 Workstation Edition`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) running the exact shipped `ComfyUI-MAINodes` (`819a2d7`) + `MAINodes_H3AlphaV03Loader` (`Alpha v0.5b`, `balanced_w4a8_early_sigma`, stock `comfy_kitchen` `INT8 ConvRot` Video VAE) with zero mocks or bypasses, gated by zero-GPU real-contract CPU fixtures (`CUDA_VISIBLE_DEVICES="" pytest -W error`, `< 2 s`).

---

## Learning Objectives

By the end of this module you will be able to:
1. Quantify why **naive `B=4` simultaneous video DiT batching** explodes VRAM (`4×` activations + `4×` 50-block KV caches) while **naive `4×` serial generation** wastes **`119.24 s`** (`4 × 29.81 s` warm-vs-warm) re-computing `75–80%` unchanged background pixels and `32 kHz` stereo audio.
2. Trace the full **5-stage engineering arc** from `T242–T243` (`H3DiffBranchCache` same-seed prefix-fork) → `T246` (Active-Token FFN Packing, `5.10×` FFN / `4.43×` transient VRAM) → `T322/T327` (Lockstep 1-Block `(K_bg, V_bg)` Sparse-ROI Streaming with `max_live_kv_blocks = 1`) → `T329` (Design B `Λ16` 1-Block `w_i8` Weight Reuse, `4,900` reuses in Batch-4) → live shipped ComfyUI `R-BENCH-001` warm-vs-warm proof (**`54.14 s` vs `119.24 s` = `2.20× faster`**, marginal slope `ratio = 0.942 >= 0.70`, inside **`11.85 GiB` VRAM**).
3. Derive exact equations for lockstep step-wise compute `T_lockstep(K, α, f)`, `1`-block vs `L`-block KV VRAM ceilings, isolated asymmetric Sparse-ROI attention `Q_act × [K_bg; K_act_v; K_txt]`, and exact `0.0` outside-mask & cross-variation isolation.
4. Build and validate every law deterministically in `< 5 s` on CPU (zero `torch`) using [`notebooks/M13_lockstep_sparse_roi_batching.ipynb`](../notebooks/M13_lockstep_sparse_roi_batching.ipynb), and wire `MAINodes_H3VariationPromptStack` + `MAINodes_H3LockstepVariationBatchSampler` in ComfyUI.

---

## Beat 1 · Core Text: Physical Intuition & The 5-Stage Engineering Journey

### 0. The Bottleneck: Why Generating 4 Variations of One Video Shot Is Painful

Imagine a real creative workflow on a 50-block Audio-Video DiT (**MiniMax-H3**, `864×480 × 73f` at `24 fps` + `32 kHz` stereo audio, `20` Euler steps): you have a hero shot of a penguin waddling across a sunlit Antarctic glacier, and you want **4 simultaneous look-dev variations** — Base Penguin, Royal Crown + Crimson Scarf, Frost Crystal Bioluminescent Plumage, and Brass Goggles + Explorer Pack — all sharing the **exact same camera motion, glacier lighting, snow footsteps, and penguin chirp**.

Only **`20.0%` of pixels** (the penguin ROI `[288:576, 128:416]`, expanding to **`29.88%`** of video tokens after `halo_hops = 1` spatial dilation) actually change. The remaining **`70–80%`** of video tokens and **`100%`** of the `32 kHz` stereo audio tokens are invariant!

Yet both textbook approaches hit a wall:
- **Naive `4×` Serial (`B=1` repeated 4 times):** Runs the entire 50-block DiT `4` separate times. On `Alpha v0.5b` (`balanced_w4a8_early_sigma`), `1` warm clip takes **`29.81 s`** (`9.95 GiB` peak VRAM), so `4` clips take **`119.24 s`** — wasting `~80%` of all attention, FFN, and weight-dequantization work re-computing the exact same Antarctic sky and ice!
- **Naive Simultaneous `B=4` Batching (or 50-Block Cached KV):** Pushing `4` full dense token streams (`S ≈ 10,000–22,525` tokens each) through `50` blocks simultaneously multiplies activation tensors `4×`, and caching Base's full `50`-block `(K, V)` cache (`L = 50, H = 56, D = 128` BF16) adds **`4–12+ GiB`** of dead KV VRAM on top of model weights — blowing straight past `12–16 GiB` consumer GPUs!

**The KVDeck Inversion:** Step Base (`k = 0`) and all `K` variations (`k = 1..K`) **in lockstep, one DiT block at a time**. Inside block `i`, compute Base's `(K_base, V_base)` and decode the block's `Λ16` `INT8` crystal weights **once**, immediately process only the **`α`-fraction active ROI tokens** of all `K` variations against `[K_bg | K_act_v | K_txt]` (with packed active-token FFN), and **free both block `i`'s KV and `w_i8` before advancing to block `i + 1`**.

```mermaid
flowchart LR
    P0["Steps 0..fork_step-1 (6 steps)<br/>Run Base ONCE (shared prefix)<br/>Clone x_base -> x_var_1..K"] --> Loop

    subgraph Loop["Steps fork_step..19 (14 Lockstep Steps) — One DiT Block i at a Time (i = 0..49)"]
        direction TB
        W["1-Block Lambda-16 w_i8 Guard<br/>Dequant block i weights ONCE<br/>Reused across Base + K vars (4,900 hits)"]
        B["Base (k=0) Full Block i<br/>Record transient (K_base, V_base)<br/>max_live_kv_blocks = 1"]
        V["Variations (k=1..K) Sparse-ROI Block i<br/>Sparse Attn: Q_act_v x [K_bg | K_act_v | K_txt]<br/>Packed FFN: gather N_act -> fc1/gelu/fc2 -> scatter"]
        F["Immediate Block-End Free<br/>del K_base, V_base, w_i8<br/>live_kv_blocks_after = 0"]
        W --> B --> V --> F
    end

    Loop --> Out["Exact 0.0 Outside-ROI & Audio Lock<br/>4 Clips (73f + 32 kHz) in 54.14 s (2.20x warm, one setup)<br/>Peak VRAM = 11.85 GiB (+1.90 GiB vs 1-Clip)"]
```

Let's walk through all **5 engineering stages** — including the real bugs we caught and the honest limits that forced each stage to exist.

---

### Stage 1 · `H3DiffBranchCache` (`T242–T243`): Same-Seed Prefix-Fork & Real Container Traps

Our first prototype (`MAINodes_H3DiffBranchCache (Alpha)`) attacked the temporal axis:
- **Shared Prefix (`0 .. fork_step - 1`):** Because early denoising steps establish global layout, camera trajectory, and silhouette, running Base alone through `fork_step` and branching variations from the same `(seed, x_base)` eliminates `fork_step / S_total` of redundant steps immediately.
- **3D `active_mask` Outside-Lock + Strided `Diff-TeaCache`:** On post-fork steps, variation velocity updates outside the 3D ROI mask are hard-locked to Base (`outside_bg_max_abs_err = 0.0`), and optional `step_stride > 1` reuses Base-anchored residual velocity `Δv` on strided steps.
- **Live Smoke (`T242c`) & Real-Contract Bugs Caught (`T243`):**
  - `T242c` delivered a **`1.54×`** live speedup with exact `0.0` outside-mask drift.
  - **Packed-3D Tensor Bug Caught & Fixed:** Real ComfyUI H3 execution passes packed 3D latents of shape `(1, 1, 1651008)` inside a `NestedTensor` (where `torch.is_tensor(nt) == False` and `.detach()` raises `AttributeError`!). Toy 5D `(B, C, T, H, W)` unit tests completely missed this until real-contract fixtures caught it.
  - **4D Stereo Audio Fix:** MiniMax-H3 audio latents are **4D stereo `(B, 32, 2, audio_t)`** — locking audio required preserving the exact 4D container layout (`audio_max_abs_err = 0.0`).
- **The Honest Limit of Stage 1:** Even with `fork_step` and outside-mask velocity locking, every post-fork variation step still executed **100% dense FFN** and **100% dense self-attention** over all `N` tokens — throwing away `70–80%` of the computed activations at the end of every step!

---

### Stage 2 · Active-Token FFN Packing (`T246`): Why `torch.where` Still Wastes 100% of FFN FLOPs

In a 50-block DiT, the MLP (`fc1 -> gelu -> fc2`, `4×` hidden expansion) dominates both compute FLOPs and transient activation VRAM (`[N, 4D]`).

A naive masked implementation computes `y = torch.where(mask, mlp(x), y_base)`. That preserves exact `0.0` outside-ROI error, **but still executes 100% of the `fc1` and `fc2` GEMMs on frozen background tokens!**

**Stage 2 Rescue (`packed_active_token_mlp` in `h3_diff_branch_alpha.py`, `T246`):**
1. Dilate the 3D ROI mask spatially by `halo_hops = 1` (`dilate_mask_3d_spatial`) so boundary seams blend smoothly into the frozen background, yielding `N_act = α · N` active video tokens plus variation text tokens.
2. **Gather** ONLY the active indices `h_act = h.index_select(0, act_idx)` (`[N_act, D]`).
3. Run `fc1 -> gelu -> fc2` (chunked at `MLP_CHUNK_TOKENS = 8192` to cap transient peak VRAM) strictly on `h_act`.
4. **Scatter** `y_act` back into `h_base` at `act_idx`, leaving every outside-ROI video token and every audio token **bit-identical** to Base (`0.0` drift).
5. **Dense Fallback Guard (`dense_fallback_threshold = 0.60`):** When an ROI covers `> 60%` of tokens, gather/scatter overhead outweighs packing savings, so the engine automatically falls back to dense execution.

**Verified SM120 Silicon Result (`T246`, `@ 20%` ROI):**
- **`5.10×`** FFN compute speedup (**`1.73×`** end-to-end block speedup),
- **`4.43×`** reduction in transient MLP activation VRAM,
- **`0.000000`** exact outside-mask drift.

---

### Stage 3 · Lockstep 1-Block `(K_bg, V_bg)` Sparse-ROI Streaming (`T322 / T327`)

After Stage 2 packed the FFN, **dense self-attention** became the dominant remaining waste on every variation: computing `Q, K, V` for all `N` tokens and running `O(N^2)` SDPA when only `N_act = α N` tokens can legally change!

Why not cache Base's `(K_base, V_base)` across all `50` blocks and run each variation afterward?
- **The 50-Block KV Wall:** At `720p` (`S = 22,525, H = 56, D = 128`, BF16 `K+V`), one block's KV is `~615 MiB`, so `50` blocks demand **`~30.0 GiB`** of KV VRAM alone! Even at `864×480 × 73f` (`S ≈ 10,000`), `50` blocks demand **`~13.3 GiB`** — immediately OOMing `12–16 GiB` consumer GPUs.

**Stage 3 Rescue (`H3LockstepBlockEngine` in `h3_lockstep_variation_batch.py`, `T322 / T327`):**
Invert the loop order from `(for variation -> for block 0..49)` to **`(for block i = 0..49 -> Base, then variations 1..K, then FREE)`**:
1. **Base (`k = 0`) runs full block `i`:** Computes full `Q_base, K_base, V_base`, runs standard attention + MLP, and stores **only block `i`'s** `(K_base, V_base)` in a 1-block transient dict (`max_live_kv_blocks = 1`).
2. **Variations (`k = 1..K`) run Sparse-ROI on block `i`:**
   - Project **only active tokens** (`N_act` video + `N_txt` variation prompt tokens) through `qkv_proj` — fused across all `K` variations into a single high-occupancy GEMM!
   - For each variation `v` **strictly isolated** from every other variation (`0.0` cross-variation bleed!), assemble the asymmetric key/value bank `[K_bg | K_act_v | K_txt]` (reusing Base's frozen `K_bg, V_bg` directly!) and run asymmetric SDPA:
     $$\text{Attn}_v(Q_{\text{act}, v}) \;=\; \text{SDPA}\!\Big(Q_{\text{act}, v},\; [K_{\text{bg}} \mid K_{\text{act}, v} \mid K_{\text{txt}, v}],\; [V_{\text{bg}} \mid V_{\text{act}, v} \mid V_{\text{txt}, v}]\Big).$$
   - Because `Q_act_v` attends to **full `K_bg, V_bg`**, the edited subject (crown, crystal plumage, explorer pack) inherits **exact global scene lighting, shadows, and camera motion** from the untouched glacier background (`outside_roi_ssim = 0.9994–0.9995`), while `Q_bg` is never even computed (`outside_bg_max_abs_err = 0.0`)!
3. **Unconditional Block-End Free + `try / finally` Restore:** As soon as block `i` finishes all `K` variations, `kv_cache.clear()` immediately drops `(K_base, V_base)` (`live_kv_blocks_after = 0`, `kv_blocks_freed = 700` across `14 × 50` block steps), and `finally:` restores every original `blk.forward / attn.forward / mlp.forward` (`blocks_restored = True`).

---

### Stage 4 · Design B `Λ16` 1-Block `w_i8` Weight Reuse (`T329`)

One final subtle bottleneck appeared when running lockstep on our **`Λ16` Pure `W4A8 + W8A8` Crystal** (`Alpha v0.5b / v0.6b`, `9.14 GB / 3.64 bpw`):
- In `AlphaV03CrystalLinear` (`balanced_w4a8_early_sigma`), every linear layer dequantizes its packed `Λ16` 4-bit crystal weights into an `INT8` tensor `w_i8` on the fly before calling Blackwell `W8A8` Tensor Cores.
- In a lockstep block, Base + `K` variations hit the **exact same `qkv_proj`, `out_proj`, `fc1`, and `fc2` weights** back-to-back inside block `i`! Without reuse, we would dequantize the exact same `Λ16` crystal `K + 1` times per block.

**Stage 4 Rescue (`_LockstepBlockWeightReuseGuard`, `T329`):**
- On entering block `i`, `_LockstepBlockWeightReuseGuard.__enter__()` enables 1-block `w_i8` caching (`mod.set_lockstep_w_i8_reuse(True)`) on every `AlphaV03CrystalLinear` inside block `i`.
- Base dequantizes block `i`'s `w_i8` **once**; all `K` variations reuse that exact resident `w_i8` directly in `INT8` Tensor Cores (**`w_i8_reuses = 4,900`** in Batch-4!).
- On exiting block `i`, `__exit__()` unconditionally calls `mod.clear_lockstep_w_i8_cache()` — keeping peak VRAM flat at **`11.85 GiB`** for **4 simultaneous `73f` AV video clips** (only **`+1.90 GiB`** above a single `9.95 GiB` standalone clip!).

---

### Stage 5 · Real-Contract CPU Fixtures (`< 2 s`) & Live Shipped ComfyUI Proof

Before touching a GPU, every contract above is verified under `CUDA_VISIBLE_DEVICES="" pytest -W error` (`< 2 s`) with real `NestedTensor` AV containers, 4D stereo `(B, 32, 2, T_a)` audio, CFG `cond_or_uncond = [1, 0]`, and `try / finally` block restoration assertions.

On live hardware (`blackforge` GPU 0, `NVIDIA RTX PRO 6000 Blackwell`, `ComfyUI-MAINodes @ 819a2d7`, `MAINodes_H3AlphaV03Loader` `Alpha v0.5b` `balanced_w4a8_early_sigma`, stock `comfy_kitchen` `INT8 ConvRot` Video VAE + `32 kHz` Audio VAE), we ran the **Penguin Story `864×480 × 73f` (`24 fps`, `20` steps, `seed=242731`, `fork_step=6`, `halo_hops=1`, `20.0%` pixel ROI / `29.88%` halo-dilated tokens)** benchmark under our mandatory **Stage A `K=1` Sniff-First Gate (`16/16` PASSED)** before scaling to **Stage B Full Batch-4 (`K=3`)**:

#### Live Wall-Clock & Peak VRAM Proof (`R-BENCH-001` Warm-vs-Warm: `Batch of 1` vs `Batch of 2` vs `Batch of 4`)

*(After discarding a throwaway warmup pass so `K=0` does not pay cold CUDA/Triton JIT overhead; marginal slope `ratio = (37.59 - 29.81) / ((54.14 - 37.59) / 2) = 0.942 >= 0.70` — PASS.)*

| Mode | Clips | Warm Wall Time | vs. Naive Serial | Peak VRAM | VRAM Delta vs. 1-Clip | Outside-ROI Drift |
|---|---:|---:|---:|---:|---:|---|
| **Naive 1-Clip (`Base` Standalone, Warm)** | 1 | **`29.81 s`** | `1.00×` | **`9.95 GiB`** (`9.947 GiB`) | `0.00 GiB` | Reference |
| **Lockstep 2-Clip (`K=1`: Base + Var 1)** | 2 | **`37.59 s`** | **`1.59×`** vs. `59.62 s` | **`10.84 GiB`** (`10.843 GiB`) | `+0.90 GiB` | `0.000000` latent (`SSIM 0.99952`) |
| **Naive 4× Serial (`4 × Base`, Warm)** | 4 | `119.24 s` | `1.00×` | `9.95 GiB` | `0.00 GiB` | N/A |
| **Lockstep Batch-4 (`K=3`: Base + 3 Vars)** | **4** | **`54.14 s`** | **`2.20×`** (this setup only) | **`11.85 GiB`** (`11.845 GiB`) | **`+1.90 GiB`** | **`0.000000` latent (`SSIM 0.99947` mean)** |

#### Stage B Full Batch-4 (`K=3`) Kernel, Decoded Video & `32 kHz` Audio Telemetry

- **Kernel & Isolation Counters (ONE Lockstep Pass across `14` post-fork steps × `50` blocks):**
  - `ffn_packed_calls = 2,100` (**`13,633,200`** FFN tokens saved!), `sparse_roi_calls = 2,100`, **`dense_variation_calls = 0`**
  - `w_i8_reuses = 4,900` (1-block `Λ16` `w_i8` weight reuse active across Base + all 3 variations)
  - `max_live_kv_blocks = 1`, `live_kv_blocks_after = 0`, `kv_blocks_freed = 700`
  - `outside_bg_max_abs_err = 0.0`, `audio_max_abs_err = 0.0`, `blocks_restored = True`
  - `variation_roi_mean_abs_diff = [0.11675, 0.07768, 0.11605]` (strong subject divergence inside ROI!)

| Decoded Clip (Stock `comfy_kitchen` Video VAE) | Decode Time | Frozen Frames | `4f_staircase` (`<=1.25×`) | `17f_seam` | `outside_roi_ssim` | `inside_roi_l1` | `outside_roi_l1` | Selectivity (`in/out`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base Penguin** | `1.80 s` | `0` | `1.0142×` | `1.2563×` | Reference | — | — | — |
| **Var 1: Royal Crown** | `1.72 s` | `0` | `1.0135×` | `1.2381×` | **`0.99951`** | `0.02830` | `0.00057` | **`49.58×`** |
| **Var 2: Frost Crystal** | `1.72 s` | `0` | `1.0161×` | `1.2535×` | **`0.99951`** | `0.02251` | `0.00060` | **`37.64×`** |
| **Var 3: Explorer Pack** | `1.73 s` | `0` | `1.0114×` | `1.2201×` | **`0.99938`** | `0.03159` | `0.00060` | **`52.38×`** |

- **Decoded `32 kHz` Stereo Audio:** `2` channels, `97,600` samples (`3.05 s`), `rms = -48.31 dBFS`, `peak = -28.36 dBFS`, **`clip_count = 0`**, `is_finite = True`, `is_non_silent = True` — clean Antarctic wind, snow footsteps, and penguin chick chirp with zero clicks or drift.

#### Practical ComfyUI Workflow Walkthrough (`ComfyUI-MAINodes`)
Load `examples/h3_penguin_story_fast_variations_batch.json` directly in ComfyUI:
1. **`MAINodes_H3AlphaV03Loader`:** Keep the shipped default `balanced_w4a8_early_sigma` (`Alpha v0.5b` or `v0.6b`, `bf16`, `use_triton_if_available=True`).
2. **`MAINodes_H3VariationPromptStack`:** Encode Base + `1..4` variation prompts into a single `H3_VARIATION_STACK` socket (takes `2.39 s` total for 4 prompts).
3. **`MAINodes_H3LockstepVariationBatchSampler`:** Wire `model`, `base_positive`, `variation_stack`, optional pixel/SAM `active_mask` (or normalized `auto_mask_box`), `fork_step=6`, `halo_hops=1`, `reuse_lambda16_w_i8=True`, `lock_audio_to_base=True`. Outputs Base + all variation AV latents ready for stock `comfy_kitchen` Video VAE + `32 kHz` Audio VAE decode!

---

## Beat 2 · Minimal Exact Math & Verification Checklist

### (a) Step-Wise Compute Complexity `T_lockstep(K, α, f)` vs. Serial `(K + 1) T_base`

Let `S` be total denoising steps, `f = fork_step / S` be the shared prefix fraction (`f = 6/20 = 0.30`), `K` be the number of variations (`K + 1` total clips), and `α` be the halo-dilated active token fraction (`α = 0.2988` in Penguin Story).

- **Naive Serial Time:**
  $$T_{\text{serial}}(K) \;=\; (K + 1)\, T_{\text{base}}.$$
- **Lockstep Time (with 1-block `w_i8` reuse amortizing weight decode `c_w` across all `K + 1` streams):**
  $$T_{\text{lockstep}}(K, \alpha, f) \;=\; T_{\text{base}} \;+\; (1 - f)\, K \, T_{\text{base}} \cdot \Big(\gamma_{\text{attn}}(\alpha) + \gamma_{\text{ffn}}(\alpha) + \gamma_{\text{oh}}\Big),$$
  where:
  - Packed FFN scales strictly linearly with active tokens: $\gamma_{\text{ffn}}(\alpha) = \phi_{\text{ffn}}\,\alpha$ (with $\phi_{\text{ffn}} \approx 0.55$ of block compute),
  - Asymmetric Sparse-ROI Attention computes `Q_act` against full `[K_bg | K_act | K_txt]` ($\propto \alpha N \cdot N = \alpha N^2$, linear in $\alpha$!) plus `QKV/O` projections ($\propto \alpha N$), so $\gamma_{\text{attn}}(\alpha) = \phi_{\text{attn}}\,\alpha$,
  - $\gamma_{\text{oh}}$ captures fixed per-variation dispatch, RoPE/AdaLN modulation, and gather/scatter overhead (shrinking further when `w_i8` dequantization is amortized via `_LockstepBlockWeightReuseGuard`).
- **Predicted Speedup:**
  $$\text{Speedup}(K, \alpha, f) \;=\; \frac{K + 1}{1 + (1 - f)\, K \, \big((\phi_{\text{ffn}} + \phi_{\text{attn}})\alpha + \gamma_{\text{oh}}\big)}.$$
  At `f = 0.30`, `α = 0.2988`, and effective marginal variation cost `~0.385` per post-fork step (`R-BENCH-001` warm-vs-warm linear slope `ratio = 0.942`):
  - `K = 1` (`2` clips): `2 / (1 + 0.70 × 1 × 0.385) ≈ 1.58×` (measured `1.59×` in this setup)
  - `K = 3` (`4` clips): `4 / (1 + 0.70 × 3 × 0.385) ≈ 2.21×` (measured `2.20×` in this setup; `1.14×` with newer defaults)

### (b) `1`-Block vs. `L`-Block KV Memory Ceiling

For an `L`-block DiT (`L = 50`), `H` heads (`H = 56`), head dimension `D` (`D = 128`), sequence length `S`, and `b = 2` bytes (`BF16`), storing `K` and `V` for one block requires:
$$M_{\text{kv, 1-blk}} \;=\; 2 \cdot H \cdot S \cdot D \cdot b.$$
- **Full `L`-Block Cache (Naive):** $M_{\text{kv, }L\text{-blk}} = L \cdot M_{\text{kv, 1-blk}}$ (`50×` larger — `13.3 GiB` at `S = 10,000`, `30.0 GiB` at `S = 22,525`!).
- **Lockstep `1`-Block Streaming (`max_live_kv_blocks = 1`):**
  $$M_{\text{kv, lockstep}} \;=\; 1 \cdot M_{\text{kv, 1-blk}} \;+\; O\!\big(K \cdot \alpha \cdot S \cdot D \cdot b\big), \qquad \text{live\_kv\_blocks\_after} \;=\; 0.$$
  Even at `K = 3` (`4` clips), peak VRAM rises by only **`+1.90 GiB`** (`9.95 → 11.85 GiB`).

### (c) Isolated Asymmetric Sparse-ROI Attention Partition

Partition Base's `N` tokens into disjoint active ROI indices $\mathcal{A}$ ($|\mathcal{A}| = \alpha N$) and frozen background indices $\mathcal{B} = \{1, \dots, N\} \setminus \mathcal{A}$. For variation $v \in \{1, \dots, K\}$ with prompt tokens $\mathcal{T}_v$:
$$K^{(v)}_{\text{bank}} = \begin{bmatrix} K_{\text{base}}[\mathcal{B}] \\ K_v[\mathcal{A}] \\ K_v[\mathcal{T}_v] \end{bmatrix}, \qquad V^{(v)}_{\text{bank}} = \begin{bmatrix} V_{\text{base}}[\mathcal{B}] \\ V_v[\mathcal{A}] \\ V_v[\mathcal{T}_v] \end{bmatrix},$$
$$O_v[\mathcal{A} \cup \mathcal{T}_v] \;=\; \text{softmax}\!\left(\frac{Q_v[\mathcal{A} \cup \mathcal{T}_v]\,(K^{(v)}_{\text{bank}})^\top}{\sqrt{D}}\right) V^{(v)}_{\text{bank}}.$$
Because $K^{(v)}_{\text{bank}}$ contains **zero tokens from any other variation $u \ne v$**, cross-variation bleed is mathematically **`0.0`** by construction!

### (d) Exact `0.0` Outside-Mask Scatter Invariant

Define the scatter operator $\mathcal{S}_{\mathcal{A}}(h_{\text{base}}, h_{\text{act}})$ that copies $h_{\text{base}}$ and writes $h_{\text{act}}$ strictly at indices $\mathcal{A}$:
$$\forall j \in \mathcal{B}:\quad \big[\mathcal{S}_{\mathcal{A}}(h_{\text{base}}, h_{\text{act}})\big]_j \;=\; (h_{\text{base}})_j \quad\Longrightarrow\quad \max_{j \in \mathcal{B}} \big|x^{(v)}_j - x^{(\text{base})}_j\big| \;=\; 0.0.$$
And because audio tokens are excluded from $\mathcal{A}$ when `lock_audio_to_base = True`, $\max |a^{(v)} - a^{(\text{base})}| = 0.0$ identically across all 4D stereo `(B, 32, 2, T_a)` channels.

### Interactive CPU Verification Lab (`< 5 s`, Zero `torch`)

Run [`notebooks/M13_lockstep_sparse_roi_batching.ipynb`](../notebooks/M13_lockstep_sparse_roi_batching.ipynb) (`pytest -W error tests/test_course_notebooks.py`) to verify all 4 laws interactively:
1. **Exercise 1:** `1`-block lockstep vs. `50`-block cached KV VRAM simulator (`max_live_kv_blocks = 1` invariant).
2. **Exercise 2:** Active-Token FFN Packing FLOP reduction & exact `0.0` outside-ROI numerical equivalence across `α ∈ {0.10, 0.20, 0.35, 0.50}`.
3. **Exercise 3:** Sparse-ROI Lockstep Attention (`Q_act × [K_bg | K_act_var | K_txt]`) exact equivalence vs. masked full attention + `0.0` outside-mask & cross-variation bleed check.
4. **Exercise 4:** Speedup & VRAM scaling sweep (`K ∈ {1..8}`, `fork_step ∈ {0..14}`, `α ∈ {0.15, 0.25, 0.40}`) reproducing our measured `R-BENCH-001` warm-vs-warm `1.59×` (`K=1`) and `2.20×` (`K=3`) curves (`ratio = 0.942`)!

### Public-Hygiene & Pre-Scale Verification Checklist
- [ ] Run mandatory `K=1` sniff test first (`16/16` gates: `ffn_packed_calls > 0`, `sparse_roi_calls > 0`, `dense_variation_calls == 0`, `w_i8_reuses > 0`, `max_live_kv_blocks == 1`, `live_kv_blocks_after == 0`, `outside_bg_max_abs_err == 0.0`, `audio_max_abs_err == 0.0`, `blocks_restored == True`, `frozen_frames == 0`, `4f_staircase <= 1.25×`, `audio_clips == 0`, `outside_roi_ssim >= 0.985`).
- [ ] Keep shipped loader default (`balanced_w4a8_early_sigma`) — never silently downgrade quant or bypass Stock-Core `comfy_kitchen` Video VAE baselines.
- [ ] Confirm zero private filesystem paths in public docs, tests, or workflow JSONs.

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Research Threads
1. **Coupling with `< 1 ms` Mid-Step `x0_hat` Face / Subject Probes (Auto-Tracking Moving ROIs):**
   Right now, `active_mask` is either a static box or a pre-supplied SAM2/SAM3 mask. Because flow-matching DiTs expose an algebraic one-step clean prediction $\hat{x}_0 = x_t - \sigma_t v_\theta(x_t)$ at every step in `< 1 ms`, lightweight latent-space subject probes can automatically expand or track a moving ROI across frames `0..72` without ever running pixel-space segmentation!
2. **`Alpha v0.6b` (`-72.74 dBFS` Clean Audio Floor):**
   Upgrading the underlying `Λ16` crystal from `Alpha v0.5b` to **`Alpha v0.6b`** preserves the exact same `3.64 bpw` `w_i8` reuse path while dropping the `32 kHz` stereo audio noise floor down to **`-72.74 dBFS`** — ideal for dialogue-heavy multi-variation storyboards where every take shares studio-clean foley and voice.
3. **Regional LoRA (`model_stem`) Inside Lockstep Variations:**
   Because each variation `v` already has its own isolated active-token stream `h_act_v`, attaching per-variation Regional LoRA deltas (`model_stem`) strictly to `h_act_v` lets Variation 1 wear a custom LoRA costume while Variation 2 uses a different LoRA material — inside the exact same 1-block lockstep pass with zero background contamination!
4. **`12 GB` Consumer GPU Shared-Brain Multi-Shot Workflows:**
   Because Batch-4 fits in **`11.85 GiB`** peak VRAM (and Batch-2 in **`10.84 GiB`**), combining `MAINodes_H3LockstepVariationBatchSampler` with ComfyUI's `--lowvram` `model_prefetch` (already wired into `H3LockstepBlockEngine`!) unlocks simultaneous multi-take Audio-Video look-dev on mainstream `12 GB` consumer GPUs.

### Mini-16-Mode Check (Pause Before Proceeding!)
1. **Counterfactual:** Suppose a developer optimizes `H3LockstepBlockEngine` by concatenating all `K = 3` variations' active keys into one shared bank `[K_bg | K_act_1 | K_act_2 | K_act_3]` so SDPA runs in a single batched call instead of `K` isolated calls. What breaks physically in the rendered video, and which telemetry counter catches it?
2. **Adversarial Near-Match:** You set `ROI = 75%` of the frame (`α = 0.75`) on a `20`-step video and observe `ffn_packed_calls == 0` and `dense_variation_calls > 0` even though `H3LockstepBlockEngine` ran cleanly. Is this a bug or an intended guard, and why?
3. **Inversion:** Why does `outside_roi_ssim` on the **decoded pixels** read `0.9994–0.9995` (`outside_roi_l1 = 0.00057–0.00060`) even when the **latent-space** `outside_bg_max_abs_err` is mathematically **`0.000000`**? *(Hint: think about the receptive field of the Video VAE 3D convolutions right across the ROI boundary!)*
