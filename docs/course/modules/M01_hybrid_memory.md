# Module 1 (`M01`) — Inside Hybrid Memory: Attention KV Caches vs. Gated DeltaNet Fast Weights

> **Unifying Law:** **L3 · Boundaries & Local-to-Global Gluing** (with foundations for **L2 · Curved Geometry** in `M02` & `M05`).
> **Prerequisites:** [M00: Measurement Hygiene](M00_measurement_hygiene.md) + standard Transformer self-attention (`Q, K, V`) and RoPE. Reference: [APPENDIX_SYSTEMS_AND_HARDWARE.md](../APPENDIX_SYSTEMS_AND_HARDWARE.md).
> **Interactive Lab:** [notebooks/M01_hybrid_memory.ipynb](../notebooks/M01_hybrid_memory.ipynb) (`<5s` CPU / `SCALE` toggle).

---

## Beat 1 — Core Text: What Physically Lives Inside a `.kvb` Brick?

If you learned Transformers on Llama-2 or Llama-3, "KV cache" means one simple thing: an identical `[K, V]` table at every single layer, growing linearly with sequence length $O(L)$ and rotated by NeoX RoPE across all `128` head dimensions.

Modern frontier long-context models broke that uniformity — because uniform full-attention KV caches explode VRAM (`327 KB/tok` on Llama-3-70B BF16 → `305 GiB` at `1M` tokens!). Instead, they are **hybrid memory machines** combining two fundamentally different storage physics inside a single forward pass.

### 1. Visual Comparison: Llama-3 vs. Qwen4-35B-A3B vs. Gemma-4-31B

```mermaid
flowchart TB
    subgraph L3["Llama-3 (Uniform Pure Attention)"]
        direction LR
        L3L["32 or 80× Full Attention<br/>O(L) KV every layer<br/>100% NeoX RoPE [0:128)<br/>StateStrategy.NONE"]
    end

    subgraph Q4["Qwen4-35B-A3B (Hybrid GDN + QSA Sparse)"]
        direction LR
        Q4G["30× Gated DeltaNet (GDN)<br/>O(1) Fast-Weight Matrix S_t<br/>StateStrategy.GDN_RECURRENT"] --> Q4A["10× QSA Sparse Attention<br/>O(L) KV (head_dim=256)<br/>MRoPE [0:64) + NoPE [64:256)<br/>+ Block-4 IDX_K [64:128]"]
    end

    subgraph G4["Gemma-4-31B (Pure-Attn SWA + Global)"]
        direction LR
        G4S["50× Sliding-Window (W=1024)<br/>O(W) Bounded KV (head_dim=256)<br/>StateStrategy.NONE"] --> G4G["10× Global Full Attention<br/>O(L) KV (global_head_dim=512)<br/>D/2-Stride Proportional RoPE<br/>(partial_rotary_factor=0.25)"]
    end
```

**Real Code Anchor — Pluggable Architecture Abstraction:**
In [kvlink/arch/base.py](../../../kvlink/arch/base.py#L18-L135), KVLink decouples every model's physical memory geometry behind two orthogonal enums inside `ArchCapabilities`:
- **`PositionalStrategy`**: `NOPE`, `RELATIVE_BIAS`, `ROPE_NEOX`, `ROPE_PROPORTIONAL` (Gemma-4 `D/2`-stride), `MROPE` (Qwen4-35B-A3B), `IMROPE` (Qwen3.5/3.8).
- **`StateStrategy`**: `NONE` (pure attention: Llama-3, Gemma-4), `GDN_RECURRENT` (Qwen4, Qwen3.5, Olmicro), `SLIDING_RING_SCONV` (bounded sliding ring + short-conv: Inkling 2 Mini).
- **`BrickKVPayload`**: Holds `kv_layers` (per-layer `(k, v)` tensors of shape `[1, H_kv, S, D]`), optional `recurrent_state` (GDN matrices), optional `local_state` (QSA compressed indexer keys / short-conv tails), and `orig_pos_offset`.

#### 1.1 Multi-Family `KVArchAdapter` Registry & `KVPlayground` Mid-Bus Yoink / DMA Reload
Rather than hard-coding one model family, [`kvlink/arch/registry.py`](../../../kvlink/arch/registry.py) auto-discovers (`resolve_arch_adapter()`) **7 registered `KVArchAdapter` families**:

| Canonical `arch_id` | Model Family | Positional Strategy | State Strategy | Relocation Behavior |
|---|---|---|---|---|
| **`olmicro_nope_gdn`** | `allenai/olmicro-{275m,810m,2.7b}` *(Apache-2.0, `$0` CPU/T4)* | `NOPE` (`rot=0`) | `GDN_RECURRENT` (`24` GDN + `6` Global) | **Zero key rotation** (`0.000000 nats` across orders); GDN via `decay_blend` / Löwdin |
| **`mistral5_nope_gdp`** | `Mistral 5` / `NemoChonk-Nano-95B-A7B` *(Live SM120 TP1)* | `NOPE` (`rot=0` MQA + DSA `index_k`) | `GDN_RECURRENT` (`32` rank-3 GDP `8,192`-elem + `8` Sparse MQA) | **Zero-copy `PageId` aliasing** (`alloc=0`, `5.16M` VRAM-resident on `1×96 GiB`, `40/40` to `769k`; [M09 §4.4](M09_lowlevel_kernels_and_arch.md)) |
| **`inkling2_local_relpos`** | `Inkling 2 Mini` | `RELATIVE_BIAS` | `SLIDING_RING_SCONV` (`40` SWA-1024 `mod 1152` + `8` Global) | **Zero RoPE shift**, `0` GDN; cyclic ring-buffer slot remap |
| **`rope_standard`** | `Llama-3`, `Qwen2.5` | `ROPE_NEOX` | `NONE` (Dense Global) | Standard NeoX half-rotation on `[0:rotary_dim)` |
| **`qwen35_gdn_imrope`** | `Qwen3.5-0.8B` / `Qwen3.8-27B` | `IMROPE` (`rot=64`, `[11,11,10,0]`) | `GDN_RECURRENT` (`48` GDN + `16` Full-Attn on 27B) | Text tokens reduce identically to NeoX `rot=64` |
| **`qwen4_gdn_mrope`** | `Qwen4-35B-A3B` *(Production Ref)* | `MROPE` (`rot=64`, `NoPE [64:256)`) | `GDN_RECURRENT` (`30` GDN + `10` QSA Sparse) | FP8 MRoPE shift (`[0:64)`) + untouched NoPE (`[64:256)`) + Block-4 `IDX_K` |
| **`gemma4_hybrid_prop_rope`** | `Gemma-4` (`E4B`, `12B`, `26B-A4B`, `31B`) | `ROPE_PROPORTIONAL` (`D/2`-stride `25%`) | `NONE` (`5:1` SWA + Global, tied `K=V`) | Pairs `x[p] ↔ x[p + D//2]`; zero-pads inactive `inv_freq` |

Every registered adapter runs interactively out of the box — with zero custom C++ required — through **`KVPlayground`** ([`kvlink/backends/playground.py`](../../../kvlink/backends/playground.py)) layered over `TransformersKVAdapter` ([`kvlink/backends/hf_transformers.py`](../../../kvlink/backends/hf_transformers.py)):
- `set_anchor(t0_text)` pins the immutable Slot-0 `T0` primer. (This was our Engine Law #10. **It fell on December 22, 2026:** when every file starts from the same text alone, files hide each other, and the model can say that a loaded file is not there. KVDeck now stores each file behind the files before it. [What happened](../../ENGINE_LAWS_STATUS.md).)
- `mount(id, text)` compiles independent bricks behind `T0` and places them on the live bus.
- `edit(id, new_text)` patches a single mid-bus brick in place (`0` re-prefill on untouched bricks).
- **`yoink(id, keep_in_ram=True)`** yanks a mid-bus brick straight out of live VRAM to Host CPU RAM (the model immediately answers `"NOT MOUNTED"` for facts inside that brick!).
- **`reload(id)`** DMA-reloads the yoinked brick from CPU RAM back into VRAM with **`prefill_tokens_recomputed == 0`**, while `reorder()` + `ugly_twin_check()` verify RoPE vs. No-RoPE KL live! *(See [M09 §4](M09_lowlevel_kernels_and_arch.md) for the low-level kernel and container internals behind each family.)*

---

### 2. Attention KV Caches: Non-Parametric Episodic Tables (`O(L)`)

An attention layer's KV cache is a **verbatim key-value lookup table**: every token $t$ writes one row $(k_t, v_t)$ that stays untouched forever. That makes attention unbeatable for **exact symbol retrieval, needle lookup, and many-shot exemplar copying** (`L4` in `M04`).

#### Relocating a `.kvb` Brick Without Re-Prefilling: RoPE vs. NoPE
Suppose brick $B$ was extracted starting at position $p_{\text{orig}}$ and is now mounted at a new starting position $p_{\text{new}}$ (shift $\Delta\text{pos} = p_{\text{new}} - p_{\text{orig}}$). Because RoPE is an orthogonal block-diagonal 2D rotation matrix $R(p)$ satisfying the group law $R(p_{\text{new}}) = R(\Delta\text{pos}) R(p_{\text{orig}})$:

$$k'_t = R(\Delta\text{pos})\, k_t \quad \text{on rotary dims } [0:\text{rotary\_dim}), \qquad k'_t = k_t \quad \text{on NoPE dims } [\text{rotary\_dim}:D).$$

You NEVER recompute the FFN, projections, or $V$! You only apply a cheap orthogonal rotation to the rotary slice of stored $K$ (and QSA compressed indexer keys in [qwen4_gdn_mrope.py](../../../kvlink/arch/qwen4_gdn_mrope.py#L126-L143)).

- **Partial RoPE / NoPE Tail (`Qwen4-35B-A3B`):** Qwen4's QSA layers have `head_dim = 256` with `rotary_dim = 64` (`rope_theta = 1e7`). Its Block-4 compressed selector keys (`IDX_K`, `128`-d) split cleanly in half:
  - Dims `[0:64]` carry **RoPE positional phase** (sensitive to $\Delta\text{pos}$).
  - Dims `[64:128]` are **NoPE (No Positional Encoding)** — strictly position-invariant!
- **Live Lab Receipt (`+64`-token shift test):** Shifting a real Qwen4 brick by `+64` tokens drops RoPE cosine similarity to **`0.6913`**, while the NoPE tail holds **`0.9923`**! That position-invariant `[64:128]` slice is the physical substrate for KVDeck's `SIGReg` Hippocampal Router (`M05`).
- **Gemma-4 `D/2`-Stride Proportional RoPE Pitfall:** In [gemma4_hybrid.py](../../../kvlink/arch/gemma4_hybrid.py#L49-L83), Gemma-4's global layers (`head_dim = 512`, `partial_rotary_factor = 0.25`) pair `x[p]` with `x[p + D//2]` (`p` with `p + 256`) and zero-pad `inv_freq` on inactive indices — NOT NeoX `[0:R)`. Using `StandardRoPEAdapter` on Gemma-4 silently scrambles every global layer!

---

### 3. Gated DeltaNet (GDN) Fast Weights: Online Gradient Descent (`O(1)`)

The other `30/40` layers of `Qwen4-35B-A3B` have **no per-token KV cache at all**. Instead, each head maintains a fixed-size **fast-weight associative memory matrix** $S_t \in \mathbb{R}^{d_v \times d_k}$ updated sequentially at every token $t$:

$$S_t = \alpha_t S_{t-1} + \beta_t \left(v_t - S_{t-1} k_t\right) k_t^T, \qquad y_t = S_t q_t.$$

*(Notation note: when stored in `(d_k, d_v)` row-key layout as in PyTorch/Helios tensors `[H, d_k, d_v]`, the identical update is written in transpose form $S_t^\top = \alpha_t S_{t-1}^\top + \beta_t k_t (v_t - S_{t-1} k_t)^T$ with readout $y_t = (S_t^\top)^T q_t$. Both are algebraically identical!)*

**Why this is online gradient descent:** Define the instantaneous associative recall loss $\mathcal{L}_t(S) = \frac{1}{2}\|S k_t - v_t\|_2^2$. Its gradient with respect to $S$ is:

$$\nabla_S \mathcal{L}_t(S_{t-1}) = \left(S_{t-1} k_t - v_t\right) k_t^T.$$

Therefore, **Gated DeltaNet is literally 1-step online gradient descent with weight decay $\alpha_t \in (0, 1]$ and step size $\beta_t \in (0, 2/\|k_t\|_2^2)$:**
- **Decay $\alpha_t$ (forgetting gate):** Controls the stability–plasticity horizon. After $T$ steps, an unrefreshed memory shrinks by $\alpha^T$ (at $\alpha = 0.5$, 10 steps erase $99.9\%$; at $\alpha = 0.99$, $90.4\%$ survives).
- **Delta term $(v_t - S_{t-1} k_t)$:** Unlike plain linear attention ($S_t = S_{t-1} + v_t k_t^T$), which blindly accumulates correlated keys until capacity saturates, the **delta rule** first *reads* what $S_{t-1}$ already predicts for $k_t$ and writes only the **prediction error**!
- **Step-size stability bound:** Just like GD on a quadratic, if $\beta_t > 2 / \|k_t\|_2^2$, the rank-1 update overshoots and oscillates/explodes exponentially!
- **The $O(1)$ payoff — and the `M02` cliffhanger:** Every brick's `30` GDN layers compress an entire `32k`–`128k` document into one constant-size state $S_{\text{brick}}$. Mounting **one** brick (`K=1`) is exact and saves `-92.9%` to `-99.8%` prefill! Mounting **$K$ independent bricks** (`K=4` or `K=8`) requires merging $K$ matrices $\{S_1, \dots, S_K\}$ into one — which is the geometric heart of **Module 2 (`M02`)**.

---

### 4. Anatomy of a `.kvb` / `KVB2OFFL` Brick & Special-Token Sanitization

When Flare/Helios offloads a `.kvb` brick via `POST /v1/kv/offload`, it emits a compact, zero-copy binary container parsed by [`parse_kvb2_offload_bytes()`](../../../kvlink/studio/auto_router.py#L679-L707) and [`extract_nope_idxk_from_kvb2_bytes()`](../../../kvlink/studio/auto_router.py#L720-L868):

```text
Offset                 Field                 Meaning
----------------------------------------------------------------------------------
[0 : 8]                magic                 b"KVB2OFFL" (8-byte ASCII signature)
[8 : 12]               version               uint32 LE (== 1)
[12 : 16]              header_len            uint32 LE byte length of UTF-8 JSON
[16 : 16+header_len]   header_json           {"brick_id", "n_pages", "plane_unit_bytes", ...}
[+0 : +8]              pages_len             uint64 LE byte length of plane-major blob
[+8 : +8+pages_len]    pages_blob            Plane-major pages (u_p * n_pages per plane p)
```

Inside `pages_blob`:
- **Data planes** store FP8 K+V pages (`65,536 B/page` per QSA layer).
- **Selector planes** (`plane_unit_bytes == 4096` for Qwen4's `10` QSA layers) store **`16` block-4 compressed records per 64-token page** × `128` BF16 dims (`16 × 128 × 2 = 4,096 B/page`).
- `extract_nope_idxk_from_kvb2_bytes()` unpacks BF16 → FP32 (in `<1 ms` with NumPy, or pure-stdlib fallback), slices the **NoPE half `arr[:, 64:128]`**, drops the first **`sink_drop_records = 4`** attention-sink records (`16` tokens), and mean-pools across real records → a **`10 × 64 = 640-d`** position-invariant brick fingerprint!

#### Honest Production Bug Catch: `<|...|>` Special-Token Injection & Fail-Closed Zero-Fill Unmount Law
During real repository indexing, we hit a nasty silent failure: source code files inside ML repos frequently contain literal special-token strings like `"<|im_end|>"`, `"<|vision_start|>"`, `"<|image_pad|>"`, or `"<|endoftext|>"` inside Python/JSON string literals! Passing raw `body_text` straight to `/v1/kv/extract` caused the tokenizer to parse those literals as **live control tokens** — terminating the brick mid-file or triggering multimodal pad errors!

**Production Fix ([kvlink/studio/adapters.py](../../../kvlink/studio/adapters.py#L215-L238)):**
```python
_SPECIAL_TOKEN_RE = re.compile(r"<\|([^\s|<>]{1,128})\|>")

def _sanitize_brick_body_text_with_count(text: str) -> tuple[str, int]:
    if not text or "<|" not in text:
        return text, 0
    return _SPECIAL_TOKEN_RE.subn(r"< |\1|>", text)
```
- Neutralizes `<|im_end|>` → `< |im_end|>` in **`body_text` ONLY** (leaving `system_prompt` chat templates untouched!).
- Leaves ordinary code operators (`a < b`, `(a | b) > 0`, `f <| x |> g` with spaces) **bit-identical**!
- Tracked live by **Sensor #5 (Brick Structural Health Lint)** (`total_neutralized_special_tokens`, `bricks_page_aligned_64`, locked down by [`test_extract_brick_sanitizes_special_tokens_in_body_only`](../../../tests/test_audit_sandbag_fixes.py#L162-L223)).

#### Universal Bounded-vs-Unbounded Hybrid State Dichotomy & Fail-Closed Unmount Law
Across **two distinct modern hybrid architectures** — MoE SSM-Attention (**`Qwen4-35B-A3B`**: `30` GDN + `10` QSA, `head_dim = 256`) and Dense SWA-NoPE (**`Igor` / `Muse-Glimmer-1.5-30B-NVFP4`**: `39` SWA-2048 + `13` Global-NoPE, `head_dim = 128`) — cold `.kvb` persistence obeys one universal split (see [M09 §4.6](M09_lowlevel_kernels_and_arch.md) for the SM120 Triton kernels and PCIe Gen5 timings):
1. **Bounded Local / Recurrent State Stays Bit-Exact Lossless (`0.00000000` Delta):** `Qwen4`'s `30`-layer GDN (`30.0 MiB` fixed, heavy-tail kurtosis `360–14,796` that loses `7.34%` SV1 under 2-bit) and `Igor`'s `39`-layer SWA-2048 (`78.0 MiB` fixed) are tiny and constant in sequence length — keep them **100% lossless (`0.00000000` max delta across all contexts up to `128k`)**.
2. **Unbounded Global KV Compresses Data-Free via `RHT + Bounded E8P-18b` (`2.3125–2.375 b/dim`):** Applying Randomized Hadamard Transform (`RHT-256` on `Qwen4`, `RHT-128` on `Igor`) Gaussianizes extreme global-KV outliers (`V` kurtosis `486.5 → Gaussian` on `Qwen4`, `10.90 → 2.83` on `Igor`), letting `E8P-18b` shrink a **`1M`-token cold brick to `1.92 GiB` (`Igor`) / `2.79 GiB` (`Qwen4`)** with zero calibration data — preserving **`100.0%` (`15/15`) S-NIAH EM all the way to `128k`** (`Keyed-2R` Right Key `79.2%` RULER EM, `ΔNLL +0.0302`, `400.0 MiB = 6.47×` vs. Wrong Key **`0.0%` EM, `-2.55` margin**!).
3. **Zero-Fill Attention-Sink Security Law ([`kvlink/studio/brick_mount_guard.py`](../../../kvlink/studio/brick_mount_guard.py)):** Never zero-fill a rejected, corrupted, or wrong-key global KV brick: `K = 0` tokens create a uniform `exp(0) = 1` softmax sink that silently bleeds into concurrent Vision (`12/12 → 8/12`) and Audio (`10/12 → 5/12`) organs! Always verify MAC/key before mount and **fail-closed unmount (`seq_len = 0`)**.
4. **Gaussian Host-RAM PLE Exception — `NO-RHT E8 ∩ E2M1 18b` (`Table 208`, Optional Dev/Capacity Tier Only):** Unlike heavy-tailed global KV (`kurtosis 10.9–486.5`), real `Qwen4-35B-A3B` Host-RAM PLE rows are textbook Gaussian (`kurtosis = 3.0544`, `row_rms_cv = 0.0861`), so skipping RHT loses `<= 0.01 dB` while running **`5.06×` faster** (`7.62 µs/row` vs. `38.54 µs/row` FWHT RHT)! `NO-RHT E8 ∩ E2M1 18b` shrinks Host-RAM PLE **`19.07 → 5.66 GiB`** (`-13.41 GiB` DDR5 freed, `11.85 dB` SQNR, `0.00000000` `E2M1` cast err, **`99.62%` PLE KL benefit retained** at `KL = 0.007887`) — strictly classified as an **optional dev/capacity tier** (`strict_production_0kl_gate_eligible = False`; never mixed into `0.00000000`-KL production gates, see [M09 §4.6](M09_lowlevel_kernels_and_arch.md)).

---

### Real Lab Receipts (Wins & Bug Catches)

| Finding | Measurement | Takeaway |
|---|---|---|
| **Single-Brick Mount (`H4` & Wave 9 `K=1`)** | **`-92.9%` to `-99.8%` query prefill** at `0.0pp` accuracy loss | Mounting a pre-extracted `.kvb` brick preserves exact hybrid state without re-reading context |
| **Live `+64`-tok Shift Invariance** | **`NoPE cos = 0.9923`** vs. **`RoPE cos = 0.6913`** | Block-4 `IDX_K[:, 64:128]` is genuinely position-invariant for routing (`M05`) |
| **Qwen4 Hybrid KV Footprint** | **`696,320 B/page`** (`10,880 B/tok`) vs. Llama-3-8B `131,072 B/tok` | `12×` smaller KV per token enables `1M` tokens in `10.625 GiB` |
| **`<\|...\|>` Injection Bug Caught** | `17/17` special tokens neutralized, `0` false positives on normal code | Sanitize `body_text` only; never sanitize `system_prompt` |
| **Cold Lattice Hybrid Split (`T188–189, 198B, 199`)** | **`1.92 GiB`** `1M` `Igor` (`78 MiB` SWA lossless) / **`2.79 GiB`** `1M` `Qwen4` (`30 MiB` GDN lossless); **`100%` (`15/15`) S-NIAH to `128k`** | Keep fixed GDN/SWA exact (`0.00000000`), compress unbounded global KV via `RHT + E8P-18b`, and fail-closed unmount (`seq_len = 0`) invalid bricks (`brick_mount_guard.py`) |
| **Gaussian Host-RAM PLE (`T208`, Optional Dev/Cap Tier)** | **`19.07 → 5.66 GiB`** (`kurtosis = 3.054`, `11.85 dB`, **`7.62 µs/row` = `5.06×`** < FWHT RHT, **`99.62%`** PLE KL benefit) | Gaussian PLE rows skip RHT cleanly (`NO-RHT E8 ∩ E2M1 18b`); strictly optional dev/capacity tier (`KL = 0.007887`, never mixed into `0.00000000`-KL prod gates) |
| **Stock-SGLang Igor Audio Overlay & Studio v2 Parity (`KVLink @ 4eec7c7 → 50e2a7a`)** | Stock-SGLang Igor Direct Neural Audio runtime overlay (`4eec7c7`); **`ASTRA-015`** Real-Data-Only & API parity (`5ce3ced`); **`ASTRA-022/NEON-015`** v2 DAW Timeline, reload history, Spatial Lens boot, & **`32/32` SDK parity** (`50e2a7a`, `102 passed -W error`) | Direct audio & hybrid-memory telemetry now plug cleanly onto stock SGLang + Studio v2 without mutating legacy Studio v1 |

**Code Anchors:** [kvlink/arch/base.py](../../../kvlink/arch/base.py) · [kvlink/arch/registry.py](../../../kvlink/arch/registry.py) · [kvlink/arch/qwen4_gdn_mrope.py](../../../kvlink/arch/qwen4_gdn_mrope.py) · [kvlink/arch/mistral5_nope_gdp.py](../../../kvlink/arch/mistral5_nope_gdp.py) · [kvlink/arch/qwen35_gdn_imrope.py](../../../kvlink/arch/qwen35_gdn_imrope.py) · [kvlink/arch/nope_gdn.py](../../../kvlink/arch/nope_gdn.py) · [kvlink/arch/gemma4_hybrid.py](../../../kvlink/arch/gemma4_hybrid.py) · [kvlink/backends/playground.py](../../../kvlink/backends/playground.py) · [kvlink/studio/adapters.py](../../../kvlink/studio/adapters.py) · [kvlink/studio/auto_router.py](../../../kvlink/studio/auto_router.py) · [kvlink/studio/brick_mount_guard.py](../../../kvlink/studio/brick_mount_guard.py)

---

## Beat 2 — Interactive Permutation Lab

Open and run **[`notebooks/M01_hybrid_memory.ipynb`](../notebooks/M01_hybrid_memory.ipynb)** (`<5s` on CPU in default `SCALE="cpu_fast"`, zero `torch`, or flip `SCALE="cpu_deep"` / `"cuda_chonk"`).

You will run three hands-on parameter permutations against **real `kvlink` modules**:
1. **GDN Fast-Weight Online-GD Simulator:** Permute decay $\alpha \in \{0.5, 0.85, 0.99, 1.0\}$ and write-rate $\beta \in \{0.25, 0.75, 1.0, 2.2\}$ to watch exponential forgetting, exact orthogonal associative recall, and $\beta > 2/\|k\|^2$ step-size blowup!
2. **Real `KVB2OFFL` Binary Synthesis & Positional Shift Permutation:** Construct a valid `KVB2OFFL` container with BF16 Block-4 `IDX_K` planes, decode it with real `kvlink.studio.auto_router.parse_kvb2_offload_bytes()` and `extract_nope_idxk_from_kvb2_bytes()`, and permute $\Delta\text{pos} \in \{0, 16, 64, 512\}$ comparing RoPE `[0:64]` decay, NoPE `[64:128]` invariance (`≈1.000`), and exact inverse RoPE relocation!
3. **Real Brick Sanitizer (`<|...|>` Injection Suite):** Permute adversarial chat/vision/FIM tokens vs. benign operators through real `_sanitize_brick_body_text_with_count()` and verify `system_prompt` preservation.

---

## Beat 3 — Go Deeper & Open Rabbit Holes

### Curated Threads to Revisit Later
1. **From Fast Weight Programmers to Test-Time Training (TTT):** Gated DeltaNet is a direct linear-memory descendant of Schmidhuber's Fast Weight Programmers (1992) and Widrow-Hoff delta learning (1960). Replacing the linear matrix $S_t$ with a 2-layer MLP updated by inner-loop GD leads to **TTT-MLP** — raising a tantalizing KVDeck question: how would you compose $K$ *nonlinear* TTT-MLP bricks? (Hint: tangent-space linearization / NTK Löwdin in `M02` & `M08`!)
2. **Attention Sinks & `sink_drop_records = 4`:** Notice why `extract_nope_idxk_from_kvb2_bytes()` drops the first `4` block-4 records (`16` tokens) before mean-pooling! Across virtually all causal Transformers, the earliest tokens absorb disproportionate softmax mass ("attention sinks", Xiao et al.) with anomalous key norms. Including those 4 records biases every brick's centroid toward boilerplate chat headers instead of document content.
3. **Partial RoPE & Frequency Allocation:** Why does Qwen4 rotate only `64/256` dims (`25%`) and Gemma-4 Global rotate only `128/512` dims (`25%`)? Separating positional addressing (`RoPE`) from content identity (`NoPE`) both stabilizes long-context extrapolation and gives KVDeck a free semantic index channel (`IDX_K[:, 64:128]`).

### 3-Question Mini-16-Mode Self-Check

1. **[Counterfactual]** Suppose you relocate a Gemma-4-31B Global KV brick (`head_dim = 512`, `partial_rotary_factor = 0.25`) by $\Delta\text{pos} = +4096$ using `StandardRoPEAdapter` (rotating `[0:128)` with NeoX split at `64`) instead of `Gemma4HybridAdapter` (`D/2`-stride pairing `x[p] ↔ x[p + 256]`). Which exact coordinate ranges get corrupted, and why would a naive `K=1` unshifted (`Δpos = 0`) smoke test completely miss the bug?
2. **[Adversarial / Broken Near-Match]** A well-meaning engineer refactors `extract_brick()` so `_sanitize_brick_body_text()` runs on the *entire rendered prompt* (chat template + `system_prompt` + `body_text`) instead of `body_text` only. What happens to Qwen4's `<|im_start|>system` and `<|im_end|>` role boundaries, and why did `test_extract_brick_sanitizes_special_tokens_in_body_only` explicitly assert `payload["chat_prefix_system"] == system_prompt`?
3. **[Inversion]** Under what exact condition does a Gated DeltaNet layer fail to store a new key-value pair even on a single brick (`K=1`) with $\alpha = 1.0$? Think about (a) capacity ($M > d_k$ linearly dependent keys) and (b) the step-size instability threshold $\beta_t > 2/\|k_t\|_2^2$.

---

*Next Module:* [M02: Composing `.kvb` Bricks & The Geometry of Interference](M02_kvb_composition_geometry.md)
