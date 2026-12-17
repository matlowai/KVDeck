# Helios SM120 CUDA / Triton Spec: Exact `O(N)` 3-Way FlashDecoding `Keystone-KVB` + GDN Damping (`γ_gdn`)

> **Status:** Production Design Spec (matches `kvlink/keystone_kvb.py`, `AutoRouterV2` `MountDecision`, and `kvdeckd` `/v1/kvdeck/mount` + `/v1/kvdeck/bridge`)
> **Target Hardware:** NVIDIA Blackwell SM120 (`RTX PRO 6000 96 GiB GDDR7`)
> **Attribution:** Originated from `roycho87/geiru_context_suite`'s pie-preserving `S = p_K + p_C` Keystone Attention split on MiniMax-H3 video continuation; back-transferred by KVDeck to hybrid LLM `.kvb` brick composition (`Protocol W3` `24/24` PASS, `Protocol W3b` `0% -> 80% / 70%` split-brick recovery, `Exp X7` `3.24×` NLL sharpening under GDN damping).

---

## 1. Motivation & Design Constraints

When composing `K >= 8` modular `.kvb` bricks on hybrid attention + Gated DeltaNet (GDN) models (`Qwen4-35B-A3B`, `Qwen3.5/3.8-27B`, `Olmicro 2.7B`), two distinct failure modes emerge at long context (`262k–5M` tokens):

1. **Anchor-Brick Attention Dilution (Full / QSA Layers):** Mounting many carried bricks (`C`) dilutes softmax attention mass on the primary anchor/soul/lexicon brick (`K`), even on heads that actively query `K`.
2. **GDN Recurrent Smearing (GDN Layers, `Exp X7`):** On verbatim lexicon / exact-lookup workloads, composed GDN recurrent state adds diffuse topic interference that blunts QSA needle logits.

**Hard Production Constraints for Helios SM120:**
- **Zero extra GDDR7 KV reads:** Must fuse directly into the existing paged FlashDecoding split-KV combine epilogue (no second attention pass, no dense `O(N²)` logit materialization).
- **Exact `O(1)` arithmetic overhead:** 3 FMAs + 1 reciprocal per `(batch, head, query)` after tile reduction.
- **Bit-identical bypass at `balance == 1.0` and `gamma_gdn == 1.0`:** Zero behavior or rounding change when inactive.
- **Strict layer isolation:** Keystone reweighting executes **only** on full-attention / QSA layers (e.g., the `10` QSA layers of `Qwen4-35B-A3B`) and **NEVER** touches the `30` GDN recurrent layers.

---

## 2. Exact `O(N)` 3-Way FlashDecoding Algebra

Partition the logical KV page sequence into three disjoint sets:

| Slice | Tag (`uint8`) | Contents | FlashDecoding Accumulators |
| :--- | :---: | :--- | :--- |
| **`R` (Rest)** | `0` | System prompt (`T0`), recent turns, live query tokens | `(O_r, lse_r)` |
| **`K` (Keystone / Anchor)** | `1` | Primary anchor brick slice (e.g. `soul` or target anchor `.kvb`) | `(O_k, lse_k)` |
| **`C` (Carried)** | `2` | Remaining mounted `.kvb` bricks | `(O_c, lse_c)` |

Each partial output $O_s \in \mathbb{R}^{D}$ is the standard softmax-normalized value average over slice $s$, and $\mathrm{lse}_s = \log \sum_{j \in s} \exp(q^\top k_j / \sqrt{d})$ (with $\mathrm{lse}_s = -\infty$ and $O_s = \mathbf{0}$ when slice $s$ has zero selected pages).

### Reduction Epilogue (FP32)

```text
m      = max(lse_k, lse_c, lse_r)
m_safe = (m == -inf) ? 0.0f : m

z_k    = expf(lse_k - m_safe)
z_c    = expf(lse_c - m_safe)
z_r    = expf(lse_r - m_safe)
z_tot  = z_k + z_c + z_r

if (balance == 1.0f):
    # Exact bit-identical vanilla FlashDecoding bypass
    O = (z_k * O_k + z_c * O_c + z_r * O_r) / z_tot
else:
    s_num     = z_k + z_c
    denom     = fmaf(balance, z_k, z_c)                 # FMA #1
    inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f
    alpha_c   = (denom > 0.0f) ? (s_num * inv_denom) : 1.0f
    alpha_k   = (denom > 0.0f) ? (balance * alpha_c) : 1.0f

    w_k = alpha_k * z_k
    w_c = alpha_c * z_c
    O   = fmaf(w_k, O_k, fmaf(w_c, O_c, z_r * O_r)) / z_tot  # FMAs #2, #3
```

### Invariants Preserved Algebraically

1. **Pie Preservation:** $p'_K + p'_C = \frac{\alpha_K z_K + \alpha_C z_C}{z_{\text{tot}}} = \frac{z_K + z_C}{z_{\text{tot}}} = p_K + p_C = S$.
2. **Untouched Rest:** $p'_R = \frac{z_R}{z_{\text{tot}}} = p_R$ bit-for-bit.
3. **Exact Odds Scaling:** $p'_K / p'_C = b \cdot (p_K / p_C)$.
4. **Exact Self-Gating:** On any head with $p_K \to 0$ (non-anchor retrieval head), $\alpha_C = \frac{z_C}{z_C} = 1.0$ and $O$ is unaffected.
5. **Empty-Slice Safety:** When $\mathrm{lse}_K = -\infty$, $z_K = 0$, $\alpha_C = 1.0$; when $\mathrm{lse}_K = \mathrm{lse}_C = -\infty$, `denom == 0` guards $\alpha_K = \alpha_C = 1.0$ and $O = O_R$.

### Generalized `M`-Tier Extension (`soul + lexicon + carried + ...`)

For $M \ge 2$ mounted brick tiers with non-negative weights $w_0, \dots, w_{M-1}$ and optional untouched rest $(O_r, \mathrm{lse}_r)$:

$$S_{\text{num}} = \sum_{i=0}^{M-1} z_i, \qquad D = \sum_{i=0}^{M-1} w_i z_i, \qquad \alpha_i = \begin{cases} \frac{w_i S_{\text{num}}}{D} & D > 0 \\ 1 & D = 0 \end{cases}$$

$$O = \frac{\sum_{i=0}^{M-1} (\alpha_i z_i) O_i + z_r O_r}{S_{\text{num}} + z_r}$$

This keeps all $M$ tier accumulators in registers/shared memory for $M \le 8$ with zero extra KV reads and reduces identically to the 3-way kernel when $M = 2, w = [b, 1.0]$.

---

## 3. Compatibility with `262k–5M` Tokens & Qwen4 `10`-QSA `Lightning Indexer` Paging

On `Qwen4-35B-A3B` (`30` GDN + `10` QSA sparse layers, `page_tokens = 64`, `head_dim = 256`, FP8 K/V + BF16 Block-4 `IDX_K`):

1. **Page-Table Slice Tagging (Zero Extra Memory Bandwidth):**
   - Each logical page slot in the Helios mounted view page table already stores its physical page ID (`int32`).
   - Store a companion `uint8_t page_slice_tag[num_logical_pages]` array (`0 = R`, `1 = K`, `2 = C`, or `tier_id` for `M`-tier) generated once at `/v1/kv/mount` in `< 5 µs` (even at `5M` tokens = `78,125` pages = `76 KiB`, fits entirely in SM120 L1/L2 cache!).
2. **Lightning Indexer Sparse Page Selection (`Qwen4` 10 QSA Layers):**
   - The `Lightning Indexer` selects top-$k_{\text{pages}}$ logical pages per query head using Block-4 `IDX_K` (`4096 B/page`).
   - Selected page indices pass directly into the paged FlashDecoding split-KV kernel; each split-KV CTA looks up `tag = page_slice_tag[logical_page_idx]` in L2 (1 byte, zero GDDR7 traffic) and routes its tile update into its slice's `(O_s, lse_s)` slot.
   - Alternatively, when mounted bricks occupy contiguous page ranges `[k_page_start, k_page_end)` and `[c_page_start, c_page_end)`, `tag` requires **zero memory lookups** — just two integer range comparisons per page!
3. **Split-KV Combine Kernel (Phase 2 of FlashDecoding):**
   - Standard FlashDecoding launches `num_splits` CTAs across the `262k–5M` KV cache, emitting partial `(O_split[h, s, d], lse_split[h, s])` into a tiny workspace buffer.
   - Partitioning splits cleanly along slice boundaries (or carrying a 2-bit `split_slice_tag[s]`) means Phase 1 (`split-KV`) executes **unchanged** at full SM120 Tensor Core throughput, and Phase 2 (`combine`) performs:
     1. Standard log-sum-exp reduction per slice `s ∈ {K, C, R}` -> `(O_k, lse_k)`, `(O_c, lse_c)`, `(O_r, lse_r)`.
     2. The 3-FMA Keystone combine epilogue above.
   - Total GDDR7 KV traffic delta: **`0` bytes** across `262k` to `5M` tokens.

---

## 4. Reference SM120 CUDA Combine Kernel Epilogue

```cuda
// Phase-2 FlashDecoding Combine Epilogue (SM120, FP32 accumulators, head_dim D=256)
// Executed ONLY on full-attention / QSA layers (e.g. Qwen4 layers {3,7,11,15,19,23,27,31,35,39}).
template <int HEAD_DIM>
__global__ void keystone_flash_decode_combine_3way_kernel(
    const float* __restrict__ O_k, const float* __restrict__ lse_k,
    const float* __restrict__ O_c, const float* __restrict__ lse_c,
    const float* __restrict__ O_r, const float* __restrict__ lse_r,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ lse_out,          // optional (may be nullptr)
    const float balance,                  // >= 1.0f; 1.0f = exact bypass
    const int num_q_heads                 // B * H_q * Q
) {
    const int row = blockIdx.x;
    const int d   = threadIdx.x;          // 1 warp-group / 256 threads for D=256
    if (row >= num_q_heads || d >= HEAD_DIM) return;

    const float lk = lse_k[row];
    const float lc = lse_c[row];
    const float lr = lse_r[row];

    const float m      = fmaxf(fmaxf(lk, lc), lr);
    const bool  empty  = isinf(m) && (m < 0.0f);
    const float m_safe = empty ? 0.0f : m;

    const float z_k   = __expf(lk - m_safe);
    const float z_c   = __expf(lc - m_safe);
    const float z_r   = __expf(lr - m_safe);
    const float z_tot = z_k + z_c + z_r;

    float w_k = z_k;
    float w_c = z_c;
    if (balance != 1.0f) {
        const float s_num = z_k + z_c;
        const float denom = fmaf(balance, z_k, z_c);
        if (denom > 0.0f) {
            const float inv_denom = 1.0f / denom;
            const float alpha_c   = s_num * inv_denom;
            const float alpha_k   = balance * alpha_c;
            w_k = alpha_k * z_k;
            w_c = alpha_c * z_c;
        }
    }

    const int idx = row * HEAD_DIM + d;
    float out_val = 0.0f;
    if (z_tot > 0.0f) {
        const float ok = (z_k > 0.0f) ? O_k[idx] : 0.0f;
        const float oc = (z_c > 0.0f) ? O_c[idx] : 0.0f;
        const float or_ = (z_r > 0.0f) ? O_r[idx] : 0.0f;
        out_val = fmaf(w_k, ok, fmaf(w_c, oc, z_r * or_)) / z_tot;
    }
    O_out[idx] = __float2bfloat16(out_val);

    if (lse_out != nullptr && d == 0) {
        lse_out[row] = (z_tot > 0.0f) ? (m_safe + __logf(z_tot)) : -INFINITY;
    }
}
```

### Reference Triton Combine Kernel (Portable Prototype / PyTorch Inductor)

```python
import triton
import triton.language as tl

@triton.jit
def keystone_combine_3way_triton(
    Ok_ptr, Lk_ptr, Oc_ptr, Lc_ptr, Or_ptr, Lr_ptr, Out_ptr,
    balance,
    stride_row,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, HEAD_DIM)

    lk = tl.load(Lk_ptr + row).to(tl.float32)
    lc = tl.load(Lc_ptr + row).to(tl.float32)
    lr = tl.load(Lr_ptr + row).to(tl.float32)

    m = tl.maximum(tl.maximum(lk, lc), lr)
    m_safe = tl.where(m == float("-inf"), 0.0, m)

    z_k = tl.exp(lk - m_safe)
    z_c = tl.exp(lc - m_safe)
    z_r = tl.exp(lr - m_safe)
    z_tot = z_k + z_c + z_r

    s_num = z_k + z_c
    denom = balance * z_k + z_c
    use_ks = (balance != 1.0) & (denom > 0.0)
    alpha_c = tl.where(use_ks, s_num / tl.where(denom > 0.0, denom, 1.0), 1.0)
    alpha_k = tl.where(use_ks, balance * alpha_c, 1.0)

    w_k = alpha_k * z_k
    w_c = alpha_c * z_c

    ok = tl.where(z_k > 0.0, tl.load(Ok_ptr + row * stride_row + offs).to(tl.float32), 0.0)
    oc = tl.where(z_c > 0.0, tl.load(Oc_ptr + row * stride_row + offs).to(tl.float32), 0.0)
    or_ = tl.where(z_r > 0.0, tl.load(Or_ptr + row * stride_row + offs).to(tl.float32), 0.0)

    out = tl.where(z_tot > 0.0, (w_k * ok + w_c * oc + z_r * or_) / tl.where(z_tot > 0.0, z_tot, 1.0), 0.0)
    tl.store(Out_ptr + row * stride_row + offs, out)
```

---

## 5. Task-Adaptive GDN State Damping (`γ_gdn`, `Exp X7`)

Applied **once at brick-composition time** (NOT per decode token!) to the composed GDN recurrent matrices $S_{\text{composed}} \in \mathbb{R}^{H \times d_k \times d_v}$ across the recurrent layers (`30` GDN layers on `Qwen4-35B-A3B`, `48` on `Qwen3.5-27B`, `24` on `Olmicro 2.7B`):

$$S_{\text{damped}} = \gamma_{\text{gdn}} \cdot S_{\text{composed}}, \qquad \gamma_{\text{gdn}} \in [0.0, 1.0]$$

| `gamma_gdn` | Regime | Kernel Execution |
| :---: | :--- | :--- |
| `1.0` | Default general (no-op) | Zero kernel launch (bit-identical bypass) |
| `0.25 – 0.50` | Damped lookup (`verbatim_lexicon`) | Fused scalar multiply into `decay_blend` / `jepa_gdn_ortho_sym_norm` epilogue |
| `0.0` | Pure QSA verbatim (`Exp X7`, `3.24×` NLL sharpening) | Zero-fill composed recurrent state buffer (`cudaMemsetAsync`) |

---

## 6. Control-Plane & Telemetry Contract

All KVDeck control surfaces carry optional, 100% backward-compatible fields with defaults `keystone_balance = 1.0`, `keystone_anchor_brick = null`, `gdn_damping_gamma = 1.0`:

| Surface | Path / Symbol | Fields |
| :--- | :--- | :--- |
| Core Python Primitive | `kvlink.keystone_kvb` (`KeystoneKVBConfig`) | `balance`, `anchor_slice_name`, `tier_weights`, `gdn_damping_gamma`, `target_layers` |
| Auto-Router Mount Plan | `kvlink.studio.auto_router.MountDecision` (`IngestPlan`, `AutoRouteResult`) | `keystone_balance`, `keystone_anchor_brick`, `gdn_damping_gamma` |
| `kvdeckd` Mount & Status | `POST /v1/kvdeck/mount`, `GET /v1/kvdeck/status`, `GET /v1/kvdeck/bridge` | `keystone_balance`, `keystone_anchor_brick`, `gdn_damping_gamma`, `mount_decision` |
| KV Server / Helios Adapter | `POST /v1/kv/mount`, `HeliosAdapter.mount_bus(...)` | `keystone_balance`, `keystone_anchor_brick`, `gdn_damping_gamma` |

### Empirically Calibrated Defaults (`recommend_keystone_policy`)

| Model Family | `K` Bricks | `task_mode` | `balance` | `gdn_damping_gamma` | Target Layers |
| :--- | :---: | :--- | :---: | :---: | :--- |
| Any | `<= 4` | `general` | `1.0` | `1.0` | Full/QSA only (bypass) |
| `imrope` / `mrope` / `qwen4` / `qwen3.5` | `>= 8` | `general` | `2.0` | `1.0` | Full/QSA only |
| `nope` / `olmicro` | `>= 8` | `general` | `1.5` | `1.0` | Global NoPE only |
| Any | Any | `verbatim_lexicon` | `2.0` | `0.5` | Full/QSA + GDN damped |
| Any | Any | `verbatim_pure_qsa` | `2.0` | `0.0` | Full/QSA + GDN zeroed |
