# Flare (`hyperflare-inference-hotswap`) SM120 `PRO-KV + E8P-18b / Keyed-2R` Patch Blueprint

> **Scope & Safety:** Design-only blueprint for future non-destructive integration into `hyperflare-inference-hotswap`. Zero edits are made to `/mnt/weights/ai/flare/` or pinned `flare-h7-*` production binaries.
> **Empirical Receipt:** Table 232 (`RESULTS_T232_FUSED_PROKV_E8P_SM120.md`) — `6/6` SM120 gates PASS on RTX 5090 (`cc=12.0`), `0.449×` of stock `A0` (`2.23×` faster) on Qwen4 `D=256`, `0.392×` (`2.55×` faster) on Igor `D=128`, `12.0×` (6L) / `8.42×` (28L) key MSE reduction, `< 2.9e-6` max abs diff at `pos = 262,143`.

---

## 1. Brick Metadata & Wire Contract (Zero Packed-Stream Breakage)

- **Header Flag:** `KVB_FLAG_PROKV_MEAN = 1 << 4` (`0x10`) in KVB2/KVB3 `flags` and `extra_meta["prokv_mean_v1"]` (implemented in `kvlink_flare_adapter/prokv_e8p_bridge.py`).
- **Sidecar Payload:** Per-(QSA layer, KV head, channel) FP16 chunk-0 pre-RoPE mean `mu_k`:
  - **Qwen4-35B-A3B (`10` QSA layers, `H_kv=2`, `D=256`):** `10 × 2 × 256 × 2 B = 10 KiB` total (`d_rope=64, d_nope=192`).
  - **Igor / Muse-Glimmer-30B (`13` Global-NoPE layers, `H_kv=2`, `D=128`):** `13 × 2 × 128 × 2 B = 6.5 KiB` total (`d_rope=0, d_nope=128`).
- **Backward Compatibility:** Packed `E8P-18b` stream layout (`9 B / 4 codes` + FP16 per-row LS scale, `alpha = 1.19`) is **100% unchanged**. Bricks without `KVB_FLAG_PROKV_MEAN` route to the existing stock path.

---

## 2. Exact Rust / CUDA Seams in `hyperflare-inference-hotswap`

### Seam A — Brick Mount / Prefill Residual Subtraction (Rust Host + CUDA)
1. **Rust loader seam (`kv_cache_loader` / KVB2-KVB3 importer):**
   - Check `(header.flags & KVB_FLAG_PROKV_MEAN) != 0` and deserialize `mu_k` (`[L_qsa, H_kv, D]` FP16) into a resident device buffer (`<= 64 KiB` per active model).
   - Gate the entire fast path behind runtime env `FLARE_PROKV_E8P=1` (strictly `0` / OFF by default).
2. **CUDA prefill / cold-encode seam:**
   - Before `Keyed-2R` (`U_K = H_D D_2 Pi H_D D_1`) + `E8P-18b` (`alpha=1.19`) quantization:
     - Rotary slice `0..d_rope-1` (`0..63` for Qwen4): subtract `R(pos) mu_k[:d_rope]` in FP32.
     - NoPE slice `d_rope..D-1` (`64..255` for Qwen4, `0..127` for Igor): subtract `mu_k[d_rope:]` directly (zero trig).

### Seam B — SM120 Decode QK `A3_folded` Kernel (CUDA C++ / PTX)
1. **Per-step Query Precomputation (`< 3 us`, launched once per decode step inside CUDA Graph):**
   - Fold orthogonal `Keyed-2R` onto queries: `q_rot = q @ U_K^T` (`[H_kv, G_gqa, D]`), eliminating all `T ×` per-key inverse WHT/permutation butterflies.
   - Compute `(alpha, beta)` on `d_rope` dims ONLY (`[H_kv, G_gqa, d_rope/2]`):
     - `alpha = q1 * mu1 + q2 * mu2`
     - `beta  = q2 * mu1 - q1 * mu2`
   - For `mode="nope"` (`d_rope == 0`): skip `(alpha, beta)` completely (`<q, mu_k>` cancels identically in softmax!).
2. **48-bit Pure-FP32 Dekker FMA Phase Reduction (Zero FP64 Instructions on SM120):**
   - SM120 consumer/workstation GPUs (RTX 5090 / RTX PRO 6000) have `1:64` FP64:FP32 throughput.
   - Precompute once on host: `c_hi = (float)(inv_freq / 2pi)`, `c_lo = (float)((inv_freq / 2pi) - (double)c_hi)` plus L1-resident `(cos_step, sin_step)` `[BLOCK_R, d_rope/2]` (`<= 2 KiB`).
   - Per tile base `pos_base = pos_offset + tile_idx * BLOCK_R`:
     ```cpp
     float pos_f   = __int2float_rn(pos_base);
     float k       = floorf(pos_f * c_hi);
     float frac_hi = fmaf(pos_f, c_hi, -k);   // exact 24-bit fractional mantissa, 0 FP64 ops
     float frac_lo = pos_f * c_lo;
     float ang     = (frac_hi + frac_lo) * 6.283185307179586f;
     float c0 = __cosf(ang), s0 = __sinf(ang);
     ```
   - Combine in-register:
     ```cpp
     float a0 = alpha * c0 + beta * s0;
     float b0 = beta * c0 - alpha * s0;
     // s_t = (scale_t * <q_rot, q_e8_t> + <a0, cos_step[k]> + <b0, sin_step[k]>) * scale_qk
     ```
   - NoPE dims (`d_rope..D-1`) contribute **zero** trig and **zero** per-token bias (constant `<q_nope, mu_nope>` is softmax-invariant).

---

## 3. Rollout & Verification Checklist (When Flare Lane Opens)
1. Bit-equivalence gate: `max_abs_diff < 5e-6` vs FP32 reference at `pos = 260,096..262,143` for `d_rope ∈ {0, 64, 128, 256}` with `TF32=False`.
2. CUDA-Graph `R_ws` working-set latency gate (`AA ∈ [0.97, 1.03]`, cycled HBM `> 2.2× L2`).
3. Zero-leak 10-cycle VRAM check (`max_leak_bytes == 0`) and `FLARE_PROKV_E8P=0` bit-identical bypass check.
