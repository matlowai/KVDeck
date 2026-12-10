# Stage 34 — Live Architecture #5 (`Gemma 4 E4B`) `D/2`-Stride Proportional RoPE Control Proof

**Model:** `google/gemma-4-E4B-it` (`BF16`, `14.79 GiB` VRAM, `42` layers = `24` active KV [`20` SWA + `4` Global] + `18` KV-shared reuse layers, `sliding_window = 512`, `head_dim = 256`, `global_head_dim = 512`, `partial_rotary_factor = 0.25`, `num_key_value_heads = 2`, `0` GDN recurrent layers)  
**Engine:** `TransformersKVAdapter` + `Gemma4HybridAdapter` (`DynamicSlidingWindowLayer` + `activate_past_recording()` + `D/2`-stride `apply_proportional_rope_delta`, tested on `transformers 5.26.0` / `pip install -e ".[gemma4]"`)  
**Receipt:** [`experiments/results/stage34_gemma4_e4b_proprope_control_receipt.json`](../experiments/results/stage34_gemma4_e4b_proprope_control_receipt.json) · **Script:** [`experiments/python/exp_gemma4_proprope_control.py`](../experiments/python/exp_gemma4_proprope_control.py)

---

## 1. Live Measured KV Footprint (`google/gemma-4-E4B-it`)

| Layer Set | Active Layers | Head Dim | Measured BF16 | FP8-Equiv | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| All Active (`20` SWA + `4` Global) | `24` (`+18` shared reuse) | `256` / `512` | `56.0 KiB/tok` | `28.0 KiB/tok` | SWA layers cap at `511` tokens (`20.0 MiB` BF16 / `10.0 MiB` FP8 constant ring) |
| **Long-Context Marginal (`>512` tok, Global Only)** | **`4` Global** | **`512`** | **`16.0 KiB/tok`** | **`8.0 KiB/tok`** | Leaner than `Qwen4` (`10.9 KiB/tok` FP8) on E4B due to `18` KV-shared layers + `2` KV heads (contrasting with Gemma 4 `26B/31B`'s `112.6–450.6 KiB/tok`) |

---

## 2. Gate A — Live-Weight Key Relocation Parity (`delta_pos = +256, +1024`)

Comparing real `Gemma4TextAttention` keys at `pos = [delta .. delta+L-1]` against keys computed at `[0 .. L-1]` and relocated by `delta`:

| Relocation Strategy (`4` Active Global Layers, `D=512, R=128`) | `delta = +256` Max Err / Cosine | `delta = +1024` Max Err / Cosine | Interpretation |
| :--- | :---: | :---: | :--- |
| **`Gemma4HybridAdapter` (`D/2`-stride `x[p] <-> x[p+256]`)** | **`0.0178` / `0.999739`** | **`0.0318` / `0.999631`** | Near-exact orthogonal rotation (BF16 rounding floor; `cos >= 0.9996`) |
| Ugly-Twin #2: No Relocation (`delta = 0`) | `0.5801` / `0.783019` | `0.4863` / `0.805734` | Preserves `75%` passive NoPE dims, drifts on `25%` rotary dims |
| **Ugly-Twin #1: Naive `[0..2R)` Contiguous NeoX Partial-RoPE** | **`0.4580` / `0.735115`** | **`0.4863` / `0.736400`** | **Strictly worse than zero relocation** — mixes passive NoPE dims `[64..128)` into active rotary dims `[0..64)` |

---

## 3. Gate B — 4-Arm Multi-Brick Control (`6` Bricks, `5,803` Linked Tokens = `11.3×` Past `SWA=512`)

Zero-leak canary invariant verified programmatically (`0` canary strings in `T0` or back-binder); exact matched Gold prompt; hard `65,536` output token floor.

| Arm (`n=8`, `65,536` floor) | Pass@1 | Mean KL vs Gold | Max KL vs Gold | Top-1 Match | MeanGen (`MaxGen`) | Cutoffs | Mean TTFT (`Compose`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: Native Contiguous Gold** | `8/8` (`100.0%`) | `0.0000` | `0.0000` | `8/8` | `10.5` (`14`) | `0` | `379.19 ms` (`0.00 ms`) |
| **Arm 2: Modular KVLink (`D/2` Prop-RoPE)** | **`8/8` (`100.0%`)** | **`0.0214`** | **`0.1695`** | **`8/8`** | **`8.8` (`14`)** | **`0`** | **`65.65 ms` (`15.70 ms`, `5.78×`)** |
| Arm 4: Ugly-Twin #2 (`No-Reloc`) | `7/8` (`87.5%`) | `0.0369` | `0.2672` | `8/8` | `9.0` (`15`) | `0` | `52.35 ms` (`2.28 ms`) |
| **Arm 3: Ugly-Twin #1 (Naive `[0..2R)` NeoX)** | **`6/8` (`75.0%`)** | **`0.8628` (`40.3×` worse!)** | **`3.2970`** | **`6/8`** | `7.8` (`14`) | `0` | `66.76 ms` (`16.75 ms`) |

- **Mechanistic Failure Signature on Ugly-Twin #1 (`[0..2R)` NeoX):** Hallucinates `'checksum_0000'` on `p06_mid_storage_magic` (`KL = 3.297` vs `0.000` on `D/2` Prop-RoPE) and drops multi-hop arithmetic `p08_cross_file_sum` (`'5'` instead of `'12'`, `KL = 2.863` vs `0.170`), proving naive partial-RoPE is strictly worse than zero relocation on `25%`-Proportional RoPE models.

---

## 4. Gate C — Live Far-Field Mid-Bus Patch & Eviction (`0` Re-Prefill of Sibling Bricks)

- **Far-Field In-Place Brick Patch (`src/auth/tokens.py`, `~8×` beyond `SWA=512`):** **`PASS`** — single-brick re-encode `93.6 ms`, relink `53.9 ms`, output `'EPOCH-2027-CRIMSON-99'`, `old_value_leaked = False`, `0` cutoffs.
- **Mid-Bus Brick Yoink (`src/billing/ledger.py` evicted without touching remaining 4 bricks):** **`PASS`** — relink `10.6 ms`, output `'NOT_FOUND'`, `evicted_value_leaked = False`, `0` cutoffs.
