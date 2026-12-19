# Module 9 (`M09`) — Low-Level Brick Engineering: BPE Seam Legality, `KVB3` Integrity, FP8 MRoPE Kernels & Cross-Architecture Geometry

> **Navigation:** [← M08: Frontier Math Capstones](M08_frontier_math_capstones.md) · [Course Index](../README.md) · [Math Primer](../APPENDIX_MATH_PRIMER.md) · [Systems & Hardware](../APPENDIX_SYSTEMS_AND_HARDWARE.md) · [Interactive Notebook (`M09`)](../notebooks/M09_lowlevel_kernels_and_arch.ipynb) · [M10: KV-OS v3 Coherency & Time-Machine →](M10_kvos_coherency_and_timemachine.md)  
> **Prerequisites:** `M01` (Hybrid KV vs. GDN), `M02` (Multi-Brick Composition), `M06` (Cross-Scale KV Transport).  
> **Unifying Laws in Action:** **L3 · Boundaries & Local-to-Global Gluing**, **L2 · Curved Geometry > Flat Euclidean**, and **L4 · Declarative vs. Non-Parametric Duality**.

---

## Learning Objectives

By the end of this module you will be able to:
1. Prove why naive whitespace page padding (`[198]*r`, `[220]*r`) triggers **two-sided BPE seam poison** (`47×` KL spikes and `16.8×` reasoning bloat) and enforce exact round-trip legality via [`kvlink/bpe_seam.py`](../../../kvlink/bpe_seam.py).
2. Read, construct, and verify fail-closed **4 KiB-aligned `KVB3` containers** (`CRC32C` + 5× `BLAKE2b-128` identity tags + `IDX_K`-first layout) in [`kvlink/kvb_format.py`](../../../kvlink/kvb_format.py).
3. Explain the exact algebra behind **SM120 FP8 E4M3FN in-place MRoPE rotation** (`k_descale` commutativity + zero-requant `uint4` NoPE streaming) across Kernels 1–9 of `helios/src/kvlink/kvb2_fp8_mrope_shift.cu`.
4. Navigate **cross-architecture KV geometry traps** across `Qwen4-35B-A3B`, `Gemma-4` (`D/2`-stride `25%` proportional RoPE + tied `K = V` global layers), and `DeepSeek-V4.1-Flash` (`CSA2/MLA` FP4 + `196B` Layer 1/14 Engram — why raw MLA→GDN KV transfer is a **Hard NO-GO** while a `<15 GiB` **Platonic Engram Cartridge** into Qwen4 Layer-2 PLE is a falsifiable Conditional GO!).

---

## Beat 1 · Core Text: From Token Seams to SM120 Kernels & Cross-Family Architectures

### 1. Two-Sided BPE Seam Poison: Why Page Padding Is Not Inert Whitespace

When modular KV systems compile independent files into fixed GPU pages (`page_tokens = 64` for `Qwen4` / `Llama-3` / `Olmicro`; `128` for `Inkling 2 Mini` / `Gemma-4`), every file whose token length is not a multiple of `page_tokens` needs `rem` padding tokens to close the last page.

A naive engineer pads with repeated single-newline tokens (`[198] * rem`) or repeated single-space tokens (`[220] * rem`). **That single line of code silently poisons hybrid models:**

- Every modern byte-level BPE code tokenizer (`Qwen4`, `Inkling 2 Mini`, `Qwen3`, `Llama-3`, `Olmicro`) includes merged multi-whitespace tokens (`"\n\n"`, `"\n\n\n"`, `"  "`, `"    "`, `"\t\t"`).
- Consequently, raw natural text can **never** emit the unmerged bigram `[198, 198]` (two separate single-newline tokens) or `[220, 220]`.
- Feeding unmerged `[198, 198]` tokens across a brick boundary injects an out-of-distribution impulse directly into **30 Gated DeltaNet layers** (`Qwen4`) and **48 width-4 causal short-convolutions (`sconv W=4`)** (`Inkling 2 Mini`)!

#### Verified Empirical Damage & Five-Tokenizer Audit ([`docs/BPE_SEAM_AUDIT.md`](../../BPE_SEAM_AUDIT.md))

- **Live `Qwen4-35B-A3B` (`30k`-tok `django-17087`):** Just **7 unmerged `[198]` pad tokens** caused a **`47×` KL spike (`0.0042 → 0.1987`)** and **`16.8×` reasoning bloat (`182t → 3,061t`)** — cured `10.3×` (`298t`) by `BpeValidPagePadder`.
- **Live `Inkling 2 Mini` (`sconv W=4`):** A *left-only* pad ending in `198` (`"\n"`) right before a downstream brick starting with `198` (`"\n### FILE:"`) recreated `[198, 198]` across the right seam, shocking all 48 short-convolutions!

To close both seams permanently, [`kvlink/bpe_seam.py`](../../../kvlink/bpe_seam.py) enforces the **Two-Sided Seam Legality Invariant** for brick tail $u$, alignment pad $v$ (`len(v) == rem`), and downstream brick head $w$:

$$\mathrm{encode}\big(\mathrm{decode}(u \mathbin{\Vert} v \mathbin{\Vert} w)\big) \;=\; u \mathbin{\Vert} v \mathbin{\Vert} w$$

with **zero** adjacent unmerged `[nl, nl]` tokens inside $v$ or across $(u_{-1}, v_0)$ or $(v_{-1}, w_0)$. Across **`22,000` seam-remainder cases per strategy** (`400` boundary pairs × `11` remainders × `5` production tokenizers):

| Production Tokenizer | Vocab | Raw Unpadded Illegal | Naive `[nl]*r` Valid (`[nl,nl]`%) | Naive `[" "]*r` Valid | Left-Only `BpeValid` (`[nl,nl]`%) | **Two-Sided `BpeValidPagePadder`** |
|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`** | `248,077` | `18.0%` | `1.2%` (`93.5%`) | **`0.0%`** | `80.5%` (`9.1%`) | **`100.0%` (`0.0%`)** |
| **`Inkling 2 Mini`** | `200,058` | `17.0%` | `1.2%` (`93.5%`) | **`0.0%`** | `80.9%` (`9.1%`) | **`100.0%` (`0.0%`)** |
| **`Qwen3` / `Llama-3` / `Olmicro`** | `100k–152k` | `19.5%` | `0.4%` (`93.0%`) | **`0.0%`** | `79.5%` (`0.05%`) | **`100.0%` (`0.0%`)** |

Notice two shocking lessons: **(1)** even *unpadded* raw brick concatenation produces `17.0%–19.5%` illegal seams, and **(2)** left-only padding still leaks `~20%` right-seam merges (`9.1%` direct `[198, 198]` shocks on Qwen4 & Inkling 2) until non-merging comment/separator templates (`"# - ... ~"`, `"~"`, `"|"`, `"^"`, `"@"`) are verified against *both* neighbors!

---

### 2. Fail-Closed Storage: The 4 KiB-Aligned `KVB3` Binary Container

Once a brick is extracted cleanly, it must survive NVMe storage, host-RAM warm caches, and concurrent multi-agent mounts without silent corruption or cross-primer contamination. [`kvlink/kvb_format.py`](../../../kvlink/kvb_format.py) defines the pure-stdlib reference implementation of the **4 KiB-aligned `KVB3` container**:

```text
Offset 0x0000  [4,096 B]  Kvb3Superblock (136 B LE header + 3,960 B zero pad)
                          magic="KVB3\0\0\0\0", version=3.0, header_crc32c (Castagnoli)
                          5x BLAKE2b-128 identity tags:
                            model_arch_id | primer_hash | params_hash | content_hash | payload_hash
Offset 0x1000  [4 KiB*M]  Section Table (64 B per Kvb3SectionSpec, padded to 4 KiB)
                          (kind, layer, dtype, flags, row_bytes, row_tokens, rows, offset, bytes, crc32c)
Offset 0x2000+ [4 KiB*..] 4 KiB-aligned Section Payloads (IDX_K placed FIRST for 1-read routing!)
```

Three systems invariants make `KVB3` production-hardened for NVMe `O_DIRECT` / `mmap`:
1. **10 Typed Section Kinds (`KvbSectionKind`):** `TOKENS (1)`, `ATTN_K (2)`, `ATTN_V (3)`, `ATTN_KV_GROUP (4)`, `IDX_K (5)`, `RECR_B/A/R (6/7/8)`, `PLE_P (9)`, `HOT_GROUPS (10)` — plus forward-compatible `SECTION_FLAG_OPTIONAL = 1 << 0` (used by `.kvb4` drafts for `PLATONIC_SIGREG_LATENT = 11` and `SUPERBLOCK_FLAG_DEROPE_CANONICAL = 1 << 1`).
2. **Contiguous `IDX_K`-First Layout (`order_sections_idx_k_first`):** Placing `IDX_K` selector keys immediately after the section table lets a router read *only* the routing summary in a single contiguous 4 KiB NVMe read without faulting megabytes of `ATTN_K/V` pages into RAM.
3. **Two-Phase Atomic Crash-Safe Commit + Fail-Closed Verification:** `write_kvb3()` writes a zeroed placeholder superblock, streams all 4 KiB-aligned sections + `fsync()`, seeks back to byte `0` to write the finalized superblock (`payload_hash` + `header_crc32c`), `fsync()`s again, and atomically `os.replace()`s the temp file. `read_kvb3()` refuses any bit-flip (`KvbFormatError`), truncation, unknown major version, or mismatched `model_arch_id / primer_hash / params_hash` (`KvbIdentityError`).

---

### 3. SM120 FP8 E4M3FN In-Place MRoPE Rotation & Batched Kernels (Kernels 1–9)

In `M02` we studied Kernels 10–12 (GDN Löwdin orthogonalization). Beneath them in `helios/src/kvlink/kvb2_fp8_mrope_shift.cu` sit **Kernels 1–9** — the Blackwell SM120 (`RTX PRO 6000 / gb202`) assembly line that mounts quantized KV bricks at sub-millisecond latency without re-running prefill!

#### The Algebraic Gem: Why FP8 In-Place Rotation Commutes With `k_descale`

Helios stores paged keys `main_k_cache` (`[max_pages, 64, 2, 256]`, `32,768 B/page`) in **FP8 E4M3FN** (`max_finite = 448.0`) scaled by a per-layer scalar `k_descale` $s > 0$: $k_{\text{real}} = s \cdot k_{\text{fp8}}$. Suppose we relocate a brick by $\Delta p = \text{pos}_{\text{target}} - \text{orig\_pos\_offset}$. On every 2D rotary pair $(p, p + \text{half\_rot})$ for $p \in [0, 32)$ (`rotary_dim = 64`, `rope_theta = 1e7`):

$$R(\Delta p) = \begin{pmatrix} \cos(\Delta p\,\omega_p) & -\sin(\Delta p\,\omega_p) \\ \sin(\Delta p\,\omega_p) & \cos(\Delta p\,\omega_p) \end{pmatrix}, \qquad \omega_p = \theta^{-2p / d_{\text{rot}}}.$$

Because $R(\Delta p)$ is **linear and orthogonal** ($\|R(\Delta p) x\|_2 = \|x\|_2$), scalar multiplication commutes identically:

$$\frac{1}{s}\, R(\Delta p)\big(s \cdot k_{\text{fp8}}\big) \;=\; R(\Delta p)\, k_{\text{fp8}}!$$

**Consequence (`Kernel 4` & `Kernel 5`):** Rotating paged FP8 keys in-place needs **ZERO lookup of `k_descale`** (`inv_descale = 1.0f`)! Even better, in **`Kernel 5` (`kvb2_batch_copy_shift_main_k_fp8`)**, each 64-thread block splits into two overlapping warps:
- **Warp 0 (`tid < 32`):** Decodes FP8 rotary dims `[0..63]` → applies NeoX half-rotation $R(\Delta p)$ → saturates back to FP8 E4M3FN.
- **Warp 1 (`tid >= 32`):** Streams all `192` **NoPE dims `[64..255]`** via vectorized 16-byte **`uint4`** loads/stores with **ZERO dequantization and ZERO re-quantization loss**! (And when `dpos == 0`, the entire 256-byte row takes a pure `uint4` fast path.)

#### Complete Map of Helios SM120 Kernels 1–9 (`kvb2_fp8_mrope_shift.cu`)

| Kernel | Function | Hardware & Precision Design |
|---|---|---|
| **K1** | `kvb2_mount_k_mrope_fp8` | Pre-RoPE BF16 rotary `[0..63]` → interleaved 3-axis Qwen4 MRoPE `(11,11,10)` → single-pass FP8 quant + direct NoPE FP8 copy |
| **K2** | `kvb2_shift_compressed_k_mrope` | Rotates pooled BF16 `compressed_k_cache` (16 records/page) by `delta_pos` |
| **K3** | `kvb2_compose_gdn_state` | Single-layer GDN `STATE_ROWS` compose (`NAIVE_ZERO`, `NAIVE_LAST`, convex `DECAY_BLEND`) |
| **K4** | `kvb2_shift_main_k_fp8_inplace` | In-place FP8 MRoPE shift exploiting `k_descale` commutativity (NoPE untouched) |
| **K5** | `kvb2_batch_copy_shift_main_k_fp8` | **1-launch batched** FP8 K copy+shift across ALL planes × pages (Warp 0 rotary, Warp 1 `uint4` NoPE) |
| **K6** | `kvb2_batch_copy_pages_u128` | **1-launch batched** `uint4` (16B) copy for position-invariant planes (`kv-*-value`) |
| **K7** | `kvb2_batch_copy_shift_selector_bf16` | **1-launch batched** BF16 selector (`IDX_K`) copy + MRoPE shift (16 recs/page, `d=128`, `rot=64`) |
| **K8** | `kvb2_batch_compose_gdn_state` | **1-launch batched** FMA weighted blend across ALL GDN spans × ALL bricks |
| **K9** | `kvb2_batch_stitch_local_rings` | **1-launch batched** `uint4` cyclic ring-buffer stitch (`pos mod ring_pages`) for local SWA rings (`Inkling 2 Mini`: 80 rings × 9×128 KiB pages!) |

---

### 4. Cross-Architecture KV Geometry Taxonomy: The 7-Family `KVArchAdapter` Registry, `KVPlayground` & `DeepSeek-V4.1-Flash`

A brick relocation or cross-model transport algorithm written for Llama-3 or Qwen4 will **silently destroy** another model family if you miss its exact geometric invariants. [`kvlink/arch/registry.py`](../../../kvlink/arch/registry.py) registers **7 pluggable `KVArchAdapter` families** (auto-selected via `resolve_arch_adapter()`, plus `register_arch_adapter()` for custom architectures) — all directly runnable on pure PyTorch/`transformers` through [`KVPlayground`](../../../kvlink/backends/playground.py) (supporting `set_anchor()` Law #10 `T0`, mid-bus `edit()`, VRAM→CPU **`yoink()`**, **`0`-prefill DMA `reload()`**, `reorder()`, and `ugly_twin_check()` KL verification!):

| Adapter (`kvlink/arch/registry.py`) | Backbone & State Geometry | Positional / Relocation Geometry | Low-Level Brick & Serving Notes |
|---|---|---|---|
| **`olmicro_nope_gdn`** (`OlmicroNoPEGDNAdapter`) | `allenai/olmicro-{275m,810m,2.7b}`: `24` GDN + `6` Global | **100% `NoPE`** (`rot=0`, `needs_key_rotation=False`) | **`0.000000 nats`** zero-rotation order invariance; `$0` HF CPU & Colab T4 reference (`kvlink/arch/nope_gdn.py`) |
| **`mistral5_nope_gdp`** (`Mistral5NoPeGDPAdapter`) *(Live SM120 TP1, §4.4)* | `Mistral 5` / `NemoChonk-Nano-95B-A7B`: `32` Gated DeltaProduct (`24h×64×128` FP32, rank-3 Householder) + `8` Sparse MQA (`n_kv=1, d=256`) + `1M` native | **100% Pure `NoPE`** (`rot=0` & `dsa.rope_head_dim=0` on BOTH MQA & `4h×128d` FP8 `INDEX_132` DSA Indexer) | **`5.28–6.44 KB/tok`** → **LIVE `5.16M` VRAM-resident on `1×96 GiB`**, `alloc=0` zero-copy mounts (`7.86 ms` @ `1.03M`), **`40/40` to `769k`** (`kvlink/arch/mistral5_nope_gdp.py`) |
| **`inkling2_local_relpos`** (`Inkling2RelPosLocalAdapter`) | `Inkling 2 Mini`: `40` SWA-1024 + `8` Global (`0` GDN) | **`RelativeBias`** (`0` RoPE shift) | Cyclic `mod 1152` 9-page local rings stitched in 1 launch by **`Kernel 9`** (`kvlink/arch/relpos_local.py`) |
| **`rope_standard`** (`StandardRoPEAdapter`) | `Llama-3`, `Qwen2.5`: Dense Global (`0` GDN) | **NeoX `RoPE`** (`[0..rot/2) ↔ [rot/2..rot)`) | Classic baseline (`kvlink/arch/rope_standard.py`); `128 KiB/tok` BF16 on Llama-3-8B |
| **`qwen35_gdn_imrope`** (`Qwen35GDNIMRoPEAdapter`) | `Qwen3.5-0.8B` / `Qwen3.8-27B`: Dense Hybrid (`48` GDN + `16` Full-Attn on 27B) | **`IMRoPE`** (`rot=64`, `[11,11,10,0]`, `θ=1e7`) | Text-token `IMRoPE` reduces identically to NeoX `rot=64` (`kvlink/arch/qwen35_gdn_imrope.py`) |
| **`qwen4_gdn_mrope`** (`Qwen4GDNMRoPEAdapter`) | `Qwen4-35B-A3B`: `40L` Hybrid MoE (`30` GDN + `10` QSA Sparse) + `20B` Layer-2 PLE | **`MRoPE`** (`64` NeoX + `192` NoPE, `θ=1e7`) + `128`-d `IDX_K` | Production SM120 FP8 E4M3FN reference (`10.6 KiB/tok`, Kernels 1–12; `kvlink/arch/qwen4_gdn_mrope.py`) |
| **`gemma4_hybrid_prop_rope`** (`Gemma4HybridAdapter`) | `Gemma-4` (`E4B`/`12B`/`26B-A4B`/`31B`): Pure-Attn `5:1` SWA (`W=1024`) + Global (`d=512`, **`attention_k_eq_v = true`**) | **Global `D/2`-stride `25%` Prop-RoPE:** `[0..64) ↔ [256..320)` (`θ=1e6`, denom `512`) | Pure Apache-2.0 control (`kvlink/arch/gemma4_hybrid.py`); `40.3×` KL collapse if NeoX adapter is misapplied |
| *Analysis Target:* **`DeepSeek-V4.1-Flash`** *(see Trap 2)* | `40L` Causal Encoder-Decoder MoE (`20L` Enc + `20L` Dec) + `196B` L1/L14 Engram (`~188 GiB` NVMe `mmap`) | **CSA2 / MLA:** `1` compressed KV head `d=512`, **FP4 (E2M1)** (`890 B/tok`) | Path 3A raw MLA→GDN **Hard NO-GO**; Path 3B `<15 GiB` Platonic Engram Cartridge Conditional GO |

#### Trap 1: Gemma-4's `D/2`-Stride Proportional RoPE & Tied `K = V` (`kvlink/arch/gemma4_hybrid.py`)

In `Gemma-4` Global layers (`global_head_dim = 512`, `partial_rotary_factor = 0.25`, `rotary_dim = 128`), `apply_rotary_pos_emb` splits $K$ at **`D // 2 = 256`**, NOT at `rotary_dim // 2 = 64`!
- Active rotary pairs are **`(p, p + 256)` for `p in [0..64)`** (`128` rotated dims), while **`[64..256)` and `[320..512)`** (`384` passive NoPE dims) must remain **bit-identical** (`inv_freq == 0`).
- Calling standard NeoX relocation (`StandardRoPEAdapter`, which pairs `[0..64)` with `[64..128)`) **silently corrupts 64 NoPE dimensions and misses 64 rotary dimensions on every single global layer!**
- Furthermore, because **`attention_k_eq_v = true`**, $K$ and $V$ are the exact same physical tensor! Per **`VReparo` (`arXiv:2610.15721`)**, Value drift rotates the receiver's residual stream linearly ($\sum_j p_j v_j W_O$) — causing far worse behavioral/safety drift (`HarmBench ASR 57.28% → 39.21%` when repaired) than Key drift (which is normalized through softmax). On Gemma-4 global layers, you cannot tune $W^K$ and $W^V$ independently; `CacheBridge` must optimize a joint attention + value-norm objective, while KVDeck's query-side **`Glue LoRA` (`peft_v4_nomoe`, `36.91 MiB`, `Base-KV KL = 0.0`)** acts as the zero-fuser receiver dual to `CacheLink` (`arXiv:2610.15509`)!

#### Trap 2: `DeepSeek-V4.1-Flash` — Why Path 3A Dies & Path 3B Lives

Can we pull `DeepSeek-V4.1-Flash`'s `475 GiB` intelligence (`196B` Engram + `552B` MoE) into `Qwen4-35B-A3B` on `blackforge` (`2×96 GiB = 192 GiB` VRAM)? Rigorous analysis splits this cleanly:

1. **Path 3A — Direct Per-Token KV Transfer (`DeepSeek-REAP-192E` → `Qwen4`): HARD NO-GO.** Even though `50%` REAP (`384E → 192E`, legal vLLM dispatch size) + NVMe `mmap` Engram fits the 40L backbone in `~155 GiB` VRAM, raw KV transfer hits **four compounding walls**: (i) tokenizer mismatch (`129,280` vs. `248,320`), (ii) `1×512` MLA latent vs. `30` non-commutative GDN Householder matrices, (iii) FP4 E2M1 quantization floor, and (iv) `V`-stream behavioral drift. Use `REAP-192E` strictly for **Tier-1 `L3` SWR text maps** or **chunk-level `SIGReg` routing**.
2. **Path 3B — Byte-Span-Aligned "Platonic Engram Cartridge" (`DeepSeek L1/L14` → `Qwen4 L2 PLE`): CONDITIONAL GO (`<15 GiB` VRAM!).** Because DeepSeek's 40L CED puts **both** Engram modules inside the Encoder at **Layers 1 and 14**, reading its context-gated Engram residual:
   $$\alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(\mathbf{h}_t)^\top \text{RMSNorm}(W_K \mathbf{e}_t)}{\sqrt{d}}\right), \qquad \mathbf{u}_t = \alpha_t (W_V \mathbf{e}_t), \qquad \mathbf{y}_t = \text{SiLU}(\text{Conv1D}(\text{RMSNorm}(\mathbf{u}_t))) + \mathbf{u}_t$$
   **never needs the 20-layer Decoder at all!** Layer-1 extraction runs unpruned in **`<15 GiB` VRAM** (Embed + L0 + L1 + NVMe `mmap`), aligns to Qwen4 via exact UTF-8 byte spans, projects into Qwen4's homologous `20B` Layer-2 PLE port (`d=2048`), and injects behind a **zero-init context gate** (`ΔKL_STEM <= 0.01 nats` kill-switch) strictly for **static world/API knowledge** (never mutable repo code, which stays on CoW `.kvb3` bricks!).

#### 4.3 Cross-Family Scaling Proof: Triple-Crown 3-Seed `A12c-v3` Closure
Does Two-Stage Neural MMU → Contiguous `.kvb` Working-Set Promotion generalize cleanly across **different** `KVArchAdapter` geometries — both `Qwen4` GDN+QSA MRoPE (`1M` native) and `Gemma-4` `D/2`-stride `25%` Prop-RoPE `K=V` hybrids (`128k` & `256k` native)? Closing `Gemma-4-12B-QAT` (`2M` = **`16.0×` beyond `128k` native**, `90/90` audited C8 calls, **`11/18 = 91.67%` Oracle**, `p = 9.77e-4` vs. blind/shuf; `2/90` genuine 12B runaway ceiling hits) completed the **Triple-Crown 3-Seed `A12c-v3` sweep (`n = 72` paired trials, `360` audited C8 calls across `Qwen4-35B` + `Gemma-4-31B` + `Gemma-4-12B`)**:
- **Pooled `arm2_twostage_hop2_contiguous`:** **`52/72` (`72.22%`)** vs. Oracle `53/72` (`73.61%`) = **`98.11%` Oracle retention**, **`+12/-1` over `Hop-1` (`41/72`, exact McNemar `p = 0.00342`)**, and **`52/0` vs. blind & shuffled (`p = 4.44e-16`)** (see [M08 Track 8](M08_frontier_math_capstones.md) for the per-model breakdown).

#### 4.4 Live SM120 TP1 Proof: 100% Pure NoPE + Gated DeltaProduct (`GDP`) Hybrids (`Mistral5NoPeGDPAdapter`)
> [!NOTE]
> **Alpha / Research Preview Caveat:** `Mistral5NoPeGDPAdapter` ([`kvlink/arch/mistral5_nope_gdp.py`](../../../kvlink/arch/mistral5_nope_gdp.py), `KVLink @ ae83763`, `6/6` PyTorch Löwdin GDP permutation invariance PASS) is **live-proven on SM120 TP1 hardware** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, `flare-h7-upstream-v076-mistral5`, `192/192` audited C8 calls across Tables `143/143b/149/153` @ `max_tokens = 262,144`, `0` cutoffs, `0` leaked pages, `0 B` SSD writes), while broader real-world multi-repo SWE/reasoning proofing on preview weights remains ongoing.

Next-generation **100% Pure NoPE + Gated DeltaProduct (`GDP`)** hybrids align almost point-for-point with KVDeck's memory primitives — and day-zero SM120 hardware bring-up verified every geometric prediction across `4.17M–5.16M` tokens while uncovering one crisp new scaling law:
1. **`5.16M` Arena & `4.17M` Live Concurrent Tokens 100% VRAM-Resident on ONE `96 GiB` GPU (`Tables 143 & 153`):** Combining **`8` Sparse MQA layers (`n_kv = 1`, `d = 256`, FP8 E4M3 per-128 scales)** with a native **`4h × 128d` FP8 `INDEX_132` NoPE DSA Lightning Indexer (`topk = 2,048`)** requires only **`5.28 KB/tok` plain / `6.44 KB/tok` with depth-3 MTP**. Booting `flare-h7-upstream-v076-mistral5` in **`8–11 s`** warm on `1× RTX PRO 6000 96 GiB` (`63.16 GiB` weights + `31.22 GiB` KV) holds **`5,160,960` tokens (`5.16M`) 100% VRAM-resident** with **true zero-copy `PageId` aliasing (`allocated_pages = 0`, `0` bytes KV copied, `0 B` SSD writes)** and `32` rank-3 Householder `GDP` layers (`24h × 64 × 128` FP32 = `8,192` elems/head) composed live via **`jepa_gdn_ortho_sym_norm`**! Filling **`4,167,424` live tokens (`4.17M`, `66` bricks @ `17,117 tok/s` ingest, `host_cache_bytes = 0 B`, `tbw_24h_bytes = 0 B`, Table 153)** delivered **`7/8 (87.5%)`** zero-copy `~512k` octant recall (`alloc = 0`, `6.20 ms` mount), **`8/8 (100%)`** live `0.360 ms` `RetconShear` *(B10)* swaps (`0%` bleed), and completed the **4-Family Quadruple-Crown PI Depth-200 (`16/16 = 100%` EM, `0%` bleed, `53.24×↓` prompt, `11.05×↓` think, `15.74×` speedup `79.8 s → 5.07 s`, `p = 3.052e-5`)**!
2. **The Pure-NoPE GDP Opening-Transient Law, `40/40 (100.0%)` Ladder to `769k` / `1.03M` Mount (`Table 143b`) & `K-NANO-SWE5M` (`Table 149`):** Confirming **`dsa.rope_head_dim = 0`** (`100%` pure NoPE in BOTH Sparse MQA and FP8 DSA `index_k`), lengthening bricks past the shared `[BOS] + system` GDP opening transient rescued `K=16` from `3/8 → 8/8 (100%)`, delivering **`40/40 (100.0%)` exact zero-copy recall across `30k → 61k (K=16) → 121k → 508k → 769k` (`375.5× topk`)**, **`1.03M`-token mount in `7.86 ms`**, `1.55 ms` `RetconShear`, and **`gamma_gdn = 1.0` `jepa_gdn_ortho_sym_norm`** decisively beating `0.0` (looped `53k+`), `0.5`, `naive_last`, and `decay_blend`. On `12` real `5.01M`-tok SWE-Bench Verified bugs (`Table 149`), `NemoChonk-Nano` hit **`37/37` true zero-copy NoPE mounts (`alloc = 0`, `1.298 ms` compose, `731.3 tok/s` C8, `0` SSD writes)** and solved `psf__requests-6028` (`2/12 = 66.7%` Oracle blind, `3/8 = 37.5%` conditional on valid patch apply at `3×` less thinking `12.2k` vs `Qwen4` `35–41k`), isolating its raw Pass@1 gap strictly to preview `SEARCH/REPLACE` formatting (`66.7%` vs `100%`).

#### 4.5 Unified `matlowai/hyperflare-inference` v0.7.6+ & Compiled `flare-h7-chimera-audio` (`bac220a1` → `2beb50f7`)
All KVDeck engine additions — pure-Rust `KVB3` & `/v1/kv/*` bus API, CoW mid-bus patch/evict/rewind, 4-launch SM120 Löwdin `sym_norm`, `Keystone-KVB`, `Lightning-5M`, `Mistral5NoPeGdp` + `Inkling 2 Mini` profiles, in-place `/v1/lora/scale` VRAM patching, `LearnedMicroLoopPolicy`, RAM-PLE / `SSD=OFF` (`tbw_24h = 0 B`), and **zero-reexport BF16 continuous `audio_embeds_spans`** over `VisionFeatureState.arena` (`helios/src/audio_embeds.rs`, `0` core re-exports, **`0 MiB` extra VRAM**) — are unified on **`matlowai/hyperflare-inference` (`main @ bac220a1`)** + the exact greedy `T = 0.0` `packing.rs` fix (`2beb50f7`) on top of upstream **`NVIDIA/hyperflare-inference` v0.7.6+ (`f8be69c0`)** (documented in `KVDECK_FORK_CHANGES.md`):
- **8-Gate Live `WARMIND-Qwen4-35B-A3B` Parity Proof (`Table 167`, `df20972d` → `bac220a1`):** Passed **`8/8` gates in `30 s`** (`648/648` KVLink/scheduler/loop_detector Rust tests PASS, `0` removed HTTP routes, `13/13` `.qwen-audit` SHA-256 verified, `leaked_pages = 0`, `tbw_24h = 0 B`) — `14.57 s` boot (`n_ctx = 1,048,576`), `1.96–3.04 ms` `decay_blend`/`sym_norm` compose + `Keystone-KVB` + `BOS-in-K 400`, `2.26 ms` CoW patch, `135/171 ms` host-RAM offload/reload, `82–85 ms` `/v1/lora/scale`, and **`1,472.5 tok/s` C8 `256k` E2E (`Cutoffs = 0`)**.
- **Compiled `flare-h7-chimera-audio` Direct Neural Audio Seam, Exact Greedy `MTP-0` Fix & Gate 9 `5M` Parity (`Tables 169, 176 & 186`):**
  - **Exact Step-0 & `MTP-0` Bit-Exactness:** `8/8` text-embedding identity probes hit **`0.00000000` Step-0 KL** (`6/6` fail-closed HTTP 400). Isolating a rare `MTP-7` high-entropy repeat drift (`1,193.95 tok/s`) proved **`--mtp-draft-tokens 0` (`MTP-0`, `842.39 tok/s` C8) achieves `8/8 = 0.00000000` KL across ALL `2,843` generated tokens** and `3/3` bit-identical repeats; `2beb50f7` (`packing.rs`: `T = 0.0 → (device_temp=1.0, device_top_k=1)`) plus per-request `mtp_draft_tokens` clamping (`f2f09428`, `148/148` tests) now admits literal `temperature=0.0, top_k=1, mtp_draft_tokens=0` cleanly (`sampling_clamped=false`, `8/8` bit-exact `0.00000000` KL).
  - **Live `PlatoEar` Speed & `.kvcore/` Co-Existence:** Sustained **`760.19 tok/s` (`PlatoEar v5`, Table 180) – `1,193.95 tok/s`** C8 Direct Neural Audio decode (`Cutoffs = 0`), **`.kvcore/` + audio co-existence `HTTP 200`**, and **`22.45 ms` audio-conditioned `/v1/kv/extract`** (`0` leaked KV pages/bricks/image slots, `0 B` SSD).
  - **Gate 9 `5M` Lightning-5M Parity (Faster Than Table 53!):** `5,000,000`-tok FP8 NoPE Scan in **`7.47 ms`** (**`3.62 ms` faster** than Table 53's `11.09 ms`, `857.3 GB/s`), `K=32` MRoPE Scatter in **`19.48 µs`** (`1,076.5 GB/s`, `max_abs_diff = 1.91e-6`), Gate 9B **`8/8 (100%)`** needle, and Gate 9C **`4/4 (100%)`** real `5,013,504`-tok SWE-5M all-gold files & symbols (`2.84 ms` blind MMU, `Cutoffs = 0`).
  - **Why Token-Space `audio_embeds_spans` (Option A) Beats Direct QSA-Only KV Injection (Honest `Option B` `KILL`, `Table 179`):** Direct QSA-only multi-rate KV multiplexing (`31.80 MB` `LConv` + KV scale matching + Noisy RoPE) collapsed into clip-agnostic prompt-steering (`Aligned 4.0700 == Shuffled 4.0583`, `p = 0.861`, vs. Option A `0.6069`) when bypassing `Qwen4`'s `30` GDN + `40` MoE layers — locking `hyperflare-inference` on zero-reexport Token-Space Option A (`audio_embeds_spans`).

#### 4.6 Cold Lattice `.kvb` Persistence, SM120 Triton Hydration & Keyed Transit Scrambling (Arc 1 — 100% Closed)
Compressing **cold offloaded `.kvb` bricks** for NVMe/PCIe/network hydration — rather than approximate hot-VRAM attention — unlocks a massive systems win across **both** hybrid `Qwen4-35B-A3B` (`30` GDN + `10` QSA, `d = 256`) and **`Igor` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4`**, `39` SWA-2048 + `13` Global-NoPE, `d = 128`, running **`399.85` mean / `442.58 tok/s` peak C1** under `DFlash-2` with **`93.2%`** `xgrammar` speed retention, Tables `188, 189, 197, 198A/B, 199 & 202`):

1. **Universal Bounded-vs-Unbounded Hybrid Split (`0.00000000` Fixed-State Delta):** Fixed-size `30.0 MiB` `Qwen4` GDN (heavy-tail kurtosis `360–14,796`) and `78.0 MiB` `Igor` SWA-2048 stay **100% lossless (`0.00000000` max delta across all `30/30` runs up to `128k`)**, while data-free **`RHT-256/128 + Bounded Spherical-Shell E8P-18b` (`2.3125–2.375 b/dim`)** Gaussianizes extreme global-KV outliers (`V` kurtosis `486.5 → Gaussian` on `Qwen4`, `10.90 → 2.83` on `Igor`), shrinking a **`1M`-token cold brick to `1.92 GiB` (`Igor`) / `2.79 GiB` (`Qwen4`)** with zero calibration data! *(Because `V` drives `~90%` of retrieval distortion while `K` tolerates `2.06 b/dim`, asymmetric `K = E8P-18b / V = NVFP4` [`3.41–3.44 b/dim`] offers an ultra-low-distortion tier at `ΔNLL +0.0162/+0.0218`.)*
2. **LUT-Free L1 Algorithmic SM120 Triton Decode Outrunning `NVFP4` (`Tables 197 & 198A/B`):** Using a `1–4 KiB` L1 algorithmic `E8P` decoder + 8-stage in-register Stockham WHT (`0` query LUTs, `0` host sync, `99.9997%` exact parity on `5.31M` real blocks, `0.00000 dB` `ΔSQNR`), SM120 Triton decode hits **`1,118.0 GB/s` (`d = 256`) and `1,138.5 GB/s` (`d = 128`)** (`~70%` GDDR7 roofline) — **literally beating Triton `NVFP4` (`1,100–1,106 GB/s`)**! Over fair pinned-to-pinned PCIe Gen5 x16 (`56.7 GB/s` raw BF16 wire, `48/48 buf.is_pinned()`), pipelined H2D + Triton decode cuts `1M`-token hydration **`6.81×` on `Qwen4`** (`361.3 → 53.0 ms`, `1.93×` faster than `NVFP4`) and **`6.58×` on `Igor`** (`234.9 → 35.7 ms`).
3. **Zero-Distortion Register-Fused Single-Pass `Keyed-2R` Transit Scrambling & `128k` RULER Closure (`Tables 198A/B & 199`):** Repurposing the mandatory Hadamard transform into a **1-pass register-fused BLAKE2b-keyed double-Hadamard** (`567.7 GB/s` `d=128` = `1.95×` > 2-pass; `450.0 GB/s` `d=256` = `1.54×` > 2-pass; `0.00e+00` parity) hides decode within **`0.6%` of raw PCIe Gen5 wire speed on `Igor` (`35.9 ms` vs. `35.4 ms` @ `1M`)** and **`6.18×` on `Qwen4` (`58.5 ms`)** at `0.00 dB` distortion and `0` extra bytes. On live `Qwen4-35B-A3B` `32k / 64k / 128k` RULER (`Table 199`, `30/30` runs), `Keyed-2R E8P-18b` Right Key holds **`100.0%` (`15/15`) S-NIAH EM across all 5 depths to `128k`** and **`79.2%` overall RULER EM (`ΔNLL +0.0302`, `400.0 MiB = 6.47×` @ `128k`)**, whereas Wrong Key collapses to **`0.0%` (`0/24`) EM, `-2.55` margin (`9.70`-nat cliff), and `ΔNLL +0.8839`** — paired with the **Zero-Fill Attention-Sink Security Law** (`kvlink/studio/brick_mount_guard.py`: always fail-closed unmount `seq_len = 0` on MAC/key failure!).
4. **Gaussian Host-RAM PLE (`NO-RHT E8 ∩ E2M1 18b`, `Table 208` — Optional Dev/Capacity Tier Only):** Because real `Qwen4-35B-A3B` Host-RAM PLE shards (`8,192` rows) are textbook Gaussian (**`kurtosis = 3.0544`**, `row_rms_cv = 0.0861`), **`NO-RHT E8 ∩ E2M1 18b`** compresses Host-RAM PLE **`19.07 → 5.66 GiB`** (`-13.41 GiB` DDR5 freed, `3.368×`, `2.375 b/dim`, `0.00000000` `E2M1` cast err) at **`11.85 dB`** SQNR (`+2.56 dB` over 2-bit RTN `9.29 dB`, within `0.01 dB` of RHT `11.86 dB`), **`7.62 µs/row`** single-row CPU gather (**`5.06×` faster** than `38.54 µs/row` FWHT RHT), and combined `KL = 0.007887` (**`99.62%` of PLE KL benefit retained** vs. Zeroed PLE `2.072948`, `-26.2%` below RTN `0.010685`). Strictly classified as an **optional dev/capacity tier** (`strict_production_0kl_gate_eligible = False` — never mixed into `0.00000000`-KL production gates; unlocks two co-resident `flare-h7` RAM-PLE servers on `91.7 GiB` host RAM).
5. **Epitaxial `E8 ∩ E2M1` & `16D` Barnes-Wall $\Lambda_{16} \cap \text{E2M1}$ on Blackwell SM120 Silicon — `21.5 s` (`92.1×`) Calibration, `3.08×–3.32×` Faster-Than-BF16 Native `W4A4 NVFP4` Tensor Cores, & The `token_refiner` WAY-OOD + 22-Frame Motion Catches:**
   - **Why Epitaxial Lattice Matching Breaks the 2-Bit DiT Compute Roofline (SM120 Dual-Triton v1 → v2):** Conventional 2-bit lattice quants forfeit Blackwell FP4 Tensor Cores on compute-bound DiTs. Because **every point of unshifted `E8 ∩ E2M1 18b` (`41` orbits, `257,649` points) lands bit-exact (`0.00000000` cast err) on Blackwell's native `FP4 E2M1` grid**, SM120 Triton unpacks `18-bit` codes directly into `float4_e2m1fn_x2` nibbles feeding `torch._scaled_mm` (`1,438.2 TFLOPS`)! Dual-Triton v2 (`LayerHessianCache` + matrix-free TF32 warm-started `H`-SVD + Cholesky-QR) slashes 50-block 3-pass `H-SVD + 8D-LDLQ` calibration from `33.0 min → 21.50 s` (**`92.1×` faster**, `Δ H-SQNR = -0.0068..+0.0005 dB`), while pre-swizzled `float8_e4m3fn` scales (`2×` smaller `109.6 → 54.8 MB`, `cos_sim = 1.000000`) + Kronecker TC `WHT-256` + dual-stream Rank-32 overlap + fused epilogue runs a full 4-linear DiT block **`3.08×–3.10×` sustained (`3.32×` boost) faster than Dense `BF16`** (`6.97 ms` vs. `21.45 ms` BF16 / `5.32 ms` `11.42 GB` NVFP4 @ `M = 8192`, `cos_sim = 0.999985`, `0.00000000` E2M1 err; local `ComfyUI-MAINodes` `feat/h3-e8-e2m1-loader @ 33f1307` ships `MAINodes_H3E8E2M1Loader` + `e8_e2m1_ops.py`, `9/9 -W error`)!
   - **Narrow-Calibration `token_refiner` WAY-OOD Catch-and-Cure + Honest 22-Frame Motion Catch:** Calibrating all `208` linears on 3 fantasy Ref2VA scenes beat `11.42 GB` `NVFP4` in-distribution (`6.25 GB`, `0.7999` DINOv2) **yet suffered prompt-subject amnesia (`0.2488` DINOv2) on 0%-overlap 4-domain WAY-OOD scenes** because `token_refiner.blocks.0..1` (`8` linears) saw `70%` vision-pad tokens (rank-deficient!). Protecting `token_refiner.blocks.0..1` in BF16 + calibrating the `200` DiT linears on `N = 32` disjoint 8-domain T2VA prompts (`damp_frac = 0.20`, `7.65 GB` `Alpha v0.2` live on public HF `MATLOWAI/minimax-h3-e8-e2m1-hsvd-ldlq-alpha`) vaulted **WAY-OOD DINOv2 `0.2488 → 0.7362` (`2.96×`)** and **CLIP `0.6909 → 0.8874` (beating `11.42 GB` `NVFP4`'s `0.8858`)**, while direct-eyes inspection of full `22`-frame `.mp4`s honestly caught softer temporal coherence vs. `BF16` on small flying birds and sideways-panning rooftops despite single-frame DINOv2/CLIP parity — motivating frozen-crystal Rank-32 `(U, V)` temporal velocity distillation ([M08 Track 9](M08_frontier_math_capstones.md)).
   - **`16D` Barnes-Wall $\Lambda_{16} \cap \text{E2M1}$ (`KEEP`) & Per-16D Micro-Scale Honest `KILL`:** Half-scaled $\Lambda_{16}^{(0.5)}$ (`4,320` kissing neighbors) puts **100.00% of its first 7 non-trivial shells (`34,985,281` pts = `25.06 bits`) bit-exact on Blackwell `FP4 E2M1` (`0.00000000` err)**, beating `E8 ∩ E2M1` by **`+0.340` to `+0.533 dB`** at every matched rate (`1.78 / 2.03 / 2.28 bpw` with `E4M3/256`) with bijective combinatorial `rank <-> unrank` inside a **`<= 61.4 KB` SM120 SMEM DP table** (zero global LUT!). **Honest Kill:** Per-16D `E4M3/16` micro-scales (`+0.50 bpw`) **lose `-1.563 dB`** at matched `bpw` → always broadcast one shared `E4M3/256` (`0.03125 bpw`) scale across all 16 `tcgen05` tiles (synergy w/ graded `14/16/18b` + Rank `16/32/64`: **`+1.642 dB`** worst-layer H-SQNR at iso-size or **`-0.775 GB`** at iso-distortion).
6. **Exact Lossless Zero Entropy Speculative Decoding (`ZE β = 0.25`, `arXiv:2612.25280`, `Table 209` — Algorithmic `PASS`, Eager-Python Systems Gate):** Implementing exact lossless `ZE` (Alg. 1, Eq. 5 & Eq. 9 over a stateless SplitMix64 fixed random tape, with non-lossless `MZE` explicitly rejected via `validate_ze_mode()`) passed `7/7` CPU proofs (**analytical `TVD < 1e-12`** + `15,000`-rollout joint parallel `DFlash-2` block chi-squared PASS + exact pathwise identity). Live on `Igor` (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`, `N = 80` runs, `0/80` cutoffs, `6/6` JSON on all 5 arms), **`ZE (β = 0.25)`** lifted mean accepted draft tokens **`+12.4%`** ($\tau_{\text{draft}}$ `5.131` vs. `4.566` stock `DFlash-2`; **`+18.3%`** on reasoning/math `5.238` vs. `4.426`; **`2.8×`** fewer zero-accept rounds `16.1% → 5.8%`) with zero length drift and bit-exact fixed-tape rollouts up to `1,119` tokens! **Honest Systems Gate (`PARTIAL`):** Because SM120 NVFP4 `Igor` already runs `19.72 ms/step` eager (`282.2 tok/s`), unoptimized pure-Python tree-build + eager `MaskMode.CUSTOM` + sequential 1-slot SWA/Full KV compaction adds `+3.15 ms/step` (`0.950×` wall-clock `268.2 tok/s`) — keep live `Igor` untouched until those 3 hot-path ops are fused in CUDA/Triton (`< 0.50 ms/step` → projected `~1.07–1.12×` net speedup). *(Related-work context: contrasts variable-length sequential Rice in `HyperQuant 2606.23406`, Key-only LUTs in `2610.15384`, and `NGQ2 2610.21810` — see [`CONVERGENCE_AND_ATTRIBUTION.md`](../../CONVERGENCE_AND_ATTRIBUTION.md).)*

---

## Beat 2 · Hands-On Interactive Permutation Notebook

Open and run **[`notebooks/M09_lowlevel_kernels_and_arch.ipynb`](../notebooks/M09_lowlevel_kernels_and_arch.ipynb)** (`<5s` on CPU in `SCALE="cpu_fast"`, zero GPU & zero `torch`; flip `SCALE="cpu_deep"` or `SCALE="cuda_chonk"` to sweep larger tensors). You will run 4 live experiments importing real `kvlink` modules:

1. **Experiment 1 (Two-Sided BPE Seam Audit — real `kvlink.bpe_seam`):** Sweep naive `[nl]*r`, `[" "]*r`, left-only, and two-sided `BpeValidPagePadder` across `rem ∈ {1, 2, 3, 7, 15, 63}` on a realistic `cl100k`-merge BPE tokenizer — proving `100.0%` two-sided legality vs. `<5%` naive!
2. **Experiment 2 (`KVB3` Container & Fail-Closed Corruption — real `kvlink.kvb_format`):** Atomically write a 4 KiB-aligned `KVB3` brick (`IDX_K`-first), verify CRC32C & BLAKE2b-128 round-trip, then inject a 1-bit payload flip and a primer-hash mismatch to confirm fail-closed `KvbFormatError` & `KvbIdentityError`.
3. **Experiment 3 (FP8 `k_descale` Commutativity & Gemma-4 `D/2`-Stride RoPE Trap):** Quantize/rotate FP8 E4M3FN keys verifying exact scalar `k_descale` commutativity and zero NoPE drift, then compare Gemma-4's `D/2`-stride `25%` proportional RoPE against naive NeoX RoPE (proving naive NeoX corrupts `64` NoPE dims!).
4. **Experiment 4 (`VReparo` `K`-vs-`V` Sensitivity & DeepSeek Engram Polysemy Gate):** Perturb `K` vs. `V` at equal L2 norm to verify linear `V`-stream residual drift, and compare raw static Engram lookup $\mathbf{e}_t$ vs. context-gated $\alpha_t(\mathbf{h}_t, \mathbf{k}_t)\mathbf{v}_t$ on hash-colliding polysemous N-grams!

---

## Beat 3 · Go Deeper & Open Rabbit Holes

### Advanced Connections & Research Threads
- **Monotonic `k = 4..6` Layer Prefetch Ring Buffer (`CROSS_MODEL_KV_DEEPSEEK_SYNTHESIS.md §2.2`):** Unrestricted top-$k$ source-layer selection in `Heo et al.` forces holding an entire sender KV cache in VRAM. Restricting target layer $\ell$'s support to a monotonic depth-proportional window $\mathcal{S}_\ell$ of width $k \in \{4, 5, 6\}$ streams sender `.kvb3` pages through a bounded `~10%` VRAM ring buffer.
- **Errors-in-Variables Quantized Calibration (`Fused-Fit`):** Fitting `CacheBridge` on BF16 tensors and applying it to FP8 / W4A16 bricks induces attenuation bias $(X + \epsilon_q)^\top W (X + \epsilon_q) = X^\top W X + \Sigma_q$. Always calibrate on the exact production quantized brick round-trip.
- **Sliding-Window Ring Roll (`Kernel 9`):** On `Inkling 2 Mini`, 40 local attention visits use cyclic 9-page rings (`pos mod 9`). Rolling a brick across arbitrary mounted positions requires remapping `src_ring_slots → dst_ring_slots` in 1 vectorized `uint4` launch.

### Mini-16-Mode Check (Pause Before Proceeding!)
1. **Counterfactual:** Suppose a brick ends with `"    return x\n"` (`198`) and the next brick begins with `"\n### FILE: b.py"` (`198`). Why can a **left-only** BPE-valid padder still trigger a `sconv W=4` shock on `Inkling 2 Mini` even when `encode(decode(u || v)) == u || v` passes 100%?
2. **Adversarial Near-Match:** You port KVLink's `Qwen4` FP8 shift kernel to `Gemma-4-31B` Global layers (`head_dim = 512`, `partial_rotary_factor = 0.25`) by setting `rotary_dim = 128` in standard NeoX pairing `(p, p + 64)`. What exact index ranges get silently corrupted, and what 1-line unit test catches it in `<1 ms`?
3. **Inversion (How Could Path 3B Fake Success?):** Suppose your DeepSeek-L1 → Qwen4-L2 Platonic Engram Cartridge lowers perplexity by `8%` on Set B encyclopedic facts. Name the **two mandatory negative controls** (one placebo, one regression gate) that prove the gain isn't either statistical leakage or `V`-stream STEM/code bleed.
